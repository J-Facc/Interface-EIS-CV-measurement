"""Phase 6 : familles de processus, comparaison des étapes, étalonnage par famille.

Jeux SYNTHÉTIQUES (§8 « Familles et étalonnage ») : processus qui dérive d'étape en étape, qui
disparaît, qui apparaît ; processus hors fenêtre ; réplicats ; ddof = 1 ; un seul réplicat → pas
de barre. Les dual fits sont injectés dans une session de test (aucun calcul de DRT).
"""

import copy
import math

import numpy as np
import pytest

from core.calibration import (NOTE_MEAN_SPECTRUM, QUANTITY_LOG, QUANTITY_REL, REASON_FAMILY_ABSENT, REASON_NO_PROBE,
                              SOURCE_FAMILY, VIEW_BIOMARKER, VIEW_ELECTRODE, family_calibration, family_points)
from core.drt_comparison import (NORMALIZE_AREA, NORMALIZE_MAX, comparison_view, decomposition_all_view,
                                 dispersion_view, family_steps_view)
from core.process_families import (STATUS_FAMILY, STATUS_OUT, STATUS_UNASSIGNED, FamilySettings, entry_rows,
                                   family_stats, match_one_to_one, track_families)
from plotting import drt_plots as P

STEPS = ("probe", "conc_1", "conc_2", "conc_3")


@pytest.fixture(scope="module")
def _session():
    from tests.v3_data import build_session
    return build_session()


@pytest.fixture
def session(_session):
    return copy.deepcopy(_session)


def _dual(procs, tau=None):
    """Dual fit factice : procs = [(τ0, R)] ou [(τ0, R, dans_la_fenêtre)]."""
    tau = np.logspace(-6, 1, 200) if tau is None else tau
    ps, eg = [], {}
    for k, p in enumerate(procs, start=1):
        t0, R = p[0], p[1]
        inside = p[2] if len(p) > 2 else True
        nm = f"HN{k}"
        ps.append({"element": nm, "tau0_s": t0, "tau_peak_s": t0, "R_Ohm": R, "alpha_asymmetry": 1.0,
                   "beta_broadening": 0.9, "inside_measured_range": inside})
        eg[nm] = list(R * np.exp(-0.5 * ((np.log(tau) - np.log(t0)) / 0.4) ** 2) / (0.4 * np.sqrt(2 * np.pi)))
    return {"processes": ps, "element_gamma": eg, "tau": list(tau), "best_q": len(procs), "criterion": "bic",
            "candidates": [], "total_gamma": None}


def _set(res, key, procs):
    from tests.v3_data import _fake_drt
    sp = res.eis.spectra[key]
    if sp.drt is None:
        sp.drt = _fake_drt(sp)
    sp.drt.extras["dual_fit"] = _dual(procs)


def _key(step, rep=None, el=1):
    return f"EIS_C1_E{el}_{step}_" + ("mean" if rep is None else f"r{rep}")


def _drifting(res, el=1, with_replicates=True):
    """Transfert de charge qui DÉRIVE (0,18 décade par étape, 0,53 au total) et grossit avec la cible ;
    diffusion stable ; un processus qui APPARAÎT à conc_2 ; un processus hors fenêtre à conc_1."""
    ct = {"probe": (1.0e-3, 1000.0), "conc_1": (1.5e-3, 1200.0), "conc_2": (2.3e-3, 1500.0), "conc_3": (3.4e-3, 1800.0)}
    for step in STEPS:
        t, R = ct[step]
        procs = [(t, R), (0.3, 400.0)]
        if step in ("conc_2", "conc_3"):
            procs.append((2e-5, 50.0))
        if step == "conc_1":
            procs.append((1e-8, 5.0, False))
        _set(res, _key(step, el=el), procs)
        if with_replicates:
            reps = (1, 2, 3) if step == "probe" else (1, 2)
            for r in reps:
                f = 1.0 + 0.02 * (r - 1.5)
                _set(res, _key(step, r, el), [(t * f, R * f), (0.3, 400.0 * f)])
    return ct


# ─────────────────────────────────────────────────────────────────────────────
# Familles
# ─────────────────────────────────────────────────────────────────────────────

def test_one_to_one_matching_never_shares_a_reference():
    assert match_one_to_one([0.0, 0.05], [0.02], 0.25) in ({0: 0}, {1: 0})
    assert match_one_to_one([0.0, 1.0], [0.9, 0.1], 0.25) == {0: 1, 1: 0}
    assert match_one_to_one([0.0], [0.5], 0.25) == {} and match_one_to_one([], [1.0], 0.25) == {}


def test_a_drifting_process_stays_one_family_and_new_ones_appear(session):
    exp, _ms, res = session
    _drifting(res)
    tr = track_families(res, exp, "miR-21")
    assert [round(math.log10(10 ** f.center_log10), 1) for f in tr.families] == pytest.approx(
        [math.log10(2e-5), math.log10(np.exp(np.mean(np.log([1e-3, 1.5e-3, 2.3e-3, 3.4e-3])))), math.log10(0.3)], abs=0.06)
    ct = tr.families[1]
    means = [e for e in tr.entries if e.is_mean and e.channel_id == 1 and e.electrode == 1 and e.family == ct.index]
    assert sorted(e.step for e in means) == sorted(STEPS)             # dérive totale 0,53 décade > 0,25 : suivie
    new = tr.families[0]
    assert sorted(e.step for e in tr.entries if e.is_mean and e.family == new.index and e.electrode == 1) == \
        ["conc_2", "conc_3"]                                           # apparaît à conc_2
    assert [f.name.split(" ")[0] for f in tr.families] == ["F1", "F2", "F3"]


def test_out_of_window_processes_are_kept_in_tables_but_not_in_families(session):
    exp, _ms, res = session
    _drifting(res)
    tr = track_families(res, exp, "miR-21")
    out = [e for e in tr.entries if e.tau0_s == 1e-8]
    assert out and all(e.family is None and e.status == STATUS_OUT for e in out)
    rows = entry_rows(tr, 1, 1)
    assert any(r["Famille"] == STATUS_OUT and r["tau0_s"] == 1e-8 for r in rows)
    tr2 = track_families(res, exp, "miR-21", FamilySettings(exclude_out_of_range=False))
    assert any(e.family is not None for e in tr2.entries if e.tau0_s == 1e-8)


def test_a_process_that_disappears_and_a_too_distant_one(session):
    exp, _ms, res = session
    _set(res, _key("probe"), [(1e-3, 1000.0), (0.3, 400.0)])
    _set(res, _key("conc_1"), [(1e-3, 1100.0)])                         # la diffusion disparaît
    _set(res, _key("conc_2"), [(1e-3, 1200.0), (0.3, 450.0)])          # … et revient
    _set(res, _key("conc_3"), [(1e-3 * 10 ** 0.4, 1300.0), (0.3, 500.0)])  # saut de 0,4 décade : nouvelle famille
    tr = track_families(res, exp, "miR-21")
    by_step = {e.step: e.family for e in tr.entries if e.is_mean and e.electrode == 1 and e.tau0_s == 0.3}
    assert set(by_step) == {"probe", "conc_2", "conc_3"} and len(set(by_step.values())) == 1
    fam_ct = {e.step: e.family for e in tr.entries if e.is_mean and e.electrode == 1 and e.tau0_s < 0.1}
    assert fam_ct["probe"] == fam_ct["conc_1"] == fam_ct["conc_2"] != fam_ct["conc_3"]
    assert len(tr.families) == 3


def test_replicates_follow_the_mean_of_their_step(session):
    exp, _ms, res = session
    _set(res, _key("probe"), [(1e-3, 1000.0), (0.3, 400.0)])
    _set(res, _key("probe", 1), [(1.2e-3, 990.0), (0.28, 410.0)])
    _set(res, _key("probe", 2), [(1.05e-3, 1010.0), (0.33, 390.0), (5e-6, 20.0)])   # pic lointain : non attribué
    tr = track_families(res, exp, "miR-21")
    r1 = {e.tau0_s: e for e in tr.entries if e.spectrum_key == _key("probe", 1)}
    r2 = {e.tau0_s: e for e in tr.entries if e.spectrum_key == _key("probe", 2)}
    m = {e.tau0_s: e.family for e in tr.entries if e.spectrum_key == _key("probe")}
    assert r1[1.2e-3].family == m[1e-3] and r1[0.28].family == m[0.3]
    assert r2[5e-6].family is None and r2[5e-6].status == STATUS_UNASSIGNED
    assert r2[1.05e-3].status == STATUS_FAMILY


def test_manual_families_use_named_windows(session):
    exp, _ms, res = session
    _drifting(res)
    st = FamilySettings(manual=(("Diffusion", 0.05, 10.0), ("Transfert de charge", 5e-4, 0.05)))
    tr = track_families(res, exp, "miR-21", st)
    assert [f.name for f in tr.families] == ["Transfert de charge", "Diffusion"]
    assert all(f.manual for f in tr.families)
    assert all(e.family is None and e.status == STATUS_UNASSIGNED for e in tr.entries if e.tau0_s == 2e-5)


def test_family_stats_use_ddof_1_and_no_spread_for_one_replicate(session):
    exp, _ms, res = session
    ct = _drifting(res)
    res.eis.spectra[_key("conc_3", 2)].drt.extras.pop("dual_fit")       # un seul réplicat avec dual fit
    tr = track_families(res, exp, "miR-21")
    f_ct = tr.families[1].name
    rows = {r["Étape"]: r for r in family_stats(tr, res, 1, 1) if r["Famille"] == f_ct}
    t, R = ct["probe"]
    rep_R = np.array([R * (1 + 0.02 * (r - 1.5)) for r in (1, 2, 3)])
    assert rows["probe"]["n_réplicats"] == 3
    assert rows["probe"]["R_réplicats_Ohm"] == pytest.approx(rep_R.mean())
    assert rows["probe"]["R_réplicats_sd_Ohm"] == pytest.approx(rep_R.std(ddof=1))
    assert rows["probe"]["R_moyenne_Ohm"] == pytest.approx(R)
    assert rows["conc_3"]["n_réplicats"] == 1 and math.isnan(rows["conc_3"]["R_réplicats_sd_Ohm"])


def test_without_dual_fit_there_is_a_clear_message(session):
    exp, _ms, res = session
    tr = track_families(res, exp, "miR-21")
    assert tr.families == [] and "Dual fit" in tr.message


def test_family_settings_validation_and_config():
    from pydantic import ValidationError

    from core.config import AppSettings, config_to_dict, load_config
    assert FamilySettings.from_config(config_to_dict(load_config())) == FamilySettings()
    with pytest.raises(ValueError):
        FamilySettings(tol_dec=0)
    with pytest.raises(ValueError):
        FamilySettings(manual=(("x", 1.0, 0.1),))
    with pytest.raises(ValidationError, match="tol"):
        AppSettings.model_validate({"fit": {"drt": {"families": {"tol": 0.3}}}})
    cfg = config_to_dict(AppSettings.model_validate({"fit": {"drt": {"families": {"manual": [
        {"name": "CT", "tau_min": 1e-4, "tau_max": 1e-2}]}}}}))
    assert FamilySettings.from_config(cfg).manual == (("CT", 1e-4, 1e-2),)


# ─────────────────────────────────────────────────────────────────────────────
# Étalonnage par famille
# ─────────────────────────────────────────────────────────────────────────────

def test_family_calibration_values_reference_and_propagated_error(session):
    exp, _ms, res = session
    ct = _drifting(res)
    tr = track_families(res, exp, "miR-21")
    f_ct = tr.families[1]
    curves = [c for c in family_calibration(res, exp, tr, QUANTITY_LOG, VIEW_ELECTRODE)
              if c.label.endswith(f_ct.name) and "électrode 1" in c.label]
    assert len(curves) == 1
    c = curves[0]
    assert c.source == SOURCE_FAMILY and c.quantity == "log10(R / R_probe)"
    probe = np.array([ct["probe"][1] * (1 + 0.02 * (r - 1.5)) for r in (1, 2, 3)])
    ref, ref_sd = probe.mean(), probe.std(ddof=1)
    for lv, step in zip(c.levels, ("conc_1", "conc_2", "conc_3")):
        R = np.array([ct[step][1] * (1 + 0.02 * (r - 1.5)) for r in (1, 2)])
        y = np.log10(R / ref)
        assert lv.mean == pytest.approx(y.mean()) and lv.n == 2
        assert lv.std_replicates == pytest.approx(y.std(ddof=1))
        u = np.sqrt(np.mean((ref_sd / (ref * np.log(10))) ** 2 * np.ones(2)))
        assert lv.std_probe == pytest.approx(u)
        assert lv.std == pytest.approx(math.hypot(y.std(ddof=1), u))
    assert c.has_regression and c.slope > 0 and c.r2 > 0.9
    rel = [c2 for c2 in family_calibration(res, exp, tr, QUANTITY_REL, VIEW_ELECTRODE)
           if c2.label == c.label][0]
    R1 = np.array([ct["conc_1"][1] * (1 + 0.02 * (r - 1.5)) for r in (1, 2)])
    assert rel.levels[0].mean == pytest.approx(((R1 - ref) / ref).mean())
    assert rel.quantity == "(R − R_probe) / R_probe"


def test_family_calibration_falls_back_to_the_mean_spectrum_and_explains_exclusions(session):
    exp, _ms, res = session
    _drifting(res, with_replicates=False)                 # dual fit des MOYENNES seulement
    tr = track_families(res, exp, "miR-21")
    pts = family_points(res, exp, tr)
    f_new = tr.families[0]                               # apparaît à conc_2 : absente du probe
    assert all(not p.included and p.reason in (REASON_NO_PROBE, REASON_FAMILY_ABSENT)
               for p in pts if p.family == f_new.name)
    f_ct = tr.families[1]
    mine = [p for p in pts if p.family == f_ct.name and p.electrode == 1]
    assert all(p.included and p.reason == NOTE_MEAN_SPECTRUM and p.replicate == 0 for p in mine)
    c = [c for c in family_calibration(res, exp, tr, view=VIEW_BIOMARKER) if c.label.endswith(f_ct.name)][0]
    assert all(lv.n == 1 and math.isnan(lv.std) and NOTE_MEAN_SPECTRUM in lv.note for lv in c.levels)
    with pytest.raises(ValueError):
        family_calibration(res, exp, tr, "ratio")


def test_family_curves_follow_the_existing_grouping_rules(session):
    exp, _ms, res = session
    _drifting(res, el=1)
    _drifting(res, el=2)
    tr = track_families(res, exp, "miR-21")
    by_bio = family_calibration(res, exp, tr, view=VIEW_BIOMARKER)
    by_el = family_calibration(res, exp, tr, view=VIEW_ELECTRODE)
    assert len(by_el) == 2 * len(by_bio)                      # une courbe par électrode × famille
    ct = [c for c in by_bio if c.label.endswith(tr.families[1].name)][0]
    assert all(lv.n == 4 for lv in ct.levels)                 # 2 électrodes × 2 réplicats regroupés


# ─────────────────────────────────────────────────────────────────────────────
# Comparaison des étapes et vues du suivi
# ─────────────────────────────────────────────────────────────────────────────

def test_comparison_view_normalization_difference_markers_and_summary(session):
    exp, _ms, res = session
    _drifting(res)
    tr = track_families(res, exp, "miR-21")
    v = comparison_view(res, 1, 1, tracking=tr)
    assert [c["step"] for c in v["curves"]] == list(STEPS)
    for c in v["curves"]:
        ok = np.isfinite(c["normalized"])
        frac = np.trapezoid(np.clip(c["on_grid"][ok], 0, None), np.log(v["grid"][ok])) / c["R_pol"]
        assert np.trapezoid(c["normalized"][ok], np.log(v["grid"][ok])) == pytest.approx(frac, rel=1e-9)
    assert v["reference"] == "Probe" and len(v["diffs"]) == 3
    probe = v["curves"][0]
    for d, c in zip(v["diffs"], v["curves"][1:]):
        np.testing.assert_allclose(d["delta"], c["on_grid"] - probe["on_grid"])
        assert d["dR_pol"] == pytest.approx(c["R_pol"] - probe["R_pol"])
    dual_markers = [m for m in v["markers"] if m["kind"] == "dual_fit"]
    assert len(dual_markers) == 2 + 3 + 3 + 3
    assert {m["family"] for m in dual_markers} >= {f.index for f in tr.families}
    assert [r["Étape"] for r in v["summary"]][0] == "Probe" and v["summary"][1]["Dual fit τ0 (s)"]
    mx = comparison_view(res, 1, 1, normalize=NORMALIZE_MAX)
    assert all(np.nanmax(c["normalized"]) <= 1 + 1e-9 for c in mx["curves"])
    narrow = comparison_view(res, 1, 1, tau_range=(1e-4, 1.0))
    assert narrow["grid"][0] == pytest.approx(1e-4) and narrow["grid"][-1] == pytest.approx(1.0)
    assert comparison_view(res, 1, 1, reference_step="conc_3")["diffs"] == []
    assert comparison_view(res, 9, 9) is None
    assert NORMALIZE_AREA == v["normalize"]


def test_tracking_views_and_figures(session):
    exp, _ms, res = session
    _drifting(res)
    tr = track_families(res, exp, "miR-21")
    dv = dispersion_view(res, tr, 1, 1)
    assert [len(r["processes"]) for r in dv["rows"]] == [2, 2, 3, 3]   # hors fenêtre exclu de conc_1
    for r in dv["rows"]:
        for p in r["processes"]:
            assert p["lo"] < p["tau0"] < p["hi"]
    fig = P.dispersion_figure(dv)
    assert len(fig.layout.shapes) == 10
    lo, hi = fig.layout.xaxis.range
    edges = [v for r in dv["rows"] for p in r["processes"] for v in (p["lo"], p["hi"])]
    assert 10 ** lo <= min(edges) and 10 ** hi >= max(edges)          # les bandes ne sont jamais coupées
    sv = family_steps_view(res, tr, 1, 1)
    assert sv["steps"][0] == "Probe" and len(sv["series"]) == 3
    ct = [s for s in sv["series"] if s["family"] == tr.families[1].index][0]
    assert np.all(np.isfinite(ct["R_sd"]))                            # ≥ 2 réplicats à chaque étape
    sfig = P.family_steps_figure(sv)
    assert sfig.layout.yaxis.type == "log" and sfig.data[0].error_y.visible
    dec = decomposition_all_view(res, tr, 1, 1)
    assert len(dec["panels"]) == 4
    assert len(P.decomposition_all_figure(dec).layout.annotations) == 4
    v = comparison_view(res, 1, 1, tracking=tr)
    hm = P.drt_map_figure(v)
    assert hm.data[0].type == "heatmap" and np.asarray(hm.data[0].z).shape == (4, v["grid"].size)
    ab = P.comparison_absolute_figure(v, separate_first=True)
    assert ab.data[0].yaxis == "y2" and all(t.yaxis == "y" for t in ab.data[1:])
    assert all(t.yaxis == "y" for t in P.comparison_absolute_figure(v, separate_first=False).data)
    assert len(P.comparison_difference_figure(v).data) == 3
    assert P.family_color(1) == P.FAMILY_COLORS[0] and P.family_color(None) == P.UNASSIGNED_COLOR


def test_no_view_without_dual_fit(session):
    exp, _ms, res = session
    tr = track_families(res, exp, "miR-21")
    assert dispersion_view(res, tr, 1, 1) is None and decomposition_all_view(res, tr, 1, 1) is None
