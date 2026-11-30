"""Calculs optionnels (phase 4) : PFRT, dual fit, recoupement — post-traitements, arrière-plan, échecs isolés.

* ``core/drt_optional.py`` : réglages, fusion des doublons, tables, colonnes de la table des pics,
  durées (logique pure, partout) ;
* ``core.analysis.DRTExtrasRun`` : moteurs FACTICES (partout) — un calcul en échec n'arrête ni les
  autres calculs du spectre ni les autres spectres ;
* ``drt.engine_hybdrt.run_pfrt`` / ``run_dual_fit`` réels sur un Randles (sautés sans l'extra DRT) ;
* circuit prédéfini « CPE du script » et ses grandeurs dérivées.
"""

import json
import math

import numpy as np
import pytest

from core.drt_optional import (CROSSCHECK, DUAL_CANDIDATE_COLUMNS, DUAL_FIT, DUAL_PROCESS_COLUMNS,
                               OPTIONAL_PEAK_COLUMNS, PFRT, OptionalSettings, annotate_peaks, dual_candidate_rows,
                               dual_process_gammas, dual_process_rows, estimate_seconds, measured_seconds,
                               merge_duplicates)
from core.drt_peaks import PeakSettings, analyze_peaks

TAU = np.logspace(-6, 1, 700)


def _ln(R, t0, s=0.4):
    return R * np.exp(-0.5 * ((np.log(TAU) - np.log(t0)) / s) ** 2) / (s * np.sqrt(2 * np.pi))


# ─────────────────────────────────────────────────────────────────────────────
# Réglages
# ─────────────────────────────────────────────────────────────────────────────

def test_optional_settings_defaults_validation_and_config():
    from core.config import AppSettings, config_to_dict, load_config
    from pydantic import ValidationError

    st = OptionalSettings()
    assert st.pfrt_factors == pytest.approx(tuple(np.logspace(-1, 1, 11)))
    assert OptionalSettings.from_config(config_to_dict(load_config())) == st
    assert OptionalSettings.from_config(None) == st
    for bad in (dict(dual_criterion="aic"), dict(pfrt_n_factors=1), dict(pfrt_log10_min=1.0),
                dict(merge_dec=2.0), dict(near_ideal_beta=0.0)):
        with pytest.raises(ValueError):
            OptionalSettings(**bad)
    with pytest.raises(ValidationError, match="criterion"):
        AppSettings.model_validate({"fit": {"drt": {"dual_fit": {"criterion": "aic"}}}})
    with pytest.raises(ValidationError, match="n_facteurs"):
        AppSettings.model_validate({"fit": {"drt": {"pfrt": {"n_facteurs": 5}}}})
    cfg = config_to_dict(AppSettings.model_validate({"fit": {"drt": {"pfrt": {"n_factors": 5},
                                                                     "dual_fit": {"criterion": "lml"}}}}))
    assert len(OptionalSettings.from_config(cfg).pfrt_factors) == 5
    assert OptionalSettings.from_config(cfg).dual_criterion == "lml"


# ─────────────────────────────────────────────────────────────────────────────
# Dual fit : fusion et tables
# ─────────────────────────────────────────────────────────────────────────────

def _dual():
    procs = [{"element": "HN1", "tau0_s": 1e-3, "tau_peak_s": 1e-3, "R_Ohm": 1000.0, "alpha_asymmetry": 1.0,
              "beta_broadening": 0.9, "inside_measured_range": True},
             {"element": "HN2", "tau0_s": 1.2e-3, "tau_peak_s": 1.2e-3, "R_Ohm": 500.0, "alpha_asymmetry": 0.8,
              "beta_broadening": 0.95, "inside_measured_range": True},
             {"element": "HN3", "tau0_s": 0.3, "tau_peak_s": 0.3, "R_Ohm": 500.0, "alpha_asymmetry": 1.0,
              "beta_broadening": 0.99, "inside_measured_range": False}]
    eg = {"HN1": list(_ln(1000.0, 1e-3)), "HN2": list(_ln(500.0, 1.2e-3)), "HN3": list(_ln(500.0, 0.3, 0.1))}
    cands = [{"model_id": 1.0, "num_peaks": 1.0, "llh": -300.0, "bic": 610.0, "lml": -320.0, "lml-bic": -315.0,
              "B_bic": 1e-50, "B_lml": 1e-40, "B_lml-bic": 1e-45, "is_best": False},
             {"model_id": 2.0, "num_peaks": 2.0, "llh": -100.0, "bic": 220.0, "lml": -130.0, "lml-bic": -120.0,
              "B_bic": 1.0, "B_lml": 1.0, "B_lml-bic": 1.0, "is_best": True}]
    return {"processes": procs, "element_gamma": eg, "tau": list(TAU), "candidates": cands, "best_q": 3}


def test_elements_closer_than_merge_dec_are_one_process():
    d = _dual()
    out = merge_duplicates(d["processes"], d["element_gamma"], merge_dec=0.10)    # log10(1,2) = 0,079 < 0,10
    assert [p["element"] for p in out] == ["HN1+HN2", "HN3"]
    assert out[0]["R_Ohm"] == 1500.0 and out[0]["merged"] and not out[1]["merged"]
    w = 1000.0 / 1500.0
    assert out[0]["tau0_s"] == pytest.approx(math.exp(w * math.log(1e-3) + (1 - w) * math.log(1.2e-3)))
    np.testing.assert_allclose(out[0]["gamma"], _ln(1000.0, 1e-3) + _ln(500.0, 1.2e-3))
    assert len(merge_duplicates(d["processes"], d["element_gamma"], merge_dec=0.0)) == 3
    assert d["processes"][0]["R_Ohm"] == 1000.0                              # l'entrée n'est pas modifiée


def test_process_rows_fractions_capacities_and_near_ideal_flag():
    rows = dual_process_rows(_dual(), OptionalSettings())
    assert [tuple(r) for r in rows] == [DUAL_PROCESS_COLUMNS] * 2
    assert [r["Process"] for r in rows] == [1, 2]
    assert [r["R_fraction_pct"] for r in rows] == pytest.approx([75.0, 25.0])
    assert rows[0]["C_F"] == pytest.approx(rows[0]["tau0_s"] / 1500.0)
    assert [r["near_ideal_RC"] for r in rows] == [False, True]               # β = 0,99 ≥ 0,98
    assert rows[1]["inside_measured_range"] is False
    assert rows[1]["tau_peak_s"] == pytest.approx(0.3, rel=0.03)
    assert len(dual_process_gammas(_dual())) == 2
    assert dual_process_rows(None) == [] and dual_candidate_rows(None) == []
    cands = dual_candidate_rows(_dual())
    assert [tuple(r) for r in cands] == [DUAL_CANDIDATE_COLUMNS] * 2 and cands[1]["is_best"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Table des pics : colonnes optionnelles
# ─────────────────────────────────────────────────────────────────────────────

def test_peaks_get_pfrt_probability_ensemble_stability_and_crosscheck():
    table = analyze_peaks(TAU, _ln(1000.0, 1e-3) + _ln(500.0, 0.3))
    curve = np.where(np.abs(np.log10(TAU) - np.log10(1e-3)) < 0.1, 0.95, 0.05)
    pfrt = {"tau": list(TAU), "curve_abs": list(curve), "weights_rel": [1.0, 0.5, 0.0],
            "ensemble_peak_tau": [[1e-3, 0.3], [1e-3], [0.3]]}
    annotate_peaks(table, pfrt=pfrt, crosscheck_peak_tau=[1.1e-3], settings=PeakSettings())
    r1, r2 = table.rows
    assert r1["PFRT_p"] == pytest.approx(0.95) and r2["PFRT_p"] == pytest.approx(0.05)
    assert r1["ensemble_stability_pct"] == pytest.approx(100.0)              # présent dans les DRT de poids > 0
    assert r2["ensemble_stability_pct"] == pytest.approx(100 * 1.0 / 1.5)    # absent du 2e membre (poids 0,5)
    assert (r1["found_in_bayes_drt2"], r2["found_in_bayes_drt2"]) == ("oui", "non")


def test_no_optional_column_without_its_computation():
    table = analyze_peaks(TAU, _ln(1000.0, 1e-3))
    annotate_peaks(table)
    assert not set(OPTIONAL_PEAK_COLUMNS) & set(table.rows[0])
    annotate_peaks(table, crosscheck_peak_tau=[])
    assert table.rows[0]["found_in_bayes_drt2"] == "non" and "PFRT_p" not in table.rows[0]
    assert annotate_peaks(None) is None


def test_duration_estimate_uses_measured_values_when_available():
    assert estimate_seconds([PFRT, DUAL_FIT], 4) == pytest.approx(4 * (3.0 + 1.0))
    assert estimate_seconds([PFRT], 4, {PFRT: 0.5}, workers=2) == pytest.approx(1.0)
    assert estimate_seconds([], 10) == 0.0

    class R:
        def __init__(self, ex):
            self.extras = ex
    recs = [R({PFRT: {"duration_s": 1.0}}), R({PFRT: {"duration_s": 3.0}, DUAL_FIT: {"duration_s": 0.4}}), R({}),
            None]
    assert measured_seconds(recs) == {PFRT: 2.0, DUAL_FIT: 0.4}


# ─────────────────────────────────────────────────────────────────────────────
# DRTExtrasRun : arrière-plan, échec isolé (moteurs factices)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def _session():
    from tests.v3_data import build_session
    return build_session()                        # ~20 s : construite une fois par module


@pytest.fixture
def session(_session):
    import copy
    return copy.deepcopy(_session)                # chaque test modifie SA copie


@pytest.fixture
def results_with_peaks(session):
    return session[2]


def _fake_pfrt(fail_keys=()):
    def run(sp, factors=None, **kw):
        if sp.label in fail_keys:
            raise RuntimeError("PFRT : échec simulé")
        tau = list(np.logspace(-6, 1, 80))
        return {"tau": tau, "curve_abs": [0.9] * 80, "curve_norm": [1.0] * 80, "factors": list(factors),
                "weights_rel": [1.0] * len(factors), "ensemble_peak_tau": [[3e-3]] * len(factors),
                "duration_s": 0.25}
    return run


def _fake_dual(sp, criterion="bic", **kw):
    d = _dual()
    d.update(criterion=criterion, duration_s=0.5)
    return d


def _patch(monkeypatch, pfrt_fail=(), dual=_fake_dual, available=True):
    import drt.engine as eng
    monkeypatch.setattr(eng, "run_pfrt", _fake_pfrt(pfrt_fail))
    monkeypatch.setattr(eng, "run_dual_fit", dual)
    monkeypatch.setattr(eng, "engine_available",
                        lambda engine=None: (True, None) if available else (False, "extra absent"))


def test_one_failing_computation_stops_neither_the_others_nor_the_other_spectra(results_with_peaks, monkeypatch):
    from core.analysis import DRTExtrasRun

    res = results_with_peaks
    means = [g.mean_key for g in res.eis.groups.values() if g.mean_key and res.eis.spectra[g.mean_key].drt]
    bad = means[0]
    _patch(monkeypatch, pfrt_fail={bad})
    run = DRTExtrasRun(res, means, {"fit": {"drt": {}}}, [PFRT, DUAL_FIT], executor_kind="sync")
    assert run.wait(timeout=60) and run.finished
    assert run.errors() == {bad: {PFRT: "PFRT : échec simulé"}}
    for k in means:
        ex = res.eis.spectra[k].drt.extras
        assert ex[DUAL_FIT]["best_q"] == 3                                    # le dual fit du spectre en échec passe
        assert (PFRT in ex) is (k != bad)
        rows = res.eis.spectra[k].drt.peaks.rows
        assert ("PFRT_p" in rows[0]) is (k != bad)
    assert res.eis.spectra[bad].drt.extras["optional_errors"] == {PFRT: "PFRT : échec simulé"}
    assert [(f.key, f.stage) for f in res.failures if f.stage in (PFRT, DUAL_FIT)] == [(bad, PFRT)]
    # Nouveau calcul réussi : l'échec précédent disparaît.
    _patch(monkeypatch)
    run2 = DRTExtrasRun(res, [bad], {"fit": {"drt": {}}}, [PFRT], executor_kind="sync")
    assert run2.wait(timeout=60) and run2.errors() == {}
    assert "optional_errors" not in res.eis.spectra[bad].drt.extras
    assert not [f for f in res.failures if f.key == bad and f.stage == PFRT]


def test_a_crashed_task_is_reported_for_each_requested_computation(results_with_peaks, monkeypatch):
    from core.analysis import DRTExtrasRun

    def boom(*a, **k):
        raise ZeroDivisionError("bug")             # hors contrat : la tâche entière échoue
    _patch(monkeypatch, dual=boom)
    res = results_with_peaks
    key = next(g.mean_key for g in res.eis.groups.values() if g.mean_key)
    run = DRTExtrasRun(res, [key], {"fit": {"drt": {}}}, [PFRT, DUAL_FIT], executor_kind="sync")
    assert run.wait(timeout=60)
    errs = run.errors()[key]
    assert set(errs) == {PFRT, DUAL_FIT} and "ZeroDivisionError" in errs[DUAL_FIT]
    assert res.eis.spectra[key].drt.extras["optional_errors"].keys() == {PFRT, DUAL_FIT}


def test_spectra_without_drt_are_skipped_and_reported(results_with_peaks, monkeypatch):
    from core.analysis import DRTExtrasRun

    _patch(monkeypatch)
    res = results_with_peaks
    key = next(iter(res.eis.spectra))
    res.eis.spectra[key].drt = None
    run = DRTExtrasRun(res, [key, "inconnu"], {"fit": {"drt": {}}}, [DUAL_FIT], executor_kind="sync")
    assert run.wait(timeout=60) and run.progress == (0, 0)
    assert set(run.errors()) == {key, "inconnu"}


def test_invalid_requests_are_refused_before_any_computation(results_with_peaks, monkeypatch):
    from core.analysis import DRTExtrasRun, InvalidAnalysisInput

    res = results_with_peaks
    keys = list(res.eis.spectra)[:1]
    _patch(monkeypatch)
    with pytest.raises(InvalidAnalysisInput, match="inconnu"):
        DRTExtrasRun(res, keys, {}, ["ensemble"], executor_kind="sync")
    with pytest.raises(InvalidAnalysisInput, match="aucun"):
        DRTExtrasRun(res, keys, {}, [], executor_kind="sync")
    with pytest.raises(InvalidAnalysisInput, match="criterion"):
        DRTExtrasRun(res, keys, {"fit": {"drt": {"dual_fit": {"criterion": "aic"}}}}, [DUAL_FIT],
                     executor_kind="sync")
    _patch(monkeypatch, available=False)
    with pytest.raises(InvalidAnalysisInput, match="extra absent"):
        DRTExtrasRun(res, keys, {}, [PFRT], executor_kind="sync")
    with pytest.raises(InvalidAnalysisInput, match="bayes_drt2"):
        DRTExtrasRun(res, keys, {}, [CROSSCHECK], executor_kind="sync")


def test_optional_results_survive_the_archive(session, monkeypatch):
    from core.analysis import DRTExtrasRun
    from exports.archive import read_archive, write_archive
    from tests.synthetic_data import make_config

    exp, ms, res = session
    _patch(monkeypatch)
    keys = [g.mean_key for g in res.eis.groups.values() if g.mean_key]
    assert DRTExtrasRun(res, keys, {"fit": {"drt": {}}}, [PFRT, DUAL_FIT], executor_kind="sync").wait(timeout=60)
    _e, _m, back = read_archive(write_archive(exp, ms, res, make_config()))
    for k in keys:
        assert back.eis.spectra[k].drt.extras == json.loads(json.dumps(res.eis.spectra[k].drt.extras))
        assert back.eis.spectra[k].drt.peaks.rows[0]["PFRT_p"] == pytest.approx(0.9)


# ─────────────────────────────────────────────────────────────────────────────
# hybrid-drt réel
# ─────────────────────────────────────────────────────────────────────────────

def _randles_spectrum():
    import drt.engine as eng
    ok, why = eng.engine_available("hybdrt")
    if not ok:
        pytest.skip(f"hybrid-drt indisponible : {why}")
    from core.models import EISSpectrum
    from tests.synthetic_data import noisy_arrays
    f, zr, zi = noisy_arrays(3000.0)                       # R_D = 900 Ω
    return EISSpectrum(label="r", f=np.asarray(f), Zre=np.asarray(zr), Zim=np.asarray(zi), concentration=0.0,
                       step="probe", n_points=len(f))


def test_real_dual_fit_finds_charge_transfer_and_diffusion():
    import drt.engine as eng
    sp = _randles_spectrum()
    d = eng.run_dual_fit(sp)
    assert json.loads(json.dumps(d)) is not None
    assert d["best_q"] == 2 and d["criterion"] == "bic"
    assert sum(c["is_best"] for c in d["candidates"]) == 1
    rows = dual_process_rows(d)
    assert [r["R_Ohm"] for r in rows] == pytest.approx([3000.0, 900.0], rel=0.05)
    assert all(r["inside_measured_range"] for r in rows)


def test_real_pfrt_gives_high_probability_to_both_peaks():
    import drt.engine as eng
    from core.analysis import peak_table_of
    sp = _randles_spectrum()
    p = eng.run_pfrt(sp)
    assert len(p["factors"]) == 11 == len(p["ensemble"]) == len(p["weights_rel"]) == len(p["ensemble_peak_tau"])
    assert max(p["weights_rel"]) == pytest.approx(1.0) and 0 <= min(p["curve_abs"]) and max(p["curve_abs"]) <= 1
    assert len(p["tau_ensemble"]) == len(p["ensemble"][0]) < len(p["tau"])
    fr = eng.fit_drt(sp, engine="hybdrt")
    table = annotate_peaks(peak_table_of(fr, sp.f, sp.Zre, sp.Zim, PeakSettings()), pfrt=p)
    assert [r["PFRT_p"] > 0.9 for r in table.rows] == [True, True]
    assert all(r["ensemble_stability_pct"] > 50 for r in table.rows)


def test_real_optional_computations_reject_invalid_requests():
    import drt.engine as eng
    sp = _randles_spectrum()
    with pytest.raises(ValueError, match="critère"):
        eng.run_dual_fit(sp, criterion="aic")
    with pytest.raises(ValueError, match="facteurs"):
        eng.run_pfrt(sp, factors=[1.0])


# ─────────────────────────────────────────────────────────────────────────────
# Circuit prédéfini « CPE du script » et grandeurs dérivées
# ─────────────────────────────────────────────────────────────────────────────

def test_cpe_preset_is_exactly_the_script_model_and_is_a_valid_circuit():
    from circuit import parse_circuit
    from core.analysis import circuit_from_dict
    from core.circuit_presets import CPE_SCRIPT_CIRCUIT, PRESET_CONFIG, PRESET_CPE_SCRIPT, presets
    from tests.synthetic_data import make_config

    Z, names = parse_circuit(CPE_SCRIPT_CIRCUIT["expression"])
    assert set(names) == set(CPE_SCRIPT_CIRCUIT["parameters"])
    w = 2 * np.pi * np.logspace(5, -1, 40)
    p = dict(Re=200.0, Re_prime=20.0, Cb=1e-9, Qdl=2e-6, alpha=0.9, Rct=3000.0, R_D=900.0, tau_d=0.5)
    jw, a = 1j * w, np.sqrt(1j * w * p["tau_d"])
    script = p["Re"] + 1 / (jw * p["Cb"] + 1 / (p["Re_prime"] + 1 / (p["Qdl"] * jw ** p["alpha"] + 1 / p["Rct"])
                                                + p["R_D"] * np.tanh(a) / a))
    assert np.max(np.abs(Z(w, **p) - script) / np.abs(script)) < 1e-12
    for prm in CPE_SCRIPT_CIRCUIT["parameters"].values():
        assert prm["lower"] <= prm["initial"] <= prm["upper"]
    assert circuit_from_dict(CPE_SCRIPT_CIRCUIT, make_config()).to_dict()["target_param"] == "Rct"
    choices = presets(make_config())
    assert list(choices) == [PRESET_CONFIG, PRESET_CPE_SCRIPT]
    assert choices[PRESET_CONFIG]["expression"] == make_config()["fit"]["circuit"]["expression"]


def test_cpe_derived_quantities():
    from core.circuit_presets import cpe_derived

    p = dict(Re=200.0, Re_prime=20.0, Qdl=2e-6, alpha=0.9, Rct=3000.0)
    d = cpe_derived(p)
    assert d["C_eff_HsuMansfeld_F"] == pytest.approx(2e-6 ** (1 / 0.9) * 3000.0 ** (0.1 / 0.9))
    assert d["C_eff_Brug_F"] == pytest.approx(2e-6 ** (1 / 0.9) * (1 / 220.0 + 1 / 3000.0) ** (-0.1 / 0.9))
    assert d["f_char_Hz"] == pytest.approx(1 / (2 * math.pi * (2e-6 * 3000.0) ** (1 / 0.9)))
    ideal = cpe_derived(dict(Re=1.0, Qdl=1e-6, alpha=1.0, Rct=1000.0))
    assert ideal["C_eff_HsuMansfeld_F"] == pytest.approx(1e-6) and ideal["C_eff_Brug_F"] == pytest.approx(1e-6)
    assert cpe_derived({"Rct": 1.0}) == {}
    assert all(math.isnan(v) for v in cpe_derived(dict(Qdl=-1.0, alpha=0.9, Rct=1.0)).values())


def test_derived_columns_only_for_the_cpe_preset(results_with_peaks):
    from core.circuit_presets import CPE_SCRIPT_CIRCUIT
    from core.report_tables import rct_rows

    res = results_with_peaks
    assert "C_eff_HsuMansfeld_F" not in rct_rows(res)[0]
    res.eis.circuit = {**res.eis.circuit, "expression": CPE_SCRIPT_CIRCUIT["expression"]}
    row = rct_rows(res)[0]
    assert {"C_eff_HsuMansfeld_F", "C_eff_Brug_F", "f_char_Hz"} <= set(row)


def test_optional_glossaries_cover_their_columns():
    from ui import help_texts as H

    assert set(H.OPTIONAL_PEAK_GLOSSARY) == set(OPTIONAL_PEAK_COLUMNS)
    assert set(H.DUAL_CANDIDATE_GLOSSARY) == set(DUAL_CANDIDATE_COLUMNS)
    assert set(H.DUAL_PROCESS_GLOSSARY) == set(DUAL_PROCESS_COLUMNS)
    assert H.OPTIONAL_HOW_TO_READ["sections"][-1][0] == "Limites"
