"""Sous-onglets DRT (phase 5) : vues de données (``core/drt_views.py``), figures
(``plotting/drt_plots.py``) et textes d'aide de chaque figure.

Les vues ne recalculent rien : on vérifie qu'elles relisent exactement les enregistrements
(bornes des pics, ensemble PFRT, processus du dual fit, résidus, moyenne ± écart-type des réplicats)
et que les figures reçoivent tout ce qu'elles tracent.
"""

import ast
import copy
from pathlib import Path

import numpy as np
import pytest

from core.drt_optional import DUAL_FIT, PFRT
from core.drt_views import (DUAL_YLIM_FACTOR, csv_bytes, drt_view, dual_view, fits_view, kk_view, peaks_view,
                            pfrt_view, replicates_view)
from fits.voigt import fit_voigt, voigt_impedance
from plotting import drt_plots as P
from tests.test_drt_optional import _dual, _fake_pfrt
from ui import help_texts as H

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def _session():
    from tests.v3_data import build_session
    return build_session()


@pytest.fixture
def res(_session):
    return copy.deepcopy(_session)[2]


def _mean(res):
    g = next(g for g in res.eis.groups.values() if g.mean_key and res.eis.spectra[g.mean_key].drt is not None)
    return g, res.eis.spectra[g.mean_key]


# ─────────────────────────────────────────────────────────────────────────────
# CSV
# ─────────────────────────────────────────────────────────────────────────────

def test_csv_is_exact_and_tolerates_ragged_columns():
    out = csv_bytes({"a": [0.1, float("nan"), 3.0], "b": ["x,y"], "c": np.array([1e-12])}).decode("utf-8")
    lines = out.splitlines()
    assert lines[0] == "a,b,c"
    assert lines[1] == "0.1,x;y,1e-12"            # repr : aller-retour exact ; virgule du texte neutralisée
    assert lines[2] == ",," and lines[3] == "3.0,,"
    assert float(lines[1].split(",")[0]) == 0.1


# ─────────────────────────────────────────────────────────────────────────────
# Vues
# ─────────────────────────────────────────────────────────────────────────────

def test_drt_view_is_sorted_with_band_and_measured_window(res):
    _g, sp = _mean(res)
    v = drt_view(sp)
    assert np.all(np.diff(v["tau"]) > 0)
    assert v["window"] == pytest.approx((1 / (2 * np.pi * sp.f.max()), 1 / (2 * np.pi * sp.f.min())))
    assert set(v["columns"]) == {"tau_s", "gamma_Ohm", "gamma_lo95_Ohm", "gamma_hi95_Ohm"}
    sp.drt.gamma_lo = sp.drt.gamma_hi = None
    assert "gamma_lo95_Ohm" not in drt_view(sp)["columns"]
    sp.drt = None
    assert drt_view(sp) is None


def test_peaks_view_reuses_the_stored_bounds(res):
    _g, sp = _mean(res)
    v = peaks_view(sp)
    rows = sp.drt.peaks.rows
    assert len(v["peaks"]) == len(rows)
    for p, r in zip(v["peaks"], rows):
        assert v["tau"][p["i0"]] == r["tau_left_bound_s"] and v["tau"][p["i1"]] == r["tau_right_bound_s"]
        sl = slice(p["i0"], p["i1"] + 1)
        area = v["columns"][f"area_peak{r['Peak']}_Ohm"]
        assert np.trapezoid(area[sl], np.log(v["tau"][sl])) == pytest.approx(r["R_peak_Ohm"], rel=1e-9)
        assert np.all(area[:p["i0"]] == 0) and np.all(area[p["i1"] + 1:] == 0)
    sp.drt.extras.pop("peaks")
    assert peaks_view(sp) is None


def test_pfrt_view_needs_the_computation_and_switches_scale(res):
    g, sp = _mean(res)
    assert pfrt_view(sp) is None
    p = _fake_pfrt()(sp, factors=tuple(np.logspace(-1, 1, 11)))
    p["curve_norm"] = [0.5] * len(p["tau"])
    p["gamma_base"], p["tau_ensemble"] = [1.0] * len(p["tau"]), p["tau"]
    p["ensemble"] = [[1.0] * len(p["tau"])] * 11
    sp.drt.extras[PFRT] = p
    a, b = pfrt_view(sp, False), pfrt_view(sp, True)
    assert a["curve"][0] == 0.9 and b["curve"][0] == 0.5 and "PFRT_prob" in a["columns"] and "PFRT_rel" in b["columns"]
    assert a["same_fit"] is False and a["gamma_lo"] is None                  # DRT bayes_drt2 : DRT de base, sans bande
    assert sum(k.startswith("gamma_factor") for k in a["columns"]) == 11


def test_dual_view_caps_the_axis_and_reports_cut_peaks(res):
    _g, sp = _mean(res)
    assert dual_view(sp) is None
    d = _dual()
    d["criterion"], d["total_gamma"] = "bic", None
    d["element_gamma"]["HN3"] = list(np.asarray(d["element_gamma"]["HN3"]) * 1e3)   # processus « quasi idéal »
    sp.drt.extras[DUAL_FIT] = d
    v = dual_view(sp)
    assert list(v["q"]) == [1.0, 2.0] and v["bayes"]["bic"][1] == 1.0
    assert v["ylim"] == pytest.approx(DUAL_YLIM_FACTOR * np.nanmax(v["drt"]))
    assert v["cut"] == [2]                                                      # HN1+HN2 fusionnés, HN3 coupé
    assert [r["element"] for r in v["processes"]] == ["HN1+HN2", "HN3"]


def test_fits_view_models_and_residuals(res):
    _g, sp = _mean(res)
    v = fits_view(sp)
    assert set(v["models"]) == {"Reconstruction DRT", "Circuit RC (τ aux pics)", "Circuit ajusté"}
    Z = sp.Zre - 1j * sp.Zim
    t = sp.drt.peaks
    ref = fit_voigt(sp.f, Z, t.column("tau_peak_s")).Z_fit                    # même fit, refait ici pour le test
    np.testing.assert_allclose(v["models"]["Circuit RC (τ aux pics)"], ref, rtol=1e-9)
    zfit = v["models"]["Circuit ajusté"]
    np.testing.assert_allclose(v["residuals"]["Circuit ajusté"]["re_pct"], 100 * (Z - zfit).real / np.abs(Z))
    np.testing.assert_allclose(v["residuals"]["Circuit ajusté"]["im_pct"], -100 * (Z - zfit).imag / np.abs(Z))
    sp.drt, sp.fit = None, None
    assert fits_view(sp)["models"] == {}


def test_voigt_impedance_reproduces_a_fit():
    f = np.logspace(5, -1, 30)
    Z = 20 + 1j * 2 * np.pi * f * 1e-6 + 500 / (1 + 1j * 2 * np.pi * f * 1e-4)
    v = fit_voigt(f, Z, [1e-4])
    np.testing.assert_allclose(voigt_impedance(f, v.R_inf, v.L, v.R, v.tau), v.Z_fit, rtol=1e-12)


def test_kk_view_reads_the_stored_indicators(res):
    _g, sp = _mean(res)
    v = kk_view(sp)
    assert v["M"] == sp.kk_details["M"] and list(v["res_re_pct"]) == sp.kk_details["res_re_pct"]
    sp.kk_details = {}
    assert kk_view(sp) is None


def test_replicates_view_mean_and_sd_of_the_replicate_drts(res):
    g, _sp = _mean(res)
    v = replicates_view(res, g.key)
    arr = np.array([c for _l, c in v["curves"]])
    np.testing.assert_allclose(v["avg"], arr.mean(axis=0))
    np.testing.assert_allclose(v["sd"], arr.std(axis=0, ddof=1))              # ddof = 1
    with_drt = [k for k in g.replicate_keys if res.eis.spectra[k].drt is not None]
    assert v["n_replicates"] == len(with_drt) >= 2 and v["mean_spectrum"] is not None
    assert [lab for lab, _z, _i in v["nyquist"]][-1] == "moyenne"
    assert v["reproducibility"] and all(r["found_in_files"].endswith(f"/{len(with_drt)}")
                                        for r in v["reproducibility"])
    for k in g.replicate_keys[1:]:
        res.eis.spectra[k].drt = None
    one = replicates_view(res, g.key)
    assert one["n_replicates"] == 1 and np.all(np.isnan(one["sd"]))         # un seul réplicat : pas de barre
    assert replicates_view(res, "inconnu") is None


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def test_drt_figure_band_and_grey_zones(res):
    _g, sp = _mean(res)
    v = drt_view(sp)
    fig = P.drt_ci_figure(v)
    assert [t.name for t in fig.data][0].startswith("Intervalle")
    assert len(fig.layout.shapes) == 2 and fig.layout.xaxis.type == "log"      # deux zones hors fenêtre


def test_peak_area_figure_has_one_area_per_peak_with_its_resistance(res):
    _g, sp = _mean(res)
    v = peaks_view(sp)
    fig = P.peaks_area_figure(v)
    areas = [t for t in fig.data if t.fill == "tozeroy"]
    assert len(areas) == len(v["peaks"]) and all("R = " in t.name for t in areas)
    assert sum(s.type == "line" for s in fig.layout.shapes) == len(v["peaks"])  # τ des pics en pointillé


def test_optional_figures(res):
    _g, sp = _mean(res)
    p = _fake_pfrt()(sp, factors=tuple(np.logspace(-1, 1, 11)))
    p.update(curve_norm=[0.5] * len(p["tau"]), gamma_base=[1.0] * len(p["tau"]), tau_ensemble=p["tau"],
             ensemble=[list(np.linspace(0, 1, len(p["tau"])))] * 11,
             weights_rel=list(np.linspace(0, 1, 11)))
    sp.drt.extras[PFRT] = p
    v = pfrt_view(sp)
    fig = P.pfrt_figure(v)
    assert fig.data[-1].yaxis == "y2"                                           # PFRT sur l'axe droit
    assert len([t for t in P.pfrt_ensemble_figure(v).data if t.mode == "lines"]) == 11
    sens = P.pfrt_sensitivity_figure(v)
    lines = [t for t in sens.data if t.mode == "lines"]
    assert lines[-1].line.width == pytest.approx(3.5)                          # poids 1 : la plus épaisse
    d = _dual()
    d["criterion"] = "lml"
    d["element_gamma"]["HN3"] = list(np.asarray(d["element_gamma"]["HN3"]) * 1e3)
    sp.drt.extras[DUAL_FIT] = d
    dv = dual_view(sp)
    bf = P.bayes_factors_figure(dv)
    assert [t.line.width for t in bf.data] == [1.5, 4, 1.5]                    # LML (utilisé) en gras
    dec = P.dual_decomposition_figure(dv)
    assert tuple(dec.layout.yaxis.range) == pytest.approx((0, dv["ylim"]))
    assert any("coupé" in a.text for a in dec.layout.annotations)


def test_fit_figures(res):
    _g, sp = _mean(res)
    v = fits_view(sp)
    nyq = P.fits_nyquist_figure(v)
    assert nyq.layout.yaxis.scaleanchor == "x" and len(nyq.data) == 4
    assert all("RMS" in t.name for t in nyq.data[1:])
    resf = P.fit_residuals_figure(v)
    assert len(resf.data) == 3 * 3                                             # 3 modèles × (Re, Im, module)


def test_replicate_figures(res):
    g, _sp = _mean(res)
    v = replicates_view(res, g.key)
    fig = P.replicates_drt_figure(v)
    names = [t.name for t in fig.data]
    assert names[0].startswith("Moyenne des réplicats ±") and "DRT du spectre moyen" in names
    assert sum(n.startswith("Réplicat") for n in names) == v["n_replicates"]
    assert P.replicates_nyquist_figure(v).layout.yaxis.scaleanchor == "x"


# ─────────────────────────────────────────────────────────────────────────────
# Textes d'aide : un menu complet par figure
# ─────────────────────────────────────────────────────────────────────────────

def test_every_figure_of_the_subtabs_has_a_complete_help_menu():
    tree = ast.parse((REPO / "ui" / "drt_tabs.py").read_text(encoding="utf-8"))
    used = {n.args[2].value for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_figure" and len(n.args) >= 3
            and isinstance(n.args[2], ast.Constant)}
    cal = ast.parse((REPO / "ui" / "calibration_tabs.py").read_text(encoding="utf-8"))
    used |= {n.slice.value for n in ast.walk(cal) if isinstance(n, ast.Subscript)
             and isinstance(n.value, ast.Attribute) and n.value.attr == "FIGURE_HELP"
             and isinstance(n.slice, ast.Constant)}
    assert used == set(H.FIGURE_HELP)
    for key, text in {**H.FIGURE_HELP, "guide": H.DRT_GUIDE}.items():
        titles = [t for t, _ in text["sections"]]
        assert len(titles) >= 5 and all(body.strip() for _t, body in text["sections"]), key
        if key != "guide":
            assert titles[0].startswith("Ce que montre") and "calcul" in titles[1], key
            assert any(t.startswith(("Comment le lire", "Comment la lire")) for t in titles), key
            assert any("surveiller" in t for t in titles) and titles[-1] == "Limites", key
    guide = H.how_to_read_markdown(H.DRT_GUIDE).lower()
    for words in ("τ", "r = ∫ γ d ln τ", "fenêtre mesurée", "épaulement", "pseudo-pics"):
        assert words in guide, words


def test_every_figure_follows_the_day_night_theme(res):
    from plotting.theme import get_theme

    g, sp = _mean(res)
    figs = [P.drt_ci_figure(drt_view(sp), theme_mode="dark"), P.peaks_area_figure(peaks_view(sp), theme_mode="dark"),
            P.fits_nyquist_figure(fits_view(sp), theme_mode="dark"),
            P.fit_residuals_figure(fits_view(sp), theme_mode="dark"),
            P.replicates_drt_figure(replicates_view(res, g.key), theme_mode="dark"),
            P.replicates_nyquist_figure(replicates_view(res, g.key), theme_mode="dark")]
    dark = get_theme("dark")
    for fig in figs:
        assert fig.layout.paper_bgcolor == dark["paper_bg"] and fig.layout.plot_bgcolor == dark["bg"]
