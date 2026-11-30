"""Analyse des pics de γ(τ) (``core/drt_peaks.py``) et fit RC à τ fixés (``fits/voigt.py``).

Cas du plan (§8 « Pics ») : R d'un pic connu à ±5 %, deux processus séparés → deux pics bornés
à la vallée, épaulement → borne au point de plus forte courbure. γ(τ) analytiques (log-normales
d'aire connue) pour la logique pure ; moteur hybrid-drt réel sur des spectres synthétiques quand
il est disponible.
"""

import json
import math

import numpy as np
import pytest

from core.drt_peaks import (METHOD_CURVATURE, METHOD_MAXIMA, PEAK_COLUMNS, REPRODUCIBILITY_COLUMNS, PeakSettings,
                            PeakTable, analyze_peaks, detect_peaks, peak_limits, peak_reproducibility,
                            snap_to_maxima)
from fits.voigt import fit_voigt

TAU = np.logspace(-7, 2, 1800)          # 200 points par décade
LN = np.log(TAU)


def lognormal(R, tau0, s=0.5):
    """γ d'aire R (Ω) centrée sur ln τ0, écart-type s en ln τ."""
    return R * np.exp(-0.5 * ((LN - np.log(tau0)) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def _idx(t):
    return int(np.argmin(np.abs(LN - np.log(t))))


# ─────────────────────────────────────────────────────────────────────────────
# Cas du plan (§8)
# ─────────────────────────────────────────────────────────────────────────────

def test_single_peak_area_is_its_resistance():
    t = analyze_peaks(TAU, lognormal(1000.0, 1e-3))
    assert t.method == METHOD_MAXIMA and t.n_peaks == 1
    r = t.rows[0]
    assert r["tau_peak_s"] == pytest.approx(1e-3, rel=0.02)
    assert r["R_peak_Ohm"] == pytest.approx(1000.0, rel=0.02)       # flancs jusqu'à 1 % de la hauteur
    assert t.R_pol == pytest.approx(1000.0, rel=1e-3)
    assert t.R_pol_outside_peaks == pytest.approx(t.R_pol - r["R_peak_Ohm"])
    assert r["C_peak_F"] == pytest.approx(r["tau_peak_s"] / r["R_peak_Ohm"])
    assert r["inside_measured_range"] is None                       # pas de fréquences : inconnu


def test_two_separated_processes_give_two_peaks_bounded_at_the_valley():
    g = lognormal(800.0, 1e-5) + lognormal(1500.0, 1e-2)
    t = analyze_peaks(TAU, g)
    assert t.n_peaks == 2
    a, b = _idx(1e-5), _idx(1e-2)
    valley = a + int(np.argmin(g[a:b + 1]))
    assert t.rows[0]["tau_right_bound_s"] == t.rows[1]["tau_left_bound_s"] == pytest.approx(TAU[valley])
    assert t.rows[0]["R_peak_Ohm"] == pytest.approx(800.0, rel=0.01)
    assert t.rows[1]["R_peak_Ohm"] == pytest.approx(1500.0, rel=0.01)
    assert [r["Peak"] for r in t.rows] == [1, 2]


def test_a_shoulder_is_bounded_at_the_point_of_highest_curvature():
    """Épaulement : pas de vallée entre les deux pics → borne = argmax γ'' entre eux. Les deux
    positions viennent de la courbure (moteur hybrid-drt) : une recherche de maxima n'en verrait qu'un."""
    g = lognormal(2000.0, 1e-3, 0.6) + lognormal(400.0, 5e-3, 0.5)
    i1, i2 = _idx(1e-3), _idx(5e-3)
    assert not np.any((g[i1 + 1:i2] <= g[i1:i2 - 1]) & (g[i1 + 1:i2] <= g[i1 + 2:i2 + 1]))  # aucune vallée
    assert detect_peaks(TAU, g).size == 1                                                  # maxima : un seul
    t = analyze_peaks(TAU, g, peak_tau=[1e-3, 5e-3])
    assert t.method == METHOD_CURVATURE and t.n_peaks == 2
    d2 = np.gradient(np.gradient(g, LN), LN)
    j1 = int(snap_to_maxima(TAU, g, [i1])[0])                       # sommet réel du pic 1
    seam = j1 + 1 + int(np.argmax(d2[j1 + 1:i2]))
    assert t.rows[0]["tau_right_bound_s"] == pytest.approx(TAU[seam])
    assert t.rows[1]["tau_left_bound_s"] == pytest.approx(TAU[seam])
    assert t.rows[0]["R_peak_Ohm"] + t.rows[1]["R_peak_Ohm"] == pytest.approx(2400.0, rel=0.02)


# ─────────────────────────────────────────────────────────────────────────────
# Règles de détail
# ─────────────────────────────────────────────────────────────────────────────

def test_outer_bound_follows_edge_frac():
    g = lognormal(1000.0, 1e-3)
    for frac in (0.01, 0.2):
        start, end = peak_limits(TAU, g, [_idx(1e-3)], edge_frac=frac)
        top = g.max()
        assert g[start[0]] <= frac * top and g[start[0] + 1] > frac * top
        assert g[end[0]] <= frac * top and g[end[0] - 1] > frac * top


def test_snap_moves_onto_a_nearby_maximum_but_leaves_a_shoulder():
    g = lognormal(1000.0, 1e-3)
    near = _idx(1e-3 * 10 ** 0.1)                    # 0,1 décade à côté du sommet
    assert snap_to_maxima(TAU, g, [near], 0.15)[0] == int(np.argmax(g))
    far = _idx(1e-3 * 10 ** 0.5)                     # aucun maximum à ±0,15 décade : inchangé
    assert snap_to_maxima(TAU, g, [far], 0.15)[0] == far


def test_maxima_detection_respects_prominence_and_distance():
    g = lognormal(1000.0, 1e-3) + lognormal(10.0, 1e-6, 0.3)          # bosse < 3 % de max γ
    assert detect_peaks(TAU, g).size == 1
    assert detect_peaks(TAU, g, PeakSettings(prominence=0.001)).size == 2
    close = lognormal(1000.0, 1e-3, 0.15) + lognormal(1000.0, 1.6e-3, 0.15)   # 0,2 décade d'écart
    assert detect_peaks(TAU, close, PeakSettings(distance_dec=0.1)).size == 2
    assert detect_peaks(TAU, close, PeakSettings(distance_dec=0.25)).size == 1


def test_method_maxima_ignores_the_engine_curvature_candidates():
    g = lognormal(2000.0, 1e-3, 0.6) + lognormal(400.0, 5e-3, 0.5)
    t = analyze_peaks(TAU, g, peak_tau=[1e-3, 5e-3], settings=PeakSettings(method="maxima"))
    assert t.method == METHOD_MAXIMA and t.n_peaks == 1


def test_labels_are_assigned_by_tau_range_not_by_rank():
    g = lognormal(800.0, 1e-5) + lognormal(1500.0, 1e-2)
    st = PeakSettings(labels=((1e-3, 1.0, "Diffusion"),))
    t = analyze_peaks(TAU, g, settings=st)
    assert [r["Label"] for r in t.rows] == ["Pic 1", "Diffusion"]


def test_peak_table_is_independent_of_grid_order_and_reports_bounds_in_input_indices():
    g = lognormal(800.0, 1e-5) + lognormal(1500.0, 1e-2)
    perm = np.random.default_rng(0).permutation(TAU.size)
    a, b = analyze_peaks(TAU, g), analyze_peaks(TAU[perm], g[perm])
    assert [r["R_peak_Ohm"] for r in a.rows] == pytest.approx([r["R_peak_Ohm"] for r in b.rows])
    for (ip, il, ir), r in zip(b.bounds_idx, b.rows):
        assert TAU[perm][ip] == r["tau_peak_s"] and TAU[perm][il] == r["tau_left_bound_s"]
        assert TAU[perm][ir] == r["tau_right_bound_s"]


def test_measured_range_and_credible_band_columns():
    g = lognormal(800.0, 1e-5) + lognormal(1500.0, 1e-2)
    f = np.logspace(4, 0, 30)                  # fenêtre τ ≈ [1,6e-5 ; 0,16] s : le pic à 1e-5 est dehors
    t = analyze_peaks(TAU, g, freq=f, gamma_lo=0.9 * g, gamma_hi=1.1 * g)
    assert [r["inside_measured_range"] for r in t.rows] == [False, True]
    for r in t.rows:
        assert r["gamma_peak_lo95_Ohm"] == pytest.approx(0.9 * r["gamma_peak_Ohm"])
        assert r["gamma_peak_hi95_Ohm"] == pytest.approx(1.1 * r["gamma_peak_Ohm"])


def test_no_peak_and_invalid_drt_are_reported_not_raised():
    t = analyze_peaks(TAU, np.zeros_like(TAU))
    assert t.n_peaks == 0 and "Aucun pic" in t.message
    assert analyze_peaks([1.0], [1.0]).message.startswith("DRT absente")
    assert analyze_peaks(TAU, lognormal(1.0, 1e-3), peak_tau=[]).n_peaks == 0


def test_settings_validation():
    with pytest.raises(ValueError, match="method"):
        PeakSettings(method="courbure")
    with pytest.raises(ValueError, match="prominence"):
        PeakSettings(prominence=1.5)
    with pytest.raises(ValueError, match="labels"):
        PeakSettings(labels=((1.0, 0.1, "à l'envers"),))
    cfg = {"fit": {"drt": {"peaks": {"edge_frac": 0.05, "labels": [{"tau_min": 1e-3, "tau_max": 1.0, "name": "D"}]}}}}
    st = PeakSettings.from_config(cfg)
    assert st.edge_frac == 0.05 and st.labels == ((1e-3, 1.0, "D"),)
    assert PeakSettings.from_config(None) == PeakSettings()
    assert st.to_dict()["labels"] == [{"tau_min": 1e-3, "tau_max": 1.0, "name": "D"}]


def test_peak_table_json_round_trip_is_exact():
    g = lognormal(800.0, 1e-5) + lognormal(1500.0, 1e-2)
    f = np.logspace(5, -1, 40)
    w = 2 * np.pi * f
    Z = 10 + 800 / (1 + 1j * w * 1e-5) + 1500 / (1 + 1j * w * 1e-2)
    t = analyze_peaks(TAU, g, freq=f, Z=Z)
    d = json.loads(json.dumps(t.to_dict()))                 # NaN → null en JSON, aller-retour exact
    back = PeakTable.from_dict(d)
    assert back.rows == t.rows                              # aucune valeur NaN dans ce cas
    assert back.voigt == t.voigt and back.bounds_idx == t.bounds_idx and back.R_pol == t.R_pol
    assert PeakTable.from_dict(None) is None


# ─────────────────────────────────────────────────────────────────────────────
# Fit RC (Voigt) à τ fixés
# ─────────────────────────────────────────────────────────────────────────────

def test_voigt_recovers_exact_parameters_of_a_voigt_circuit():
    f = np.logspace(5, -1, 50)
    w = 2 * np.pi * f
    Z = 25.0 + 1j * w * 2e-6 + 800 / (1 + 1j * w * 1e-5) + 1500 / (1 + 1j * w * 1e-2)
    v = fit_voigt(f, Z, [1e-5, 1e-2])
    assert v.R_inf == pytest.approx(25.0, rel=1e-8) and v.L == pytest.approx(2e-6, rel=1e-6)
    np.testing.assert_allclose(v.R, [800.0, 1500.0], rtol=1e-8)
    np.testing.assert_allclose(v.C, [1e-5 / 800, 1e-2 / 1500], rtol=1e-8)
    assert v.rms_rel < 1e-10


def test_voigt_keeps_resistances_non_negative_and_validates_input():
    f = np.logspace(5, -1, 50)
    Z = 100 + 1000 / (1 + 1j * 2 * np.pi * f * 1e-3)
    v = fit_voigt(f, Z, [1e-3, 1e-6])                     # branche inutile : R = 0, C = NaN
    assert np.all(v.R >= 0) and v.R[1] == pytest.approx(0.0, abs=1e-6) and np.isnan(v.C[1])
    with pytest.raises(ValueError):
        fit_voigt(f, Z, [-1.0])
    with pytest.raises(ValueError):
        fit_voigt(f[:2], Z[:2], [1e-3])


def test_peak_table_adds_the_voigt_fit_per_peak():
    f = np.logspace(5, -1, 50)
    w = 2 * np.pi * f
    Z = 30 + 800 / (1 + 1j * w * 1e-5) + 1500 / (1 + 1j * w * 1e-2)
    t = analyze_peaks(TAU, lognormal(800.0, 1e-5, 0.3) + lognormal(1500.0, 1e-2, 0.3), freq=f, Z=Z)
    assert [r["R_fit_Ohm"] for r in t.rows] == pytest.approx([800.0, 1500.0], rel=0.02)
    assert t.voigt["R_inf_Ohm"] == pytest.approx(30.0, rel=0.05) and t.voigt["rms_rel"] < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# Reproductibilité entre réplicats
# ─────────────────────────────────────────────────────────────────────────────

def _table(*peaks):
    g = sum(lognormal(R, t0) for R, t0 in peaks)
    return analyze_peaks(TAU, g)


def test_reproducibility_matches_each_average_peak_in_the_replicates():
    avg = _table((800.0, 1e-5), (1500.0, 1e-2))
    reps = [_table((780.0, 1.1e-5), (1450.0, 1e-2)), _table((820.0, 0.9e-5), (1550.0, 1.2e-2)),
            _table((1500.0, 1e-2))]                       # le pic rapide manque dans le 3e réplicat
    rows = peak_reproducibility(avg, reps, match_tol_dec=0.30)
    assert all(tuple(r) == REPRODUCIBILITY_COLUMNS for r in rows)
    assert [r["found_in_files"] for r in rows] == ["2/3", "3/3"]
    Rs = np.array([reps[0].rows[0]["R_peak_Ohm"], reps[1].rows[0]["R_peak_Ohm"]])
    assert rows[0]["R_mean_files_Ohm"] == pytest.approx(Rs.mean())
    assert rows[0]["R_std_files_Ohm"] == pytest.approx(Rs.std(ddof=1))          # ddof = 1
    assert rows[0]["R_CV_files_pct"] == pytest.approx(100 * Rs.std(ddof=1) / Rs.mean())
    assert rows[0]["tau_mean_files_s"] == pytest.approx(1e-5 * math.sqrt(1.1 * 0.9), rel=0.03)


def test_reproducibility_with_a_single_replicate_has_no_spread():
    rows = peak_reproducibility(_table((800.0, 1e-5)), [_table((790.0, 1e-5))])
    assert rows[0]["found_in_files"] == "1/1"
    assert math.isnan(rows[0]["R_std_files_Ohm"]) and math.isnan(rows[0]["tau_std_files_dec"])
    assert math.isnan(rows[0]["R_CV_files_pct"]) and rows[0]["R_mean_files_Ohm"] > 0
    assert peak_reproducibility(_table((800.0, 1e-5)), []) == []
    assert peak_reproducibility(_table((800.0, 1e-5)), [None, _table((800.0, 1.0))])[0]["found_in_files"] == "0/1"


# ─────────────────────────────────────────────────────────────────────────────
# Moteur hybrid-drt réel
# ─────────────────────────────────────────────────────────────────────────────

def _hybdrt():
    import drt.engine as eng
    ok, why = eng.engine_available("hybdrt")
    if not ok:
        pytest.skip(f"hybrid-drt indisponible : {why}")
    return eng


def _spectrum(f, Z):
    from core.models import EISSpectrum
    return EISSpectrum(label="pics", f=f, Zre=Z.real, Zim=-Z.imag, concentration=0.0, step="probe",
                       n_points=len(f))


def test_real_hybdrt_rc_peak_resistance_within_five_percent():
    eng = _hybdrt()
    from core.analysis import peak_table_of
    f = np.logspace(5, -1, 61)
    Z = 100 + 1000 / (1 + 1j * 2 * np.pi * f * 1e-3)
    Z = Z * (1 + 0.002 * np.random.default_rng(0).normal(size=f.size))
    sp = _spectrum(f, Z)
    fr = eng.fit_drt(sp, engine="hybdrt")
    t = peak_table_of(fr, sp.f, sp.Zre, sp.Zim, PeakSettings())
    assert t.method == METHOD_CURVATURE and t.n_peaks == 1
    assert t.rows[0]["R_peak_Ohm"] == pytest.approx(1000.0, rel=0.05)
    assert t.rows[0]["R_fit_Ohm"] == pytest.approx(1000.0, rel=0.05)
    assert t.rows[0]["inside_measured_range"] is True and "gamma_peak_lo95_Ohm" in t.rows[0]


def test_real_hybdrt_randles_separates_charge_transfer_and_diffusion():
    eng = _hybdrt()
    from core.analysis import peak_table_of
    from tests.synthetic_data import noisy_arrays
    f, zre, zim = noisy_arrays(3000.0)                    # R_D = 0,3·Rct = 900 Ω, τ_d = 0,5 s
    sp = _spectrum(np.asarray(f), np.asarray(zre) - 1j * np.asarray(zim))
    fr = eng.fit_drt(sp, engine="hybdrt")
    t = peak_table_of(fr, sp.f, sp.Zre, sp.Zim, PeakSettings())
    assert t.n_peaks == 2
    assert t.rows[0]["R_peak_Ohm"] == pytest.approx(3000.0, rel=0.05)
    assert t.rows[1]["R_peak_Ohm"] == pytest.approx(900.0, rel=0.10)


def test_columns_are_the_documented_ones():
    t = analyze_peaks(TAU, lognormal(1000.0, 1e-3), freq=np.logspace(5, -1, 40),
                      Z=100 + 1000 / (1 + 1j * 2 * np.pi * np.logspace(5, -1, 40) * 1e-3),
                      gamma_lo=0.9 * lognormal(1000.0, 1e-3), gamma_hi=1.1 * lognormal(1000.0, 1e-3))
    assert set(t.rows[0]) == set(PEAK_COLUMNS)
