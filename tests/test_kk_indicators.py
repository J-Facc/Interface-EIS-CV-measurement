"""Indicateurs Kramers-Kronig au format du script de référence (phase 3) — UN SEUL verdict.

* ``fits.kk_validation.kk_indicators`` : M, µ, RMS %, max %, résidus en % de |Z| ; aucun verdict.
* Équivalence avec le ``lin_kk`` du script « NEW_Spyder_Bayesian_TRULY_COMPLETE_DRT_PFRT » (recopié
  ci-dessous comme ORACLE) à M égal : même circuit R0 + L + Voigt, mêmes résidus.
* Le verdict reste ``kk_verdict`` : spectre valide → conforme ; saut de 2 % → non conforme, alors
  que la RMS reste sous le seuil de 1 % du script (raison pour laquelle ce seuil n'est pas repris).
"""

import json

import numpy as np
import pytest

from core.report_tables import kk_rows
from core.results import kk_details_of
from fits.kk_validation import kk_indicators, kk_verdict, kramers_kronig_check, lin_kk
from plotting.eis_plots import kk_residuals_figure
from tests.synthetic_data import make_spectrum, noisy_arrays


def script_lin_kk(freq, Z, mu_crit=0.85):
    """ORACLE : ``lin_kk`` du script de référence, recopié à l'identique (sauf le verdict)."""
    w = 2 * np.pi * freq
    weight = 1.0 / np.abs(Z)
    b = np.concatenate([Z.real * weight, Z.imag * weight])
    M_max = max(3, min(len(freq) - 2, 100))
    for M in range(3, M_max + 1):
        tau = np.logspace(np.log10(1 / w.max()), np.log10(1 / w.min()), M)
        A = np.column_stack([np.ones_like(w, dtype=complex), 1j * w, 1.0 / (1.0 + 1j * np.outer(w, tau))])
        Aw = np.vstack([A.real * weight[:, None], A.imag * weight[:, None]])
        p, *_ = np.linalg.lstsq(Aw, b, rcond=None)
        Rk = p[2:]
        pos = np.sum(np.abs(Rk[Rk >= 0]))
        mu = 1.0 - np.sum(np.abs(Rk[Rk < 0])) / pos if pos > 0 else 0.0
        if mu <= mu_crit:
            break
    Z_kk = A @ p
    res_re = (Z.real - Z_kk.real) / np.abs(Z) * 100
    res_im = (Z.imag - Z_kk.imag) / np.abs(Z) * 100
    rms = float(np.sqrt(np.mean(res_re ** 2 + res_im ** 2) / 2))
    return dict(M=M, mu=float(mu), res_re_pct=res_re, res_im_pct=res_im, rms_pct=rms,
                max_pct=float(np.max(np.abs(np.concatenate([res_re, res_im])))))


def _randles(rct=3000.0, noise=0.005, seed=0):
    f, zre, zim = noisy_arrays(rct, noise=noise, seed=seed)
    return np.asarray(f, float), np.asarray(zre, float) - 1j * np.asarray(zim, float)


def test_indicators_equal_the_reference_script_at_the_same_m():
    f, Z = _randles()
    ref = script_lin_kk(f, Z)
    ind = kk_indicators(f, Z, add_cap=False, add_inductance=True, M=ref["M"])
    assert ind.M == ref["M"] and ind.mu == pytest.approx(ref["mu"], abs=1e-9)
    np.testing.assert_allclose(ind.res_re_pct, ref["res_re_pct"], atol=1e-8)
    np.testing.assert_allclose(ind.res_im_pct, ref["res_im_pct"], atol=1e-8)
    assert ind.rms_pct == pytest.approx(ref["rms_pct"], rel=1e-9)
    assert ind.max_pct == pytest.approx(ref["max_pct"], rel=1e-9)


def test_the_repository_m_rule_differs_only_slightly_from_the_script():
    """Dernier franchissement (dépôt) vs premier (script) : M plus grand, RMS quasi identique."""
    for rct in (1500.0, 3000.0, 5200.0):
        f, Z = _randles(rct)
        ref, ind = script_lin_kk(f, Z), kk_indicators(f, Z, add_cap=False, add_inductance=True)
        assert ind.M >= ref["M"]
        assert ind.rms_pct == pytest.approx(ref["rms_pct"], abs=0.05)


def test_a_valid_spectrum_is_conform_and_a_2_percent_step_is_not():
    """§8 « KK ». Bruit 0,2 % connu (σ) ; même spectre avec un saut de 2 % sous 10 Hz."""
    for seed in range(3):
        f, Z = _randles(noise=0.002, seed=seed)
        sd = 0.002 * np.abs(Z)
        for jump, expected in ((0.0, True), (0.02, False)):
            Zj = np.where(f < 10, Z * (1 + jump), Z)
            ind = kk_indicators(f, Zj)
            res_re, res_im = ind.res_re_pct * np.abs(Zj) / 100, ind.res_im_pct * np.abs(Zj) / 100
            v = kk_verdict(res_re, res_im, sd, sd)
            assert v.conform is expected, (seed, jump, v.message)
            assert ind.rms_pct < 1.0          # le critère « RMS < 1 % » du script ne voit PAS le saut


def test_default_lin_kk_and_the_repository_verdict_are_unchanged():
    f, Z = _randles()
    o = np.argsort(f)
    a, b = lin_kk(f[o], Z[o]), lin_kk(f[o], Z[o], add_cap=True, add_inductance=False)
    assert a.M == b.M and np.array_equal(a.Z_fit, b.Z_fit)
    sp = make_spectrum()
    sp.f, sp.Zre, sp.Zim = f, Z.real, -Z.imag
    assert kramers_kronig_check(sp)["M"] == a.M


def test_inductance_term_absorbs_a_series_inductance():
    f, Z = _randles(noise=0.0)
    ZL = Z + 1j * 2 * np.pi * f * 5e-5                 # câblage : L = 50 µH (ωL ≈ 31 Ω à 100 kHz)
    without = kk_indicators(f, ZL, add_inductance=False)
    with_l = kk_indicators(f, ZL, add_inductance=True)
    assert without.max_pct > 1.0 and with_l.max_pct < 0.01        # mesuré : 2,9 % → < 0,001 %


def test_indicators_keep_the_input_order_and_validate_input():
    f, Z = _randles()
    perm = np.random.default_rng(1).permutation(f.size)
    a, b = kk_indicators(f, Z), kk_indicators(f[perm], Z[perm])
    np.testing.assert_allclose(b.res_re_pct, a.res_re_pct[perm], atol=1e-10)
    np.testing.assert_allclose(b.res_im_pct, a.res_im_pct[perm], atol=1e-10)
    with pytest.raises(ValueError):
        kk_indicators(f, Z, M=0)
    with pytest.raises(ValueError):
        kk_indicators(f[:2], Z[:2])


def test_kk_details_of_is_json_ready_in_the_app_convention():
    f, Z = _randles()
    d = kk_details_of(f, Z.real, -Z.imag)
    assert json.loads(json.dumps(d)) == d
    assert set(d) >= {"M", "mu", "rms_pct", "max_pct", "res_re_pct", "res_im_pct", "m_rule"}
    assert len(d["res_re_pct"]) == f.size and d["add_inductance"] is True and d["add_capacitance"] is True
    ind = kk_indicators(f, Z)
    assert d["rms_pct"] == ind.rms_pct and d["M"] == ind.M
    bad = kk_details_of(f[:2], Z.real[:2], -Z.imag[:2])
    assert set(bad) == {"error"} and "Lin-KK impossible" in bad["error"]


def test_every_analysed_spectrum_carries_its_indicators_and_they_survive_the_archive():
    from exports.archive import read_archive, write_archive
    from tests.synthetic_data import make_config
    from tests.v3_data import build_session

    exp, ms, res = build_session()
    for rec in res.eis.spectra.values():
        assert rec.kk_details.get("M", 0) >= 1, rec.key
    rows = kk_rows(res)
    assert len(rows) == len(res.eis.spectra) and all(r["RMS (%)"] is not None for r in rows)
    _e, _m, back = read_archive(write_archive(exp, ms, res, make_config()))
    for k, rec in res.eis.spectra.items():
        assert back.eis.spectra[k].kk_details == rec.kk_details


def test_residual_figure_shows_both_components_and_the_indicators():
    f, Z = _randles()
    ind = kk_indicators(f, Z)
    fig = kk_residuals_figure(f, ind.res_re_pct, ind.res_im_pct, M=ind.M, mu=ind.mu, rms_pct=ind.rms_pct,
                              max_pct=ind.max_pct, verdict="verdict : conforme")
    assert [t.name for t in fig.data] == ["Résidu Re", "Résidu Im"]
    assert np.all(np.diff(np.asarray(fig.data[0].x)) > 0)                 # fréquences croissantes
    assert f"M = {ind.M}" in fig.layout.title.text and "verdict : conforme" in fig.layout.title.text
    assert fig.layout.xaxis.type == "log"
