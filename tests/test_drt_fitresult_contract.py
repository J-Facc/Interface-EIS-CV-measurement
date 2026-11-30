"""Contrat DRT ↔ nouveau ``FitResult`` (étape 4), isolé du pipeline.

``FitResult`` n'a plus de champ ``Rct``/``Rct_std`` figé : la DRT doit produire
``target_param = "Rct"``, ``target_value``, ``target_std``, et ne plus produire les
champs retirés (``drt_S``, ``drt_lnGamma``, ``Rct_sigma``, ``chi2_is_valid_test``).

Deux niveaux :

  A. ``drt/engine.py`` avec un ``Inverter`` FACTICE dont γ(τ) est connu (deux pics
     log-normaux normalisés, donc Rct attendu exact) : vérifie ce que le moteur
     CONSOMME (spectrum en convention Zim = −Im(Z) > 0 → Z physique, HF → BF) et
     PRODUIT. Tourne partout, sans cvxopt ni CmdStan (job CI « validate »).
  B. Le moteur DRT RÉEL en mode MAP (``drt/engine_bayes.py``) : sauté sans
     CmdStan, exécuté par le job CI « drt ».
  C. Le MÊME contrat pour le moteur hybrid-drt (``drt/engine_hybdrt.py``) : avec un modèle
     ``hybdrt.models.DRT`` FACTICE (partout), puis réel (sauté sans l'extra DRT).
  D. La façade ``drt/engine.py`` : choix du moteur, réglages par moteur, refus explicites.
"""

from dataclasses import fields

import numpy as np
import pytest

from core.drt_peak import main_peak
from core.results import DRTRecord
from core.models import EISSpectrum, FitResult
from drt import engine as facade
from drt import engine_bayes as engine  # internes de bayes_drt2 (la façade drt.engine délègue)
from drt import engine_hybdrt as hyb
from tests.synthetic_data import N_POINTS_AUDIT, noisy_arrays

_REMOVED = ("Rct", "Rct_std", "Rct_sigma", "drt_S", "drt_lnGamma", "chi2_is_valid_test",
            "kk_passed", "kk_residuals")   # verdict KK porté par le GROUPE depuis l'étape 5

# γ(τ) factice : R1 à τ1 (transfert de charge), R2 à τ2 (diffusion), largeur s en ln τ.
_R0, _R1, _TAU1, _R2, _TAU2, _S = 150.0, 2500.0, 1e-3, 800.0, 1.0, 0.4
_TAU = np.geomspace(1e-7, 1e2, 120)


def _gamma(tau):
    """γ (Ω, par unité de ln τ) : ∫ γ dlnτ = R1 + R2."""
    ln = np.log(tau)
    peak = lambda r, t: r * np.exp(-0.5 * ((ln - np.log(t)) / _S) ** 2) / (_S * np.sqrt(2 * np.pi))
    return peak(_R1, _TAU1) + peak(_R2, _TAU2)


def _z_of(f):
    """Z(ω) = R0 + ∫ γ(τ)/(1 + jωτ) dlnτ — l'impédance EXACTE de cette DRT."""
    w = 2 * np.pi * np.asarray(f, dtype=float)
    g = _gamma(_TAU)
    return _R0 + np.trapezoid(g[None, :] / (1 + 1j * w[:, None] * _TAU[None, :]), np.log(_TAU), axis=1)


class _FakeMLE:
    converged = True


class _FakeInverter:
    """Sous-ensemble de ``bayes_drt2.Inverter`` utilisé par ``drt/engine.py`` (mode MAP)."""

    calls = []
    stan_model_name = "Series (factice)"

    def __init__(self, distributions):           # dict neuf exigé (engine._fresh_distributions)
        self.distributions = {engine.DIST_NAME: {"tau": _TAU}}
        self.stan_mle = _FakeMLE()

    def fit(self, f, Z, **kw):
        _FakeInverter.calls.append((np.array(f), np.array(Z), kw))

    def predict_distribution(self, name, tau, percentile=None):
        assert name == engine.DIST_NAME and percentile is None
        return _gamma(np.asarray(tau))

    def predict_Rp(self, percentile=None):
        return float(np.trapezoid(_gamma(_TAU), np.log(_TAU)))

    def predict_Z(self, f):
        return _z_of(f)


def _spectrum(f=None):
    f = np.logspace(5, -1, 40) if f is None else f            # HF → BF, comme le loader
    z = _z_of(f)
    return EISSpectrum(label="drt-contrat", f=f, Zre=z.real, Zim=-z.imag,
                       concentration=1e-9, step="hybridization", n_points=len(f))


@pytest.fixture
def fake_engine(monkeypatch):
    _FakeInverter.calls = []
    monkeypatch.setattr(engine, "engine_available", lambda: (True, None))
    monkeypatch.setattr(engine, "_import_inverter", lambda: _FakeInverter)
    return _FakeInverter


def _assert_new_fitresult_contract(fr):
    assert isinstance(fr, FitResult)
    names = {fl.name for fl in fields(FitResult)}
    assert {"target_param", "target_value", "target_std"} <= names
    for gone in _REMOVED:
        assert gone not in names, gone
        assert not hasattr(fr, gone), gone
    assert fr.target_param == "Rct"
    assert fr.target_value == fr.params["Rct"]
    assert fr.drt_tau is not None and fr.drt_tau.shape == fr.drt_gamma.shape
    assert fr.Zfit_re.shape == fr.Zfit_im.shape == fr.residuals_re.shape == fr.residuals_im.shape


# ═════════════════════════════════════════════════════════════════════════════
# A. drt/engine.py avec Inverter factice (toujours exécuté)
# ═════════════════════════════════════════════════════════════════════════════

def test_engine_consumes_the_app_convention_and_feeds_inverter_physical_z(fake_engine):
    sp = _spectrum(np.random.default_rng(0).permutation(np.logspace(5, -1, 40)))   # ordre quelconque
    engine.fit_drt(sp, mode="optimize")
    (f_in, Z_in, kw), = fake_engine.calls
    assert np.all(np.diff(f_in) < 0)                         # HF → BF
    assert np.all(Z_in.imag < 0)                             # Z physique = Zre − j·Zim
    np.testing.assert_allclose(Z_in, _z_of(f_in), rtol=1e-12)
    assert kw["mode"] == "optimize" and kw["random_seed"] == engine.DEFAULT_RANDOM_SEED


def test_engine_produces_the_new_fitresult_fields(fake_engine):
    sp = _spectrum()
    fr = engine.fit_drt(sp, mode="optimize")
    _assert_new_fitresult_contract(fr)
    # Rct = aire du pic PÉNULTIÈME (τ1), dans la fenêtre de τ mesurée.
    assert fr.target_value == pytest.approx(_R1, rel=1e-3)
    assert fr.params["tau_Rct"] == pytest.approx(_TAU1, rel=0.1)         # secondes (DRT-4)
    assert fr.params["Rp"] == pytest.approx(_R1 + _R2, rel=1e-6)
    assert fr.drt_diagnostics["rct_source"] == "peak_penultimate"
    # MAP : pas d'incertitude a posteriori — NaN explicite, jamais un 0 inventé.
    assert np.isnan(fr.target_std) and np.isnan(fr.params_std["Rct"])
    assert np.isnan(fr.chi2_reduced)                                      # DRT-5
    assert fr.drt_mode == "optimize" and fr.converged is True
    assert fr.drt_gamma_lo is None and fr.drt_gamma_hi is None
    # Retour dans la convention de l'app et dans l'ordre du spectre.
    np.testing.assert_allclose(fr.Zfit_im, sp.Zim, rtol=1e-9)
    np.testing.assert_allclose(fr.residuals_im, sp.Zim - fr.Zfit_im, atol=1e-9)
    assert fr.reconstruction_error_relative < 1e-9                       # max |Ẑ − Z|/|Z|
    assert fr.fit_diagnostics is None and fr.chi2_reduced_ci is None     # champs propres au fit Orazem


def test_the_v3_record_reads_the_drt_fields(fake_engine):
    """Consommateur principal (v3) : ``core.results.DRTRecord`` lit target_value (Rct du moteur,
    colonne de contrôle), γ(τ) et ses bornes ; le pic principal est calculé sur ce γ(τ)."""
    fr = engine.fit_drt(_spectrum(), mode="optimize")
    rec = DRTRecord.from_fit_result(fr, main_peak(fr.drt_tau, fr.drt_gamma, [1e-5, 1e-1]))
    assert rec.rct_engine == fr.target_value and rec.mode == fr.drt_mode
    np.testing.assert_array_equal(rec.tau, fr.drt_tau)
    np.testing.assert_array_equal(rec.gamma, fr.drt_gamma)
    assert rec.converged == fr.converged and rec.rp == fr.params["Rp"]


# ═════════════════════════════════════════════════════════════════════════════
# B. Moteurs DRT réels, mode MAP (job CI « drt »)
# ═════════════════════════════════════════════════════════════════════════════

_HAVE_ENGINE, _WHY = engine.engine_available()
_NEEDS_ENGINE = pytest.mark.skipif(not _HAVE_ENGINE, reason=f"DRT réelle : {_WHY} (job CI « drt »)")


def _randles_spectrum(rct=3000.0):
    f, zre, zim = noisy_arrays(rct, 0.005, seed=3, n_points=N_POINTS_AUDIT)
    return EISSpectrum(label="randles", f=f, Zre=zre, Zim=zim, concentration=0.0,
                       step="probe", n_points=len(f))


@_NEEDS_ENGINE
def test_real_engine_map_produces_the_new_fitresult_contract():
    fr = engine.fit_drt(_randles_spectrum(), mode="optimize")
    _assert_new_fitresult_contract(fr)
    assert fr.target_value == pytest.approx(3000.0, rel=0.05)    # RCT_REL_TOL de test_drt_engine (mesuré : +2,2 %)
    assert np.isnan(fr.target_std)                               # MAP : non calculée
    assert fr.converged is True and fr.drt_mode == "optimize"
    assert fr.drt_diagnostics["settings"]["mode"] == "optimize"


# ═════════════════════════════════════════════════════════════════════════════
# C. Moteur hybrid-drt : même contrat (modèle factice partout, réel si disponible)
# ═════════════════════════════════════════════════════════════════════════════

class _FakeHybDRT:
    """Sous-ensemble de ``hybdrt.models.DRT`` utilisé par ``drt/engine_hybdrt.py``."""

    calls = []
    converge = True

    def __init__(self):
        self.fit_parameters = {}

    def fit_eis(self, f, Z, nonneg=True, max_iter=50):
        _FakeHybDRT.calls.append((np.array(f), np.array(Z), dict(nonneg=nonneg, max_iter=max_iter)))
        print("Generating impedance integral lookups...")     # sortie standard amont : capturée
        if not _FakeHybDRT.converge:
            import warnings
            warnings.warn(f"Solution did not converge within {max_iter} iterations")
        self.fit_parameters = {"R_inf": _R0, "inductance": 1e-7}

    def predict_drt(self, tau):
        return _gamma(np.asarray(tau))

    def predict_drt_ci(self, tau, quantiles=(0.025, 0.975)):
        g = _gamma(np.asarray(tau))
        return g - 0.05 * g.max(), g + 0.05 * g.max()          # borne basse < 0 loin des pics

    def predict_r_p(self):
        return float(np.trapezoid(_gamma(_TAU), np.log(_TAU)))

    def predict_r_inf(self):
        return _R0

    def predict_z(self, f):
        return _z_of(f)


@pytest.fixture
def fake_hybdrt(monkeypatch):
    _FakeHybDRT.calls, _FakeHybDRT.converge = [], True
    monkeypatch.setattr(hyb, "_import_drt_class", lambda: _FakeHybDRT)
    return _FakeHybDRT


def test_hybdrt_consumes_the_app_convention_and_feeds_physical_z(fake_hybdrt, capsys):
    sp = _spectrum(np.random.default_rng(1).permutation(np.logspace(5, -1, 40)))
    fr = facade.fit_drt(sp, engine="hybdrt")
    (f_in, Z_in, kw), = fake_hybdrt.calls
    assert np.all(np.diff(f_in) < 0) and np.all(Z_in.imag < 0)          # HF → BF, Z physique
    np.testing.assert_allclose(Z_in, _z_of(f_in), rtol=1e-12)
    assert kw == {"nonneg": True, "max_iter": hyb.DEFAULT_MAX_ITER}       # max_iter EXPLICITE (amont : 50)
    assert capsys.readouterr().out == ""                                 # impressions amont capturées
    assert fr.drt_diagnostics["library_output"] == ["Generating impedance integral lookups..."]
    np.testing.assert_allclose(fr.Zfit_im, sp.Zim, rtol=1e-9)           # ordre du spectre rétabli


def test_hybdrt_produces_the_same_fitresult_contract(fake_hybdrt):
    sp = _spectrum()
    fr = facade.fit_drt(sp, engine="hybdrt")
    _assert_new_fitresult_contract(fr)
    assert fr.model_name == facade.MODEL_NAME == engine.MODEL_NAME          # même clé de fit_results
    assert fr.drt_mode == "qphb" and fr.params["drt_mode"] == "qphb"
    assert fr.converged is True and fr.drt_diagnostics["qphb_converged"] is True
    # Même règle de Rct « moteur » que bayes_drt2 (drt.common.rct_window).
    assert fr.target_value == pytest.approx(_R1, rel=1e-3)
    assert fr.params["Rp"] == pytest.approx(_R1 + _R2, rel=1e-6)
    assert fr.drt_diagnostics["rct_source"] == "peak_penultimate"
    # Aucun tirage a posteriori : incertitude NaN, jamais inventée ; pas de diagnostic HMC.
    assert np.isnan(fr.target_std) and np.isnan(fr.params_std["Rct"]) and np.isnan(fr.chi2_reduced)
    assert fr.drt_diagnostics["sampler"] == {}
    # Grille τ dense : fenêtre mesurée ± 1 décade, n_tau points.
    lo, hi = facade.measured_tau_window(sp.f)
    assert fr.drt_tau.size == hyb.DEFAULT_N_TAU
    assert fr.drt_tau[0] == pytest.approx(lo / 10) and fr.drt_tau[-1] == pytest.approx(hi * 10)
    # Bande 95 % : borne basse ramenée à 0 sous nonneg (signalé), γ dans la bande.
    assert fr.drt_diagnostics["ci_lower_clipped"] is True and np.all(fr.drt_gamma_lo >= 0)
    assert np.all(fr.drt_gamma_lo <= fr.drt_gamma) and np.all(fr.drt_gamma <= fr.drt_gamma_hi)
    assert fr.params["R_inf"] == _R0 and fr.params["L"] == pytest.approx(1e-7)
    assert fr.drt_extras["engine"] == "hybdrt" and fr.drt_extras["hybdrt_commit"] == hyb.HYBDRT_COMMIT
    assert fr.drt_diagnostics["engine_name"] == "hybdrt"
    assert fr.drt_diagnostics["rp_vs_data_span"] == pytest.approx(
        fr.params["Rp"] / (sp.Zre[np.argmin(sp.f)] - sp.Zre[np.argmax(sp.f)]))
    rec = DRTRecord.from_fit_result(fr, main_peak(fr.drt_tau, fr.drt_gamma, [1e-5, 1e-1]))
    assert rec.mode == "qphb" and rec.gamma_lo is not None and rec.rct_main == pytest.approx(_R1, rel=0.02)


def test_hybdrt_converged_is_computed_from_the_qphb_iteration(fake_hybdrt):
    _FakeHybDRT.converge = False
    fr = facade.fit_drt(_spectrum(), engine="hybdrt", max_iter=7)
    assert fr.converged is False and fr.drt_diagnostics["qphb_converged"] is False
    assert any("7 itérations" in w for w in fr.warnings)
    assert [a["code"] for a in fr.drt_diagnostics["alerts"]] == ["qphb_not_converged"]


def test_hybdrt_failure_is_a_diagnosable_drt_computation_error(monkeypatch):
    class Boom(_FakeHybDRT):
        def fit_eis(self, f, Z, **kw):
            raise FloatingPointError("domain error")

    monkeypatch.setattr(hyb, "_import_drt_class", lambda: Boom)
    with pytest.raises(facade.DRTComputationError) as ei:
        facade.fit_drt(_spectrum(), engine="hybdrt")
    assert isinstance(ei.value, RuntimeError)
    assert "ajustement hybrid-drt (QPHB)" in str(ei.value) and "FloatingPointError: domain error" in str(ei.value)
    assert "Traceback complet de la cause" in ei.value.detail and "max_iter" in ei.value.detail


def test_hybdrt_rejects_an_invalid_spectrum_before_any_computation(fake_hybdrt):
    sp = _spectrum(np.logspace(5, -1, 5))                       # < MIN_POINTS
    with pytest.raises(ValueError, match="trop court"):
        facade.fit_drt(sp, engine="hybdrt")
    assert fake_hybdrt.calls == []


_HAVE_HYBDRT, _WHY_HYB = hyb.engine_available()


@pytest.mark.skipif(not _HAVE_HYBDRT, reason=f"hybrid-drt réel : {_WHY_HYB} (extra requirements-drt.txt)")
def test_real_hybdrt_produces_the_fitresult_contract_on_a_randles_spectrum():
    sp = _randles_spectrum()
    fr = facade.fit_drt(sp, engine="hybdrt")
    _assert_new_fitresult_contract(fr)
    assert fr.converged is True and fr.drt_mode == "qphb"
    # R_pol de la DRT vs Rct + R_D + R'e du spectre synthétique (noisy_arrays : R_D = 0,3·Rct).
    assert fr.params["Rp"] == pytest.approx(1.3 * 3000.0 + 20.0, rel=0.03)
    assert fr.reconstruction_error < 0.02 and not fr.warnings
    assert fr.drt_gamma_lo is not None and np.all(fr.drt_gamma_lo <= fr.drt_gamma + 1e-9)
    peak = main_peak(fr.drt_tau, fr.drt_gamma, [1e-5, 1e-1])
    assert peak.ok and peak.rct == pytest.approx(3000.0, rel=0.10)


# ═════════════════════════════════════════════════════════════════════════════
# D. Façade drt/engine.py
# ═════════════════════════════════════════════════════════════════════════════

def test_facade_defaults_to_bayes_drt2_and_dispatches_by_engine(fake_engine, fake_hybdrt):
    assert facade.DEFAULT_ENGINE == "bayes_drt2" and facade.ENGINES == ("bayes_drt2", "hybdrt")
    assert facade.fit_drt(_spectrum(), mode="optimize").drt_mode == "optimize"      # sans engine
    assert len(fake_engine.calls) == 1 and fake_hybdrt.calls == []
    assert facade.fit_drt(_spectrum(), engine="hybdrt").drt_mode == "qphb"
    assert len(fake_hybdrt.calls) == 1 and len(fake_engine.calls) == 1


def test_facade_rejects_unknown_engines_and_foreign_settings():
    with pytest.raises(ValueError, match="Moteur DRT inconnu"):
        facade.fit_drt(_spectrum(), engine="pyDRTtools")
    with pytest.raises(ValueError, match="inconnu.*hybdrt.*chains"):
        facade.settings_for("hybdrt", chains=4)
    with pytest.raises(ValueError, match="inconnu.*bayes_drt2.*n_tau"):
        facade.settings_for("bayes_drt2", n_tau=100)
    with pytest.raises(ValueError, match="max_iter"):
        facade.settings_for("hybdrt", max_iter=0)
    assert facade.drt_mode_of("hybdrt", "sample") == "qphb" and facade.drt_mode_of(None, "sample") == "sample"

