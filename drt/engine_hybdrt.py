# -*- coding: utf-8 -*-
"""drt/engine_hybdrt.py — moteur DRT « hybdrt », autour de ``hybdrt.models.DRT`` (hybrid-drt).

Un des deux moteurs derrière la façade ``drt/engine.py`` (l'autre : ``drt/engine_bayes.py``),
choisi par ``fit.drt.engine``. hybrid-drt (J. Huang, Colorado School of Mines) est copié tel
quel dans ``drt/third_party/hybdrt`` (commit figé, patchs : ``drt/PROVENANCE.md``) ; il ajuste
la DRT par un modèle bayésien hiérarchique résolu par programmation quadratique itérée
(« QPHB ») : pas de CmdStan, pas d'échantillonnage MCMC, ~0,3 s par spectre.

Aucun import Streamlit ; aucun import de ``core`` (sens de dépendance ``core`` → ``drt`` →
``fits.result``) : le spectre est lu par ses seuls attributs ``f``, ``Zre``, ``Zim``.

Contrat — le MÊME ``FitResult`` que ``drt/engine_bayes.py``
-----------------------------------------------------------
* Conventions : le loader stocke ``Zim = −Im(Z) > 0`` ; hybrid-drt attend ``Z = Zre − j·Zim``.
  Fréquences triées HF→BF avant l'ajustement, tout est remis dans l'ordre d'origine en sortie.
* Grille τ DENSE (``n_tau`` points, défaut 2000) s'étendant ``extend_decades`` (défaut 1) au-delà
  de la fenêtre mesurée [1/(2π f_max), 1/(2π f_min)] de chaque côté — la ``tau_grid`` des
  scripts de référence.
* ``drt_gamma_lo/hi`` : quantiles 2,5 / 97,5 % de ``predict_drt_ci`` (approximation gaussienne
  de la loi a posteriori de γ autour du maximum). Sous ``nonneg`` la borne basse est ramenée
  à 0 (γ ≥ 0 par construction ; la gaussienne seule peut descendre sous 0) — signalé dans
  ``drt_diagnostics['ci_lower_clipped']``.
* ``drt_mode = 'qphb'`` : mode RÉELLEMENT exécuté, distinct de 'optimize'/'sample' (bayes_drt2),
  pour que l'interface ne compare jamais sans le savoir des DRT de moteurs différents.
* Rct « moteur » : MÊME règle que bayes_drt2 (``drt.common.rct_window`` — pic pénultième ±3 en
  ln τ, colonne de contrôle). Son incertitude ``target_std`` est NaN : hybrid-drt ne fournit
  pas de tirages a posteriori, et aucune incertitude n'est inventée.

Diagnostics : pas de R-hat, d'ESS ni de divergences (aucun MCMC) — rien n'est inventé à leur
place. Les gardes sont :

* **convergence** (seule catégorie qui rend ``converged = False``) : l'itération QPHB doit
  converger en ``max_iter`` itérations. hybrid-drt ne l'expose que par un avertissement
  (« Solution did not converge within … iterations »), relu ici. Défaut amont : 50 itérations,
  insuffisant sur 6 spectres de Randles sur 6 (bruit 0,5 %) ; 200 les fait tous converger pour
  un coût identique (~0,3 s) — d'où :data:`DEFAULT_MAX_ITER` (mesure : ``drt/PROVENANCE.md`` §6) ;
* **qualité** (``drt.diagnostics.check_quality``, indépendantes de l'algorithme, les mêmes que
  pour bayes_drt2) : Rp ≤ 0, erreur de reconstruction max > 10 %, aire négative de γ ;
* **information** : ``drt_diagnostics['rp_vs_data_span']`` = Rp / (Re(Z_BF) − Re(Z_HF)) ; pas
  d'alerte (aucun seuil sourcé : une diffusion non refermée à f_min l'écarte légitimement de 1).

Échec de calcul → :class:`drt.common.DRTComputationError` (étape, cause, ligne d'origine ;
traceback complet dans ``.detail``), comme pour bayes_drt2.
"""

from __future__ import annotations

import contextlib
import io
import logging
import sys
import time
import traceback
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

from drt import diagnostics as dg
from drt.common import (RCT_PEAKS_IN_MEASURED_WINDOW, DRTComputationError, _integrate, _short_path,
                        _validate_spectrum, measured_tau_window, rct_window)
from fits.result import FitResult

ENGINE_NAME = "hybdrt"
MODEL_NAME = "drt_bayes"       # clé de ``fit_results`` : la même pour les deux moteurs (archives)
DRT_MODE = "qphb"

#: Commit amont de la copie ``drt/third_party/hybdrt`` (drt/PROVENANCE.md).
HYBDRT_COMMIT = "e01dba1bf5f02fa6b63c82169c0652a5a695344d"

_LOG = logging.getLogger("drt.engine_hybdrt")

# ─────────────────────────────────────────────────────────────────────────────
# Réglages par défaut — chaque valeur est justifiée ici ou dans drt/PROVENANCE.md §6
# ─────────────────────────────────────────────────────────────────────────────
#: DRT contrainte ≥ 0 — défaut amont de ``DRT.fit_eis`` et choix des scripts de référence.
DEFAULT_NONNEG: bool = True
#: Itérations QPHB max. Amont : 50 (non convergé sur 6/6 Randles synthétiques) ; 200 : 6/6
#: convergés, même durée (drt/PROVENANCE.md §6).
DEFAULT_MAX_ITER: int = 200
#: Points de la grille τ d'évaluation (``N_DENSE`` des scripts de référence).
DEFAULT_N_TAU: int = 2000
#: Extension de la grille τ au-delà de la fenêtre mesurée, en décades, de chaque côté.
DEFAULT_EXTEND_DECADES: float = 1.0
#: Quantiles de la bande de crédibilité (95 %).
CI_QUANTILES: Tuple[float, float] = (0.025, 0.975)

_NOT_CONVERGED = "did not converge"


@dataclass(frozen=True)
class HybDRTSettings:
    """Réglages d'un ajustement hybrid-drt — enregistrés tels quels dans ``drt_diagnostics``."""

    nonneg: bool = DEFAULT_NONNEG
    max_iter: int = DEFAULT_MAX_ITER
    n_tau: int = DEFAULT_N_TAU
    extend_decades: float = DEFAULT_EXTEND_DECADES

    def __post_init__(self):
        if not isinstance(self.nonneg, (bool, np.bool_)):
            raise ValueError(f"nonneg doit être un booléen (reçu {self.nonneg!r}).")
        for name, lo in (("max_iter", 1), ("n_tau", 50)):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < lo:
                raise ValueError(f"{name} doit être un entier ≥ {lo} (reçu {v!r}).")
        e = self.extend_decades
        if isinstance(e, bool) or not isinstance(e, (int, float, np.floating)) or not (0.0 <= float(e) <= 3.0):
            raise ValueError(f"extend_decades doit être dans [0, 3] (reçu {e!r}).")


# ─────────────────────────────────────────────────────────────────────────────
# Disponibilité
# ─────────────────────────────────────────────────────────────────────────────
def _import_drt_class():
    """Importe ``hybdrt.models.DRT`` à la demande (cvxopt, scikit-learn, scikit-image requis).

    ``drt/__init__.py`` a placé ``drt/third_party`` dans ``sys.path`` : ``hybdrt`` et ``mitlef``
    sont donc ceux du dépôt. L'import (~5 s la première fois) n'importe PAS cmdstanpy.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        from hybdrt.models import DRT  # noqa: WPS433 — import différé voulu
    return DRT


def library_available() -> Tuple[bool, Optional[str]]:
    """(True, None) si hybrid-drt et ses dépendances sont importables, sinon (False, raison)."""
    try:
        _import_drt_class()
    except Exception as exc:  # noqa: BLE001 — toute cause d'import rend le moteur indisponible
        return False, f"hybrid-drt non importable : {type(exc).__name__}: {exc}"
    return True, None


def engine_available() -> Tuple[bool, Optional[str]]:
    """Identique à :func:`library_available` : hybrid-drt n'a besoin d'aucune toolchain externe."""
    return library_available()


# ─────────────────────────────────────────────────────────────────────────────
# Grille τ et ajustement de base (réutilisés par les calculs optionnels)
# ─────────────────────────────────────────────────────────────────────────────
def tau_grid(freq: np.ndarray, n_tau: int = DEFAULT_N_TAU,
             extend_decades: float = DEFAULT_EXTEND_DECADES) -> np.ndarray:
    """Grille τ croissante : fenêtre mesurée prolongée de ``extend_decades`` de chaque côté."""
    lo, hi = measured_tau_window(freq)
    return np.logspace(np.log10(lo) - extend_decades, np.log10(hi) + extend_decades, int(n_tau))


@contextlib.contextmanager
def _captured():
    """Capture la sortie standard (hybrid-drt imprime sa progression) et les avertissements."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield out, caught


def _warning_texts(caught) -> list:
    return sorted({f"{w.category.__name__}: {w.message}" for w in caught
                   if not issubclass(w.category, (SyntaxWarning, DeprecationWarning))})


def fit_base(freq: np.ndarray, Z: np.ndarray, settings: HybDRTSettings):
    """Ajustement QPHB de base. Retourne ``(modèle, qphb_converged, avertissements, sortie)``.

    ``freq`` et ``Z`` (convention physique, Im(Z) < 0) dans l'ordre voulu par l'appelant.
    """
    DRT = _import_drt_class()
    with _captured() as (out, caught):
        model = DRT()
        model.fit_eis(freq, Z, nonneg=bool(settings.nonneg), max_iter=int(settings.max_iter))
    converged = not any(_NOT_CONVERGED in str(w.message) for w in caught)
    lines = [ln for ln in out.getvalue().splitlines() if ln.strip()]
    return model, converged, _warning_texts(caught), lines


def find_peak_candidates(model) -> Tuple[Optional[list], Optional[str]]:
    """Positions τ (s, croissantes) des pics trouvés par hybrid-drt dans la COURBURE de γ.

    ``DRT.find_peaks`` sur la grille ``get_tau_eval(10)`` (10 points par décade, défaut amont) :
    un épaulement sans maximum propre y est un pic distinct, contrairement à une recherche de
    maxima. Échec → ``(None, note)`` : la détection par maxima (``core/drt_peaks.py``) prend
    le relais, le calcul de la DRT n'échoue pas pour autant.
    """
    try:
        with _captured():
            pk = model.find_peaks(tau=model.get_tau_eval(10))
        return sorted(float(t) for t in np.atleast_1d(np.asarray(pk, dtype=float)) if np.isfinite(t) and t > 0), None
    except Exception as exc:  # noqa: BLE001 — post-traitement facultatif
        return None, f"find_peaks (hybrid-drt) en échec : {type(exc).__name__}: {exc}"


# ─────────────────────────────────────────────────────────────────────────────
# Échec de calcul
# ─────────────────────────────────────────────────────────────────────────────
class _Progress:
    def __init__(self) -> None:
        self.stage: str = "validation"
        self.library_warnings: list = []


def _computation_error(exc: BaseException, progress: _Progress, freq: np.ndarray,
                       Z: np.ndarray, settings: HybDRTSettings) -> DRTComputationError:
    """Construit l'erreur détaillée d'un échec de calcul. Ne lève jamais."""
    what = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    frames = traceback.extract_tb(exc.__traceback__)
    origin = frames[-1] if frames else None
    where = f"{_short_path(origin.filename)}:{origin.lineno} dans {origin.name}()" if origin else "origine inconnue"
    abs_z = np.abs(Z)
    f_min, f_max = float(np.min(freq)), float(np.max(freq))
    message = (f"échec à l'étape « {progress.stage} » ({what}), levé dans {where} ; "
               f"{freq.size} points de {f_min:.3g} à {f_max:.3g} Hz. "
               f"Traceback complet dans logs/eis_analyzer.log.")
    lines = [
        f"Échec du calcul DRT (hybrid-drt) à l'étape « {progress.stage} » : {what}",
        f"  levé dans : {where}",
        f"  spectre : {freq.size} points, f ∈ [{f_min:.6g} ; {f_max:.6g}] Hz, "
        f"|Z| ∈ [{float(np.min(abs_z)):.6g} ; {float(np.max(abs_z)):.6g}] Ω, "
        f"{int(np.sum(abs_z == 0))} point(s) à Z = 0",
        f"  réglages : {asdict(settings)}",
        f"  hybrid-drt : {HYBDRT_COMMIT[:7]} (drt/third_party) ; python {sys.version.split()[0]}",
    ]
    if progress.library_warnings:
        lines.append("  avertissements émis avant l'échec :")
        lines += [f"    - {w}" for w in progress.library_warnings]
    lines.append("Traceback complet de la cause :")
    lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    return DRTComputationError(message, "\n".join(lines))


# ─────────────────────────────────────────────────────────────────────────────
# Inversion
# ─────────────────────────────────────────────────────────────────────────────
def fit_drt(spectrum, *, nonneg: bool = DEFAULT_NONNEG, max_iter: int = DEFAULT_MAX_ITER,
            n_tau: int = DEFAULT_N_TAU, extend_decades: float = DEFAULT_EXTEND_DECADES,
            model_name: str = MODEL_NAME) -> FitResult:
    """DRT d'un spectre par hybrid-drt + gardes qualité → ``FitResult``.

    Args:
        spectrum: objet portant ``f``, ``Zre``, ``Zim`` (convention ``Zim = −Im(Z) > 0``).
        nonneg, max_iter, n_tau, extend_decades: voir :class:`HybDRTSettings`.

    Returns:
        ``FitResult`` de même contrat que ``drt.engine_bayes.fit_drt`` ; ``converged`` est vrai
        ssi l'itération QPHB a convergé (aucune alerte de catégorie ``'convergence'``).

    Raises:
        ValueError: réglage ou spectre invalide (levée AVANT tout calcul).
        RuntimeError: moteur indisponible ; ou :class:`DRTComputationError` pour toute
            exception survenue PENDANT le calcul.
    """
    settings = HybDRTSettings(nonneg=nonneg, max_iter=max_iter, n_tau=n_tau, extend_decades=extend_decades)
    freq, Z = _validate_spectrum(spectrum)
    ok, why = engine_available()
    if not ok:
        raise RuntimeError(f"Moteur DRT indisponible — {why}")
    progress = _Progress()
    try:
        return _run_fit(spectrum, freq, Z, settings, model_name, progress)
    except Exception as exc:  # noqa: BLE001 — contrat : le pipeline ne reçoit que ValueError/RuntimeError
        error = _computation_error(exc, progress, freq, Z, settings)
        _LOG.error("%s", error.detail)
        raise error from exc


def _run_fit(spectrum, freq: np.ndarray, Z: np.ndarray, settings: HybDRTSettings,
             model_name: str, progress: _Progress) -> FitResult:
    progress.stage = "préparation de l'ajustement"
    order = np.argsort(freq)[::-1]          # HF → BF
    inv_order = np.argsort(order)
    f_s, Z_s = freq[order], Z[order]

    progress.stage = "ajustement hybrid-drt (QPHB)"
    model, qphb_converged, library_warnings, library_output = fit_base(f_s, Z_s, settings)
    progress.library_warnings = library_warnings

    progress.stage = "lecture de γ(τ), de Rp et de la reconstruction"
    tau = tau_grid(freq, settings.n_tau, settings.extend_decades)
    with _captured():
        gamma = np.asarray(model.predict_drt(tau), dtype=float)
        Rp = float(np.real(model.predict_r_p()))
        R_inf = float(np.real(model.predict_r_inf()))
        inductance = float(np.real((model.fit_parameters or {}).get("inductance", 0.0)))
        Zfit = np.asarray(model.predict_z(f_s), dtype=complex)[inv_order]
    if gamma.shape != tau.shape or not np.all(np.isfinite(gamma)):
        raise ValueError("γ(τ) non finie ou de forme inattendue en sortie de hybrid-drt.")
    recon = dg.reconstruction_error_relative(Z, Zfit)

    progress.stage = "candidats de pics (courbure de γ)"
    peak_tau_candidates, peak_note = find_peak_candidates(model)
    if peak_note:
        library_warnings = library_warnings + [peak_note]

    progress.stage = "bande de crédibilité"
    gamma_lo = gamma_hi = None
    ci_clipped = False
    with _captured():
        ci = model.predict_drt_ci(tau, quantiles=list(CI_QUANTILES))
    if ci is not None and ci[0] is not None:
        gamma_lo, gamma_hi = (np.asarray(c, dtype=float) for c in ci)
        if settings.nonneg and np.any(gamma_lo < 0):
            ci_clipped = True
            gamma_lo = np.maximum(gamma_lo, 0.0)

    conv_alerts = [] if qphb_converged else [dg.Alert(
        "qphb_not_converged", "convergence",
        f"hybrid-drt : l'itération QPHB n'a pas convergé en {settings.max_iter} itérations "
        "(fit.drt.hybdrt.max_iter).")]
    quality_alerts = dg.check_quality(rp=Rp, recon=recon, gamma=gamma, tau=tau)

    progress.stage = "extraction de Rct"
    notes: list = []
    tau_bounds = measured_tau_window(freq)
    mask, peak_idx, rct_source, rct_note = rct_window(
        tau, gamma, tau_bounds if RCT_PEAKS_IN_MEASURED_WINDOW else None)
    if mask is None:
        Rct, tau_Rct, rct_source = Rp, float("nan"), "rp_fallback"
        notes.append("Rct DRT calculé par REPLI sur Rp (aire totale sous γ : diffusion + transfert "
                     "de charge). Grandeur DIFFÉRENTE de l'arc de transfert — calibration à "
                     "interpréter avec prudence.")
    else:
        Rct = float(_integrate(tau, gamma, mask, peak_idx)[0])
        tau_Rct = float(tau[peak_idx])
    if rct_note:
        notes.append(rct_note)

    progress.stage = "assemblage du résultat"
    i_hf, i_lf = int(np.argmax(freq)), int(np.argmin(freq))
    span = float(np.real(Z[i_lf]) - np.real(Z[i_hf]))
    alerts = conv_alerts + quality_alerts
    converged = not any(a.category == "convergence" for a in alerts)
    Zfit_re, Zfit_im = np.real(Zfit), -np.imag(Zfit)
    zre, zim = np.asarray(spectrum.Zre, dtype=float), np.asarray(spectrum.Zim, dtype=float)
    diagnostics = {
        "engine_name": ENGINE_NAME,
        "settings": asdict(settings),
        "engine": f"drt.engine_hybdrt / hybrid-drt {HYBDRT_COMMIT[:7]} (drt/PROVENANCE.md)",
        "sampler": {},
        "qphb_converged": bool(qphb_converged),
        "reconstruction_error_relative": recon,
        "negative_area_fraction": dg.negative_area_fraction(tau, gamma),
        "Rp_ci95": [float("nan"), float("nan")],
        "Rct_ci95": [float("nan"), float("nan")],
        "rct_source": rct_source,
        "tau_window_measured": list(tau_bounds),
        "R_inf": R_inf,
        "inductance": inductance,
        "rp_vs_data_span": float(Rp / span) if span > 0 else float("nan"),
        "ci_lower_clipped": ci_clipped,
        "alerts": [asdict(a) for a in alerts],
        "notes": notes,
        "library_warnings": library_warnings,
        "library_output": library_output[-20:],
        "quality_ok": not alerts,
    }
    params = {
        "Rct": float(Rct),
        "Rp": Rp,
        "tau_Rct": tau_Rct,          # SECONDES
        "n_tau": int(len(tau)),
        "rct_source": rct_source,
        "drt_mode": DRT_MODE,
        "R_inf": R_inf,
        "L": inductance,
    }
    nan = float("nan")
    return FitResult(
        model_name=model_name,
        params=params,
        params_std={"Rct": nan},
        Zfit_re=Zfit_re,
        Zfit_im=Zfit_im,
        chi2_reduced=nan,             # pas de χ² pondéré pour la DRT (DRT-5)
        residuals_re=zre - Zfit_re,
        residuals_im=zim - Zfit_im,
        target_param="Rct",
        target_value=float(Rct),
        target_std=nan,               # aucun tirage a posteriori : pas d'incertitude inventée
        converged=converged,
        drt_tau=tau,
        drt_gamma=gamma,
        drt_mode=DRT_MODE,
        drt_gamma_lo=gamma_lo,
        drt_gamma_hi=gamma_hi,
        reconstruction_error=recon["rms"],
        reconstruction_error_relative=recon["max"],
        drt_diagnostics=diagnostics,
        drt_extras={"engine": ENGINE_NAME, "hybdrt_commit": HYBDRT_COMMIT, "settings": asdict(settings),
                    "peak_tau_candidates": peak_tau_candidates,
                    "peak_detection": "hybdrt_curvature" if peak_tau_candidates is not None else None},
        warnings=dg.messages(alerts) + notes,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Calculs OPTIONNELS : PFRT d'ensemble et dual fit (lancés à la demande)
# ─────────────────────────────────────────────────────────────────────────────
#: Facteurs de régularisation de l'ensemble PFRT : force × 1/facteur (défaut amont, scripts).
DEFAULT_PFRT_FACTORS: Tuple[float, ...] = tuple(float(x) for x in np.logspace(-1, 1, 11))
#: Loi a priori sur ln(facteur) et facteur effectif : défauts amont de ``DRT.predict_pfrt``
#: (prior_mu = −4, prior_sigma = 0,5, n_eff_factor = 0,5), recopiés pour publier le poids de
#: chaque DRT de l'ensemble (même formule que hybrid-drt, comme le script de référence).
PFRT_PRIOR_MU, PFRT_PRIOR_SIGMA, PFRT_N_EFF = -4.0, 0.5, 0.5
#: Sous-échantillonnage de la grille τ pour les DRT de l'ensemble (tracé seulement).
PFRT_ENSEMBLE_STRIDE = 5
DUAL_CRITERIA = ("bic", "lml", "lml-bic")
_CANDIDATE_COLUMNS = ("model_id", "num_peaks", "llh", "bic", "lml", "lml-bic")


def _floats(a) -> list:
    return [float(x) for x in np.asarray(a, dtype=float).ravel()]


def _prepared(spectrum, settings: HybDRTSettings):
    """Spectre validé, trié HF→BF (Z physique), grille τ dense de :func:`fit_drt`."""
    freq, Z = _validate_spectrum(spectrum)
    ok, why = engine_available()
    if not ok:
        raise RuntimeError(f"Moteur DRT indisponible — {why}")
    order = np.argsort(freq)[::-1]
    return freq, Z, freq[order], Z[order], tau_grid(freq, settings.n_tau, settings.extend_decades)


def _guarded(what: str, spectrum, settings: HybDRTSettings, body):
    """Exécute ``body(progress)`` ; toute exception → :class:`DRTComputationError` (étape, traceback)."""
    freq, Z = _validate_spectrum(spectrum)
    progress = _Progress()
    try:
        return body(progress)
    except (ValueError, RuntimeError) as exc:
        if isinstance(exc, DRTComputationError) or progress.stage == "validation":
            raise
        error = _computation_error(exc, progress, freq, Z, settings)
    except Exception as exc:  # noqa: BLE001 — contrat : ValueError/RuntimeError seulement
        error = _computation_error(exc, progress, freq, Z, settings)
    _LOG.error("%s : %s", what, error.detail)
    raise error


def run_pfrt(spectrum, *, factors=DEFAULT_PFRT_FACTORS, nonneg: bool = DEFAULT_NONNEG,
             max_iter: int = DEFAULT_MAX_ITER, n_tau: int = DEFAULT_N_TAU,
             extend_decades: float = DEFAULT_EXTEND_DECADES) -> dict:
    """PFRT d'ensemble (Huang et al., hybrid-drt ``pfrt_fit_eis``) d'un spectre → dict JSON.

    1) ensemble d'ajustements bayésiens hiérarchiques, force de régularisation × 1/facteur ;
    2) chaque ajustement pondéré par sa probabilité a posteriori (vraisemblance marginale × loi a
       priori sur le facteur) ; 3) dans chacun, pics cherchés dans la courbure de γ et probabilisés
       par l'incertitude de l'ajustement ; 4) PFRT(τ) = moyenne pondérée de ces probabilités.

    Clés : ``tau`` (grille de :func:`fit_drt`), ``curve_abs`` (probabilité 0–1),
    ``curve_norm`` (ramenée à un maximum de 1 : classement seulement), ``factors``,
    ``weights_rel`` (poids relatif de chaque DRT de l'ensemble, max = 1), ``ensemble`` (γ de
    chaque DRT, une ligne par facteur, sur ``tau_ensemble`` = un point sur
    :data:`PFRT_ENSEMBLE_STRIDE` de ``tau`` : 5 fois moins lourd en archive, assez pour le tracé),
    ``ensemble_peak_tau`` (pics de chaque DRT de l'ensemble),
    ``gamma_base`` (DRT de base), ``settings``, ``duration_s``.

    Raises:
        ValueError: spectre ou réglage invalide ; RuntimeError / DRTComputationError : échec.
    """
    settings = HybDRTSettings(nonneg=nonneg, max_iter=max_iter, n_tau=n_tau, extend_decades=extend_decades)
    factors = np.asarray(factors, dtype=float)
    if factors.ndim != 1 or factors.size < 2 or np.any(~np.isfinite(factors)) or np.any(factors <= 0):
        raise ValueError("PFRT : au moins 2 facteurs de régularisation finis et > 0 requis.")

    def body(progress):
        t0 = time.time()
        _freq, _Z, f_s, Z_s, tau = _prepared(spectrum, settings)
        progress.stage = "ajustement hybrid-drt de base (PFRT)"
        base, _conv, _w, _out = fit_base(f_s, Z_s, settings)
        progress.stage = "ensemble PFRT (pfrt_fit_eis)"
        with _captured():
            pfm = deepcopy(base)
            pfm.pfrt_fit_eis(f_s, Z_s, factors=factors)
            curve_norm = np.asarray(pfm.predict_pfrt(tau, normalize=True), dtype=float)
            curve_abs = np.clip(np.asarray(pfm.predict_pfrt(tau, normalize=False), dtype=float), 0.0, 1.0)
            gamma_base = np.asarray(base.predict_drt(tau), dtype=float)
        progress.stage = "DRT et pics de chaque membre de l'ensemble"
        ensemble, ens_peaks = [], []
        tau_fp = pfm.get_tau_eval(10)
        tau_ens = tau[::PFRT_ENSEMBLE_STRIDE]
        with _captured():
            for x_raw in pfm.pfrt_result["step_x"]:
                x = pfm.extract_qphb_parameters(x_raw)["x"]
                ensemble.append(np.asarray(pfm.predict_drt(tau_ens, x=x), dtype=float))
                try:
                    ens_peaks.append(sorted(_floats(np.atleast_1d(pfm.find_peaks(tau=tau_fp, x=x)))))
                except Exception:  # noqa: BLE001 — un membre sans pics lisibles ne compte pas
                    ens_peaks.append([])
        fac = np.asarray(pfm.pfrt_result["factors"], dtype=float)
        log_prior = -0.5 * (np.log(2 * np.pi) + 2 * np.log(PFRT_PRIOR_SIGMA)
                            + ((np.log(fac) - PFRT_PRIOR_MU) / PFRT_PRIOR_SIGMA) ** 2)
        log_post = log_prior + np.asarray(pfm.pfrt_result["step_llh"], dtype=float)
        w_rel = np.exp(PFRT_N_EFF * (log_post - np.max(log_post)))
        return {"tau": _floats(tau), "curve_abs": _floats(curve_abs), "curve_norm": _floats(curve_norm),
                "factors": _floats(fac), "weights_rel": _floats(w_rel),
                "tau_ensemble": _floats(tau_ens), "ensemble": [_floats(g) for g in ensemble],
                "ensemble_peak_tau": ens_peaks,
                "gamma_base": _floats(gamma_base), "settings": {**asdict(settings), "factors": _floats(factors)},
                "hybdrt_commit": HYBDRT_COMMIT, "duration_s": time.time() - t0}

    return _guarded("PFRT", spectrum, settings, body)


def run_dual_fit(spectrum, *, criterion: str = "bic", nonneg: bool = DEFAULT_NONNEG,
                 max_iter: int = DEFAULT_MAX_ITER, n_tau: int = DEFAULT_N_TAU,
                 extend_decades: float = DEFAULT_EXTEND_DECADES) -> dict:
    """Dual fit régression-classification (hybrid-drt ``dual_fit_eis``) d'un spectre → dict JSON.

    Construit des modèles DISCRETS à Q = 1, 2, 3… éléments de Havriliak-Negami
    Z = R / (1 + (jωτ0)^β)^α à partir de nombreux ajustements DRT, et les classe par facteurs de
    Bayes normalisés (meilleur = 1) selon ``criterion`` (BIC, LML ou LML-BIC).

    Clés : ``candidates`` (une ligne par Q : llh, bic, lml, lml-bic, ``B_<critère>`` pour les trois
    critères, ``is_best``), ``criterion``, ``best_id``, ``best_q``, ``processes`` (BRUTS, un par
    élément, triés par τ0 : τ0, τ_pic, R, α, β, dans la fenêtre mesurée ?), ``element_gamma``
    ({élément: γ sur ``tau``}), ``total_gamma``, ``params`` (paramètres du meilleur modèle),
    ``tau``, ``settings``, ``duration_s``. Fusion des doublons et tableau des processus :
    ``core/drt_optional.py``.
    """
    settings = HybDRTSettings(nonneg=nonneg, max_iter=max_iter, n_tau=n_tau, extend_decades=extend_decades)
    if criterion not in DUAL_CRITERIA:
        raise ValueError(f"Dual fit : critère inconnu {criterion!r} (attendu {DUAL_CRITERIA}).")

    def body(progress):
        t0 = time.time()
        freq, _Z, f_s, Z_s, tau = _prepared(spectrum, settings)
        progress.stage = "ajustement hybrid-drt de base (dual fit)"
        base, _conv, _w, _out = fit_base(f_s, Z_s, settings)
        progress.stage = "dual fit (dual_fit_eis)"
        with _captured():
            dual = deepcopy(base)
            dual.dual_fit_eis(f_s, Z_s, discrete_kw=dict(prior=True, prior_strength=None))
            cdf = dual.discrete_candidate_df.copy().reset_index(drop=True)
            bfs = {}
            for crit in DUAL_CRITERIA:
                try:
                    bfs[crit] = _floats(dual.evaluate_norm_bayes_factors("discrete", criterion=crit))
                except Exception:  # noqa: BLE001 — critère indisponible : NaN, jamais inventé
                    bfs[crit] = [float("nan")] * len(cdf)
            best_id = dual.get_best_candidate_id("discrete", criterion=criterion)
            model = dual.get_candidate(best_id, "discrete")["model"]
        progress.stage = "décomposition du meilleur modèle"
        candidates = []
        for i in range(len(cdf)):
            row = {c: float(cdf[c].iloc[i]) for c in _CANDIDATE_COLUMNS if c in cdf.columns}
            for crit in DUAL_CRITERIA:
                row[f"B_{crit}"] = bfs[crit][i] if i < len(bfs[crit]) else float("nan")
            row["is_best"] = bool(float(cdf["model_id"].iloc[i]) == float(best_id))
            candidates.append(row)
        best_q = int(round(next(r["num_peaks"] for r in candidates if r["is_best"])))
        params = {k: float(np.real(v)) for k, v in dict(model.parameter_dict).items()}
        tmin, tmax = measured_tau_window(freq)
        element_gamma, processes = {}, []
        with _captured():
            for nm in getattr(model, "element_names", []):
                try:
                    g = np.asarray(model.predict_element_drt(tau, nm), dtype=float)
                except Exception:  # noqa: BLE001 — R0, L0 : pas de distribution
                    continue
                if g.shape != tau.shape or not np.all(np.isfinite(g)) or not np.any(g != 0):
                    continue
                element_gamma[nm] = _floats(g)
                tau0 = float(np.exp(params.get(f"lntau_{nm}", float("nan"))))
                processes.append({"element": nm, "tau0_s": tau0, "tau_peak_s": float(tau[int(np.argmax(g))]),
                                  "R_Ohm": params.get(f"R_{nm}", float("nan")),
                                  "alpha_asymmetry": params.get(f"alpha_{nm}", float("nan")),
                                  "beta_broadening": params.get(f"beta_{nm}", float("nan")),
                                  "inside_measured_range": bool(tmin <= tau0 <= tmax)})
            try:
                total = _floats(model.predict_drt(tau))
            except Exception:  # noqa: BLE001
                total = _floats(np.sum([element_gamma[k] for k in element_gamma], axis=0)) if element_gamma else None
        processes.sort(key=lambda d: d["tau0_s"])
        return {"candidates": candidates, "criterion": criterion, "best_id": float(best_id), "best_q": best_q,
                "processes": processes, "element_gamma": element_gamma, "total_gamma": total, "params": params,
                "tau": _floats(tau), "settings": asdict(settings), "hybdrt_commit": HYBDRT_COMMIT,
                "duration_s": time.time() - t0}

    return _guarded("dual fit", spectrum, settings, body)
