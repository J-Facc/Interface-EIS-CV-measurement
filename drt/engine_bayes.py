# -*- coding: utf-8 -*-
"""drt/engine_bayes.py — moteur DRT « bayes_drt2 », durci autour de ``drt.bayes_drt2.Inverter``.

Un des deux moteurs derrière la façade ``drt/engine.py`` (l'autre : ``drt/engine_hybdrt.py``,
hybrid-drt), choisi par ``fit.drt.engine``. Ce module est l'ancien ``drt/engine.py``, déplacé
SANS changement de fond ; seuls la validation d'entrée, le Rct « moteur » et
:class:`DRTComputationError`, communs aux deux moteurs, vivent désormais dans
``drt/common.py`` (ré-exportés ici). Il avait remplacé
``fits/drt_fit.py`` + ``vendor/``, supprimés, à l'étape 5 de la refonte. Aucun import Streamlit ; aucun import de
``core`` (sens de dépendance ``core`` → ``drt`` → ``fits.result``, AUDIT.md CPL-1) : le
spectre est lu par ses seuls attributs ``f``, ``Zre``, ``Zim``.

Ce que ce module ajoute à ``Inverter`` (et pourquoi — AUDIT.md §4)
------------------------------------------------------------------
* **HMC par défaut** (``mode='sample'``, décision utilisateur : fiabilité > vitesse) ;
  ``mode='optimize'`` (MAP L-BFGS) reste disponible pour un aperçu rapide.
* **Réglages explicites**, tous des constantes documentées ci-dessous et justifiées par
  ``drt/VALIDATION_REGLAGES.md`` — aucun défaut implicite de la bibliothèque n'est subi
  (correction de DRT-1/DRT-9 : ``nonneg``, ``init_from_ridge``, graine…).
* **Diagnostics HMC lus, jamais inventés** : R-hat, ESS bulk/tail, divergences,
  saturation de profondeur d'arbre, E-BFMI (``drt.diagnostics.sampler_diagnostics``,
  API cmdstanpy ``CmdStanMCMC.summary/divergences/max_treedepths/method_variables``).
* **Gardes qualité** (``drt.diagnostics``) qui remplissent ``FitResult.warnings`` ;
  ``converged`` est CALCULÉ (plus de ``True`` codé en dur — correction de DRT-2).
* ``params['tau_Rct']`` en **secondes** (correction de DRT-4 : c'était ln τ).
* **Échec de calcul diagnostiquable** : toute exception survenue pendant le calcul devient une
  :class:`DRTComputationError` (``RuntimeError``) qui nomme l'étape, la cause (classe ET message)
  et la ligne d'origine, et porte le traceback complet dans ``.detail`` (écrit au journal par
  ``core.pipeline``). Un « domain error » nu ne se reproduit plus pour être compris.
* **Aucun état partagé entre deux fits** : chaque appel crée un ``Inverter`` ET un dict
  ``distributions`` neufs (:func:`_fresh_distributions`) — le défaut amont, mutable, gardait
  ``tau``/``epsilon`` du spectre précédent d'une instance à l'autre.
* **Version de CmdStan** : ``drt_diagnostics['cmdstan_version']`` ; si ce n'est pas la version
  des réglages validés (``drt.cmdstan_version``), une note le dit dans ``FitResult.warnings``.
* ``chi2_reduced = NaN`` : la DRT ne calcule pas de χ² pondéré ; l'erreur de
  reconstruction relative a son propre champ ``reconstruction_error_relative`` (max) et
  ``reconstruction_error`` suit la formule RMS du fit Orazem (DRT-5).

Conventions (inchangées par rapport à l'ancien ``fits/drt_fit.py``)
----------------------------------------------------------
* Le loader stocke ``Zim = −Im(Z) > 0`` ; bayes_drt2 attend ``Z = Zre − j·Zim``.
* Fréquences **mesurées** triées HF→BF avant l'inversion ; tout est remis dans l'ordre
  d'origine en sortie.
* ``Rct`` : convention « Bissessur » — pic **pénultième** de γ(τ), aire trapèze sur
  ±3 en ln τ ; un seul pic → ``peak_single`` (signalé) ; aucun → repli ``Rp`` (signalé).
  Seule différence avec l'ancien ``fits/drt_fit.py`` : les pics candidats sont pris DANS la fenêtre
  de τ mesurée (:data:`RCT_PEAKS_IN_MEASURED_WINDOW`, justification mesurée dans
  VALIDATION_REGLAGES.md §5). AUDIT.md DRT-10 n'est traité qu'en partie : une ondulation
  située DANS la fenêtre pourrait encore être prise pour un pic.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import traceback
import warnings
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np

from drt import diagnostics as dg
from drt.common import (MIN_POINTS, RCT_PEAKS_IN_MEASURED_WINDOW, DRTComputationError,  # noqa: F401 — ré-exportés
                        _integrate, _local_maxima, _short_path, _validate_spectrum, measured_tau_window,
                        rct_window)
from drt.cmdstan_version import PINNED_CMDSTAN_VERSION, installed_version, version_warning
from fits.result import FitResult

ENGINE_NAME = "bayes_drt2"
DIST_NAME = "DRT"
MODEL_NAME = "drt_bayes"

_LOG = logging.getLogger("drt.engine")

# ─────────────────────────────────────────────────────────────────────────────
# Réglages par défaut — CHAQUE valeur est justifiée dans drt/VALIDATION_REGLAGES.md
# ─────────────────────────────────────────────────────────────────────────────
#: Mode par défaut : HMC (NUTS). Décision utilisateur (fiabilité > vitesse) ; seul
#: mode fournissant des diagnostics de convergence et des intervalles de crédibilité.
DEFAULT_MODE: str = "sample"
#: DRT contrainte ≥ 0 (modèle Stan ``Series_pos``). VALIDATION_REGLAGES.md §2-3 : sans
#: elle, HMC ne mélange pas sur des arcs RC nets (profondeur d'arbre saturée, R-hat jusqu'à
#: 2,3) et le MAP tombe dans des optima à Rp < 0. Coût : biais positif de la moyenne a
#: posteriori de Rp (+0,6 à +1,5 %, §4).
DEFAULT_NONNEG: bool = True
#: Initialisation par la solution ridge hyperparamétrique. VALIDATION_REGLAGES.md §2 et
#: §3.4 : indispensable au MAP (sinon Rp +7,8 % sur un cas), neutre en HMC.
DEFAULT_INIT_FROM_RIDGE: bool = True
#: Graine Stan (optimiseur ET échantillonneur). Même valeur que le défaut amont
#: (``Inverter.fit(random_seed=1234)``), mais désormais EXPLICITE et enregistrée dans
#: chaque résultat : deux appels de mêmes données et même graine donnent le même γ(τ).
DEFAULT_RANDOM_SEED: int = 1234
#: Contrôle HMC. VALIDATION_REGLAGES.md §3.2-3.3 : le défaut amont (2 chaînes × 200/200)
#: ne permet ni un R-hat fiable ni l'ESS ≥ 100/chaîne ; 4 chaînes (Vehtari et al. 2021) ;
#: 2000 tirages/chaîne car 500 puis 1000 laissaient l'ESS sous 400 (= 100 × 4 chaînes) sur
#: des spectres de type Randles (ESS bulk/tail 356/254 à 1000 tirages).
DEFAULT_CHAINS: int = 4
DEFAULT_WARMUP: int = 500
DEFAULT_SAMPLES: int = 2000
#: adapt_delta de NUTS (cible d'acceptation de l'adaptation du pas). Amont : 0,9 codé en
#: dur → 3 à 24 divergences par ajustement sur les arcs RC nets sous nonneg ; 0,99 : aucune
#: (VALIDATION_REGLAGES.md §3.2). Exige le patch 2 de drt/PROVENANCE.md (paramètre exposé,
#: défaut amont inchangé).
DEFAULT_ADAPT_DELTA: float = 0.99
#: Itérations max de L-BFGS (mode 'optimize') — défaut amont.
DEFAULT_MAX_ITER: int = 50000

VALID_MODES = ("sample", "optimize")


@dataclass(frozen=True)
class DRTSettings:
    """Réglages d'une inversion — enregistrés tels quels dans ``drt_diagnostics``."""

    mode: str = DEFAULT_MODE
    nonneg: bool = DEFAULT_NONNEG
    init_from_ridge: bool = DEFAULT_INIT_FROM_RIDGE
    random_seed: int = DEFAULT_RANDOM_SEED
    chains: int = DEFAULT_CHAINS
    warmup: int = DEFAULT_WARMUP
    samples: int = DEFAULT_SAMPLES
    adapt_delta: float = DEFAULT_ADAPT_DELTA
    max_iter: int = DEFAULT_MAX_ITER

    def __post_init__(self):
        if self.mode not in VALID_MODES:
            raise ValueError(f"Mode DRT inconnu : {self.mode!r} (attendu {VALID_MODES}).")
        seed = self.random_seed
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not (0 <= int(seed) < 2 ** 32):
            raise ValueError(f"random_seed doit être un entier dans [0, 2**32) (reçu {seed!r}).")
        for name in ("chains", "warmup", "samples", "max_iter"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
                raise ValueError(f"{name} doit être un entier ≥ 1 (reçu {v!r}).")
        d = self.adapt_delta
        if isinstance(d, bool) or not isinstance(d, (int, float, np.floating)) or not (0.0 < float(d) < 1.0):
            raise ValueError(f"adapt_delta doit être dans ]0, 1[ (reçu {d!r}).")


# ─────────────────────────────────────────────────────────────────────────────
# Disponibilité
# ─────────────────────────────────────────────────────────────────────────────
def _import_inverter():
    """Importe ``Inverter`` à la demande (cvxopt, cmdstanpy, matplotlib requis)."""
    from drt.bayes_drt2.inversion import Inverter  # noqa: WPS433 — import différé voulu

    return Inverter


def _fresh_distributions() -> dict:
    """Dict ``distributions`` NEUF pour chaque ``Inverter`` — même contenu que le défaut amont.

    Ne jamais construire ``Inverter()`` sans cet argument. Le défaut amont
    ``Inverter.__init__(distributions={'DRT': {'kernel': 'DRT'}})`` est un argument par défaut
    MUTABLE, stocké sans copie, et ``_prep_matrices`` y écrit la grille ``tau`` et ``epsilon``
    du spectre ajusté : ce dict est donc partagé par toutes les instances du processus,
    même « fraîches ». Deux conséquences, mesurées (drt/PROVENANCE.md, §3, écarts non patchés) :

    * **erreur silencieuse** : ``epsilon`` n'est calculé que s'il est absent du dict, donc
      chaque spectre après le premier du processus héritait de l'epsilon de son prédécesseur
      (jusqu'à 1,6 % d'écart sur des plages tronquées), et son γ(τ) dépendait de l'ordre des fits ;
    * **ValueError** ``matmul … (size 80 is different from 90)`` dans ``predict_distribution``
      quand un autre fit (autre taille de grille) écrivait ``tau`` entre le ``fit`` et la lecture
      d'un premier — deux analyses Streamlit concurrentes dans le même processus.
    """
    return {DIST_NAME: {"kernel": "DRT"}}


def library_available() -> Tuple[bool, Optional[str]]:
    """(True, None) si bayes_drt2 et ses dépendances Python (cvxopt, cmdstanpy) sont
    importables, sinon (False, raison). Ne vérifie PAS CmdStan (voir ``engine_available``) :
    sert au démarrage de l'app, qui constate l'état de CmdStan sans l'installer (c'est
    ``launch.bat`` / ``setup_drt_bayesien.py --ensure`` qui l'installent)."""
    try:
        _import_inverter()
    except Exception as exc:  # noqa: BLE001 — toute cause d'import rend la DRT indisponible
        return False, f"bayes_drt2 non importable : {exc}"
    return True, None


def engine_available() -> Tuple[bool, Optional[str]]:
    """(True, None) si bayes_drt2 est importable ET CmdStan installé, sinon (False, raison)."""
    ok, why = library_available()
    if not ok:
        return ok, why
    try:
        import cmdstanpy

        cmdstanpy.cmdstan_path()
    except Exception as exc:  # noqa: BLE001
        return False, f"CmdStan introuvable : {exc}"
    return True, None


def cmdstan_version_info() -> Tuple[Optional[str], Optional[str]]:
    """``(version, avertissement)`` du CmdStan ACTIF (celui que cmdstanpy utilisera).

    ``version`` est « x.y.z » (``None`` si indéterminable ou si CmdStan est absent) ;
    ``avertissement`` n'est non vide que si cette version n'est pas ``PINNED_CMDSTAN_VERSION``,
    celle de ``drt/VALIDATION_REGLAGES.md``. Aucun effet de bord : ne lit que le chemin déjà
    enregistré (``setup_drt_bayesien.register``) et le ``makefile`` de CmdStan. CmdStan absent
    → ``(None, None)`` : ce cas relève de :func:`engine_available`, pas d'un avertissement.
    """
    try:
        import cmdstanpy

        path = cmdstanpy.cmdstan_path()
    except Exception:  # noqa: BLE001
        return None, None
    version = installed_version(path)
    return version, version_warning(version)


@contextlib.contextmanager
def _quiet_cmdstanpy(level: int = logging.ERROR):
    """Abaisse le bruit du logger cmdstanpy pendant l'inversion (AUDIT.md DRT-12).

    Ce que ce logger signale (divergences, « may have failed to converge ») est de toute
    façon relu et converti en alertes par ``drt.diagnostics``.
    """
    try:  # cmdstanpy initialise SON logger (niveau DEBUG) au premier get_logger() :
        from cmdstanpy.utils import get_logger  # l'appeler d'abord, sinon notre niveau
        lg = get_logger()                       # serait écrasé pendant l'inversion.
    except Exception:  # noqa: BLE001
        lg = logging.getLogger("cmdstanpy")
    old = lg.level
    lg.setLevel(level)
    try:
        yield
    finally:
        lg.setLevel(old)


# ─────────────────────────────────────────────────────────────────────────────
# Tirages a posteriori de γ(τ) (mode 'sample')
# ─────────────────────────────────────────────────────────────────────────────
def _posterior_gamma_draws(inv, tau: np.ndarray, gamma_mean: np.ndarray) -> Optional[np.ndarray]:
    """γ(τ) pour CHAQUE tirage HMC, ou ``None`` si la reconstruction n'est pas vérifiable.

    Reproduit ``Inverter.predict_distribution`` (branche standard) tirage par tirage :
    γ = Φ·(x·Z_scale), Φ_{ij} = φ(ln(τ_i/τ_j^base), ε). Utilise des attributs internes
    (``_sample_result``, ``_rescale_coef``) : on vérifie donc que la moyenne des tirages
    redonne EXACTEMENT (à 1e-8 près) le γ public ; sinon on renonce (pas d'incertitude
    inventée).
    """
    try:
        from drt.bayes_drt2.matrices import get_basis_func

        info = inv.distributions[DIST_NAME]
        x = np.asarray(inv._sample_result["x"], dtype=float)
        coef = inv._rescale_coef(x, info["dist_type"])
        phi = get_basis_func(inv.basis_type)
        bases = np.array([phi(np.log(tau / t_m), info["epsilon"]) for t_m in info["tau"]]).T
        draws = coef @ bases.T  # (tirages, n_tau)
    except Exception:  # noqa: BLE001
        return None
    scale = max(float(np.max(np.abs(gamma_mean))), 1e-300)
    if draws.ndim != 2 or np.max(np.abs(draws.mean(axis=0) - gamma_mean)) > 1e-8 * scale:
        return None
    return draws


# ─────────────────────────────────────────────────────────────────────────────
# Inversion
# ─────────────────────────────────────────────────────────────────────────────
class _Progress:
    """Où en est le calcul — lu par :func:`_computation_error` si une exception survient."""

    def __init__(self) -> None:
        self.stage: str = "validation"
        self.stan_model: Optional[str] = None
        self.library_warnings: list = []


def _computation_error(exc: BaseException, progress: _Progress, freq: np.ndarray,
                       Z: np.ndarray, settings: DRTSettings) -> DRTComputationError:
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
    version, _ = cmdstan_version_info()
    lines = [
        f"Échec du calcul DRT à l'étape « {progress.stage} » : {what}",
        f"  levé dans : {where}",
        f"  spectre : {freq.size} points, f ∈ [{f_min:.6g} ; {f_max:.6g}] Hz, "
        f"|Z| ∈ [{float(np.min(abs_z)):.6g} ; {float(np.max(abs_z)):.6g}] Ω, "
        f"{int(np.sum(abs_z == 0))} point(s) à Z = 0",
        f"  réglages : {asdict(settings)}",
        f"  modèle Stan : {progress.stan_model}",
        f"  CmdStan : {version} (validé : {PINNED_CMDSTAN_VERSION}) ; python {sys.version.split()[0]}",
    ]
    if progress.library_warnings:
        lines.append("  avertissements émis avant l'échec :")
        lines += [f"    - {w}" for w in progress.library_warnings]
    lines.append("Traceback complet de la cause :")
    lines.append("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    return DRTComputationError(message, "\n".join(lines))


def fit_drt(spectrum, *, mode: str = DEFAULT_MODE, nonneg: bool = DEFAULT_NONNEG,
            init_from_ridge: bool = DEFAULT_INIT_FROM_RIDGE, random_seed: int = DEFAULT_RANDOM_SEED,
            chains: int = DEFAULT_CHAINS, warmup: int = DEFAULT_WARMUP, samples: int = DEFAULT_SAMPLES,
            adapt_delta: float = DEFAULT_ADAPT_DELTA, max_iter: int = DEFAULT_MAX_ITER,
            model_name: str = MODEL_NAME) -> FitResult:
    """DRT d'un spectre + diagnostics + gardes qualité → ``FitResult``.

    Args:
        spectrum: objet portant ``f``, ``Zre``, ``Zim`` (convention ``Zim = −Im(Z) > 0``),
            typiquement un ``core.models.EISSpectrum``.
        mode: ``'sample'`` (HMC, **défaut**) ou ``'optimize'`` (MAP, aperçu rapide sans
            diagnostic de convergence ni intervalle).
        nonneg, init_from_ridge: options de ``Inverter.fit`` (voir constantes ``DEFAULT_*``).
        random_seed: graine Stan, entier dans [0, 2**32) ; même graine + mêmes données ⇒
            même résultat (enregistrée dans ``drt_diagnostics['settings']``).
        chains, warmup, samples, adapt_delta: contrôle HMC (ignorés en mode ``'optimize'``).
        max_iter: itérations L-BFGS (mode ``'optimize'``).

    Returns:
        ``FitResult`` dont ``warnings`` contient toutes les alertes (convergence, qualité,
        extraction de Rct) et ``drt_diagnostics`` le détail chiffré. ``converged`` est vrai
        ssi aucune alerte de catégorie ``'convergence'``.

    Raises:
        ValueError: réglage ou spectre invalide (levée AVANT tout calcul).
        RuntimeError: moteur indisponible ; ou :class:`DRTComputationError` — toute exception
            survenue PENDANT le calcul (CmdStan, cvxopt, numpy…), qui porte l'étape, l'origine
            exacte et le traceback complet de la cause (voir cette classe).
    """
    settings = DRTSettings(mode=mode, nonneg=bool(nonneg), init_from_ridge=bool(init_from_ridge),
                           random_seed=random_seed,
                           chains=chains, warmup=warmup, samples=samples, adapt_delta=adapt_delta,
                           max_iter=max_iter)
    freq, Z = _validate_spectrum(spectrum)
    ok, why = engine_available()
    if not ok:
        raise RuntimeError(f"Moteur DRT indisponible — {why}")
    progress = _Progress()
    try:
        return _run_inversion(spectrum, freq, Z, settings, model_name, progress)
    except Exception as exc:  # noqa: BLE001 — contrat : le pipeline ne reçoit que ValueError/RuntimeError
        error = _computation_error(exc, progress, freq, Z, settings)
        _LOG.error("%s", error.detail)
        raise error from exc


def _run_inversion(spectrum, freq: np.ndarray, Z: np.ndarray, settings: DRTSettings,
                   model_name: str, progress: "_Progress") -> FitResult:
    """Corps de :func:`fit_drt` après validation : inversion, diagnostics, extraction de Rct.

    ``progress.stage`` nomme l'étape en cours, pour que l'échec en dise l'endroit.
    """
    progress.stage = "préparation de l'inversion"
    Inverter = _import_inverter()

    order = np.argsort(freq)[::-1]          # HF → BF sur les fréquences mesurées
    inv_order = np.argsort(order)
    f_s, Z_s = freq[order], Z[order]

    kw = dict(mode=settings.mode, nonneg=settings.nonneg, init_from_ridge=settings.init_from_ridge,
              random_seed=int(settings.random_seed))
    if settings.mode == "sample":
        kw.update(chains=int(settings.chains), warmup=int(settings.warmup), samples=int(settings.samples),
                  adapt_delta=float(settings.adapt_delta))
    else:
        kw.update(max_iter=int(settings.max_iter))

    inv = Inverter(distributions=_fresh_distributions())
    progress.stage = f"inversion bayes_drt2 (ridge puis Stan, mode {settings.mode})"
    with _quiet_cmdstanpy(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            inv.fit(f_s, Z_s, **kw)
        except Exception:
            # Les avertissements émis avant l'échec (numpy « invalid value », cvxopt…) sont
            # souvent la cause : ils se perdraient avec ce contexte.
            progress.library_warnings = sorted({f"{w.category.__name__}: {w.message}" for w in caught})
            progress.stan_model = getattr(inv, "stan_model_name", None)
            raise
    progress.stan_model = getattr(inv, "stan_model_name", None)
    library_warnings = sorted({f"{w.category.__name__}: {w.message}" for w in caught
                               if not issubclass(w.category, (SyntaxWarning, DeprecationWarning))})

    progress.stage = "lecture de γ(τ), de Rp et de la reconstruction"
    try:
        tau = np.asarray(inv.distributions[DIST_NAME]["tau"], dtype=float)
    except KeyError as exc:
        raise KeyError(f"Distribution '{DIST_NAME}' absente ; clés : {list(inv.distributions)}.") from exc
    gamma = np.asarray(inv.predict_distribution(DIST_NAME, tau=tau), dtype=float)
    Rp = float(inv.predict_Rp())
    Zfit = np.asarray(inv.predict_Z(f_s))[inv_order]
    recon = dg.reconstruction_error_relative(Z, Zfit)

    gamma_lo = gamma_hi = None
    Rp_ci = (float("nan"), float("nan"))
    sampler = None
    if settings.mode == "sample":
        progress.stage = "intervalles de crédibilité et diagnostics HMC"
        gamma_lo = np.asarray(inv.predict_distribution(DIST_NAME, tau=tau, percentile=2.5), dtype=float)
        gamma_hi = np.asarray(inv.predict_distribution(DIST_NAME, tau=tau, percentile=97.5), dtype=float)
        Rp_ci = (float(inv.predict_Rp(percentile=2.5)), float(inv.predict_Rp(percentile=97.5)))
        sampler = dg.sampler_diagnostics(inv.stan_mcmc)
        conv_alerts = dg.check_sampler(sampler)
    else:
        mle_ok = bool(getattr(inv.stan_mle, "converged", False))
        conv_alerts = [] if mle_ok else [dg.Alert("optimizer_not_converged", "convergence",
                                                  "L-BFGS (CmdStan) n'a pas convergé.")]
        sampler = {"optimizer_converged": mle_ok}

    quality_alerts = dg.check_quality(rp=Rp, recon=recon, gamma=gamma, tau=tau)

    # Rct (Bissessur) — τ en secondes ; incertitude a posteriori en mode 'sample'
    progress.stage = "extraction de Rct"
    notes: list = []
    cmdstan_version, version_note = cmdstan_version_info()
    if version_note:                       # réglages validés sur une AUTRE version de CmdStan
        notes.append(version_note)
    tau_bounds = measured_tau_window(freq)
    mask, peak_idx, rct_source, rct_note = rct_window(
        tau, gamma, tau_bounds if RCT_PEAKS_IN_MEASURED_WINDOW else None)
    Rct_std = float("nan")   # NaN = non calculée (MAP, ou tirages illisibles) — jamais 0 inventé
    Rct_ci = (float("nan"), float("nan"))
    if mask is None:
        Rct, tau_Rct, rct_source = Rp, float("nan"), "rp_fallback"
        notes.append("Rct DRT calculé par REPLI sur Rp (aire totale sous γ : diffusion + transfert "
                     "de charge). Grandeur DIFFÉRENTE de l'arc de transfert — calibration à "
                     "interpréter avec prudence.")
        if rct_note:
            notes.append(rct_note)
    else:
        Rct = float(_integrate(tau, gamma, mask, peak_idx)[0])
        tau_Rct = float(tau[peak_idx])
        if rct_note:
            notes.append(rct_note)
        if settings.mode == "sample":
            draws = _posterior_gamma_draws(inv, tau, gamma)
            if draws is not None:
                rct_draws = _integrate(tau, draws, mask, peak_idx)
                Rct_std = float(np.std(rct_draws, ddof=1))
                Rct_ci = (float(np.percentile(rct_draws, 2.5)), float(np.percentile(rct_draws, 97.5)))
            else:
                notes.append("Incertitude a posteriori de Rct non calculable (tirages illisibles).")

    progress.stage = "assemblage du résultat"
    alerts = conv_alerts + quality_alerts
    converged = not any(a.category == "convergence" for a in alerts)
    Zfit_re, Zfit_im = np.real(Zfit), -np.imag(Zfit)
    zre, zim = np.asarray(spectrum.Zre, dtype=float), np.asarray(spectrum.Zim, dtype=float)

    diagnostics = {
        "engine_name": ENGINE_NAME,
        "settings": asdict(settings),
        "engine": "drt.engine_bayes / bayes_drt2 99d5b60 (drt/PROVENANCE.md)",
        "stan_model": getattr(inv, "stan_model_name", None),
        "cmdstan_version": cmdstan_version,
        "cmdstan_validated_version": PINNED_CMDSTAN_VERSION,
        "sampler": sampler,
        "reconstruction_error_relative": recon,
        "negative_area_fraction": dg.negative_area_fraction(tau, gamma),
        "Rp_ci95": list(Rp_ci),
        "Rct_ci95": list(Rct_ci),
        "rct_source": rct_source,
        "tau_window_measured": list(tau_bounds),
        "alerts": [asdict(a) for a in alerts],
        "notes": notes,
        "library_warnings": library_warnings,
        "quality_ok": not alerts,
    }
    params = {
        "Rct": float(Rct),
        "Rp": Rp,
        "tau_Rct": tau_Rct,          # SECONDES (DRT-4)
        "n_tau": int(len(tau)),
        "rct_source": rct_source,
        "drt_mode": settings.mode,
    }
    return FitResult(
        model_name=model_name,
        params=params,
        params_std={"Rct": Rct_std},
        Zfit_re=Zfit_re,
        Zfit_im=Zfit_im,
        chi2_reduced=float("nan"),   # pas de χ² pondéré pour la DRT (DRT-5)
        residuals_re=zre - Zfit_re,
        residuals_im=zim - Zfit_im,
        target_param="Rct",
        target_value=float(Rct),
        target_std=Rct_std,
        converged=converged,
        drt_tau=tau,
        drt_gamma=gamma,
        drt_mode=settings.mode,
        drt_gamma_lo=gamma_lo,
        drt_gamma_hi=gamma_hi,
        reconstruction_error=recon["rms"],
        reconstruction_error_relative=recon["max"],
        drt_diagnostics=diagnostics,
        drt_extras={"engine": ENGINE_NAME, "settings": asdict(settings)},
        warnings=dg.messages(alerts) + notes,
    )
