# -*- coding: utf-8 -*-
"""drt/engine.py — FAÇADE des moteurs DRT : mêmes noms publics qu'avant, deux moteurs derrière.

* ``"bayes_drt2"`` → ``drt/engine_bayes.py`` (bayes_drt2 + CmdStan : MAP ``optimize`` ou HMC
  ``sample``) — moteur par DÉFAUT tant que ``drt/VALIDATION_HYBDRT.md`` n'a pas conclu ;
* ``"hybdrt"`` → ``drt/engine_hybdrt.py`` (hybrid-drt, QPHB, sans CmdStan).

Le moteur est choisi par ``fit.drt.engine`` (``config/default.yaml``) et transmis à
:func:`fit_drt` par l'argument ``engine`` ; sans lui, c'est :data:`DEFAULT_ENGINE`. Les deux
moteurs rendent le MÊME contrat ``FitResult`` (``tests/test_drt_fitresult_contract.py``) et
partagent la validation d'entrée, le Rct « moteur » et :class:`DRTComputationError`
(``drt/common.py``). ``core``, l'interface et les exports n'ont donc presque rien à savoir du
moteur : ils lisent ``FitResult.drt_mode`` (``optimize`` / ``sample`` / ``qphb``) et
``drt_diagnostics['engine_name']``.

Compatibilité : les noms historiques de ce module (``DEFAULT_MODE``, ``DRTSettings``,
``DIST_NAME``, ``cmdstan_version_info``…) restent ceux de bayes_drt2 ; les internes de
bayes_drt2 (``_import_inverter``, ``_fresh_distributions``…) se trouvent dans
``drt.engine_bayes``. Aucun import Streamlit, aucun import de ``core``.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Optional, Tuple

from drt import engine_bayes, engine_hybdrt
from drt.common import (MIN_POINTS, RCT_PEAKS_IN_MEASURED_WINDOW, DRTComputationError,  # noqa: F401
                        _integrate, measured_tau_window, rct_window)
from drt.engine_bayes import (DEFAULT_ADAPT_DELTA, DEFAULT_CHAINS, DEFAULT_INIT_FROM_RIDGE,  # noqa: F401
                              DEFAULT_MAX_ITER, DEFAULT_MODE, DEFAULT_NONNEG, DEFAULT_RANDOM_SEED,
                              DEFAULT_SAMPLES, DEFAULT_WARMUP, DIST_NAME, VALID_MODES, DRTSettings,
                              cmdstan_version_info)
from fits.result import FitResult

#: Clé de ``fit_results`` des DRT — la MÊME pour les deux moteurs (archives existantes).
MODEL_NAME = engine_bayes.MODEL_NAME

ENGINE_BAYES = "bayes_drt2"
ENGINE_HYBDRT = "hybdrt"
ENGINES = (ENGINE_BAYES, ENGINE_HYBDRT)
#: Moteur par défaut. Ne passe à ``hybdrt`` qu'après drt/VALIDATION_HYBDRT.md.
DEFAULT_ENGINE = ENGINE_BAYES

ENGINE_LABELS = {
    ENGINE_BAYES: "bayes_drt2 (CmdStan : MAP ou HMC)",
    ENGINE_HYBDRT: "hybrid-drt (bayésien hiérarchique, QPHB)",
}

#: Réglages acceptés par chaque moteur (hors ``engine``), dans ``fit_drt(**kwargs)``.
ENGINE_KEYS = {
    ENGINE_BAYES: ("mode", "nonneg", "init_from_ridge", "random_seed", "chains", "warmup", "samples",
                   "adapt_delta", "max_iter"),
    ENGINE_HYBDRT: ("nonneg", "max_iter", "n_tau", "extend_decades"),
}

_MODULES = {ENGINE_BAYES: engine_bayes, ENGINE_HYBDRT: engine_hybdrt}
_SETTINGS = {ENGINE_BAYES: DRTSettings, ENGINE_HYBDRT: engine_hybdrt.HybDRTSettings}


def _resolve(engine: Optional[str]) -> str:
    name = DEFAULT_ENGINE if engine is None else engine
    if name not in ENGINES:
        raise ValueError(f"Moteur DRT inconnu : {name!r} (attendu {ENGINES}).")
    return name


def settings_for(engine: Optional[str] = None, **kwargs):
    """Réglages VALIDÉS du moteur (``DRTSettings`` ou ``HybDRTSettings``).

    Raises:
        ValueError: moteur inconnu, clé inconnue pour ce moteur, ou valeur invalide.
    """
    name = _resolve(engine)
    unknown = sorted(set(kwargs) - set(ENGINE_KEYS[name]))
    if unknown:
        raise ValueError(f"Réglage(s) inconnu(s) pour le moteur {name} : {unknown} "
                         f"(acceptés : {list(ENGINE_KEYS[name])}).")
    return _SETTINGS[name](**kwargs)


def drt_mode_of(engine: Optional[str] = None, mode: Optional[str] = None) -> str:
    """Mode réellement exécuté : ``optimize``/``sample`` (bayes_drt2) ou ``qphb`` (hybrid-drt)."""
    if _resolve(engine) == ENGINE_HYBDRT:
        return engine_hybdrt.DRT_MODE
    return mode or DEFAULT_MODE


def library_available(engine: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    """(True, None) si les bibliothèques Python du moteur sont importables, sinon (False, raison)."""
    return _MODULES[_resolve(engine)].library_available()


def engine_available(engine: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    """(True, None) si le moteur peut calculer (bayes_drt2 : CmdStan compris), sinon (False, raison)."""
    return _MODULES[_resolve(engine)].engine_available()


def fit_drt(spectrum, *, engine: Optional[str] = None, **kwargs) -> FitResult:
    """DRT d'un spectre par le moteur ``engine`` (défaut :data:`DEFAULT_ENGINE`).

    ``kwargs`` : réglages du moteur (:data:`ENGINE_KEYS`) et ``model_name``.

    Raises:
        ValueError: moteur inconnu, réglage ou spectre invalide (avant tout calcul).
        RuntimeError: moteur indisponible, ou :class:`DRTComputationError` (échec pendant le calcul).
    """
    name = _resolve(engine)
    model_name = kwargs.pop("model_name", MODEL_NAME)
    settings = settings_for(name, **kwargs)
    return _MODULES[name].fit_drt(spectrum, model_name=model_name, **asdict(settings))


# ─────────────────────────────────────────────────────────────────────────────
# Calculs optionnels (hybrid-drt), indépendants du moteur DRT principal
# ─────────────────────────────────────────────────────────────────────────────
def run_pfrt(spectrum, **kwargs) -> dict:
    """PFRT d'ensemble (hybrid-drt) — voir ``drt.engine_hybdrt.run_pfrt``."""
    return engine_hybdrt.run_pfrt(spectrum, **kwargs)


def run_dual_fit(spectrum, **kwargs) -> dict:
    """Dual fit (hybrid-drt) — voir ``drt.engine_hybdrt.run_dual_fit``."""
    return engine_hybdrt.run_dual_fit(spectrum, **kwargs)
