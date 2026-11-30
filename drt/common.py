# -*- coding: utf-8 -*-
"""drt/common.py — ce que les DEUX moteurs DRT partagent, indépendant de l'algorithme d'inversion.

Extrait de l'ancien ``drt/engine.py`` (devenu ``drt/engine_bayes.py``) sans changement de
fond, pour que ``drt/engine_bayes.py`` (bayes_drt2) et ``drt/engine_hybdrt.py`` (hybrid-drt)
appliquent EXACTEMENT les mêmes règles :

* validation d'entrée d'un spectre (:func:`_validate_spectrum`, :data:`MIN_POINTS`) ;
* fenêtre de τ mesurée et Rct « moteur » (convention Bissessur : pic pénultième ±3 en ln τ,
  colonne de contrôle — le Rct retenu par l'application est celui de ``core/drt_peak.py``) ;
* :class:`DRTComputationError`, contrat d'échec de ``fit_drt`` (``RuntimeError`` portant le
  diagnostic complet dans ``.detail``).

Aucun import de ``core`` ni de Streamlit (sens de dépendance ``core`` → ``drt`` → ``fits.result``).
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

#: Recherche du pic de Rct restreinte à la fenêtre de τ MESURÉE [1/(2π f_max), 1/(2π f_min)].
#: VALIDATION_REGLAGES.md §5 : sans cette restriction, des bosses hors fenêtre (non mesurées)
#: faisaient retenir le mauvais pic (Rct faux de −47 à −64 % sur les spectres de type Randles).
RCT_PEAKS_IN_MEASURED_WINDOW: bool = True

#: Nombre minimal de fréquences accepté (garde d'entrée).
MIN_POINTS: int = 10


# ─────────────────────────────────────────────────────────────────────────────
# Extraction de Rct (convention Bissessur) — τ en SECONDES (DRT-4)
# ─────────────────────────────────────────────────────────────────────────────
def _local_maxima(gamma: np.ndarray, l: int = 3, threshold: float = 0.0) -> list:
    """Indices des maxima locaux de γ dans une fenêtre glissante de demi-largeur ``l``."""
    n = len(gamma)
    out = []
    for i in range(n):
        if gamma[i] <= threshold:
            continue
        lo, hi = max(0, i - l), min(n, i + l + 1)
        if gamma[i] >= gamma[lo:hi].max():
            out.append(i)
    return out


def measured_tau_window(freq: np.ndarray) -> Tuple[float, float]:
    """Fenêtre de τ couverte par les mesures : [1/(2π·f_max), 1/(2π·f_min)] (s)."""
    freq = np.asarray(freq, dtype=float)
    return float(1.0 / (2 * np.pi * freq.max())), float(1.0 / (2 * np.pi * freq.min()))


def rct_window(tau: np.ndarray, gamma: np.ndarray,
               tau_bounds: Optional[Tuple[float, float]] = None
               ) -> Tuple[Optional[np.ndarray], Optional[int], str, str]:
    """Choisit le pic de transfert de charge et sa fenêtre d'intégration.

    Sélection identique à l'ancien ``fits/drt_fit._extract_rct_peak`` (maxima au-dessus de
    1e-3·max, bords de grille écartés, pic **pénultième**), avec UNE différence
    (constante :data:`RCT_PEAKS_IN_MEASURED_WINDOW`) : si ``tau_bounds`` est fourni, seuls
    les maxima situés DANS la fenêtre mesurée sont candidats. Mesuré
    (drt/VALIDATION_REGLAGES.md §5) : γ(τ) porte de petites bosses (≈ 0,2 % du max) hors
    de la fenêtre — donc non mesurées —, et la bosse basse fréquence devenait le « dernier »
    pic : le pénultième tombait sur la diffusion (Randles : Rct_DRT ≈ 1080 Ω pour
    Rct = 3000 Ω, TOUS réglages confondus) ou sur le 2ᵉ arc (2 RC : 80 Ω au lieu de 50 Ω).

    Séparé de l'intégration pour réutiliser la MÊME fenêtre sur chaque tirage a posteriori.

    Returns:
        ``(mask, peak_idx, source, note)`` ; ``mask`` = points à ±3 en ln τ du pic, ou
        ``None`` si aucun pic (source ``'none'``).
    """
    tau = np.asarray(tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    n = len(gamma)
    if n == 0:
        return None, None, "none", "DRT vide : Rct indisponible."
    ln_tau = np.log(np.maximum(tau, 1e-300))
    margin = max(1, n // 20)
    has_core = n > 2 * margin
    core = slice(margin, n - margin) if has_core else slice(0, n)
    g_core = gamma[core]
    thr = float(g_core.max()) * 1e-3 if g_core.size else 0.0
    offset = margin if has_core else 0
    maxima = [i + offset for i in _local_maxima(g_core, l=max(1, n // 15), threshold=thr)]
    if tau_bounds is not None:
        lo, hi = tau_bounds
        maxima = [i for i in maxima if lo <= tau[i] <= hi]
    if len(maxima) >= 2:
        idx, source, note = maxima[-2], "peak_penultimate", ""
    elif len(maxima) == 1:
        idx, source = maxima[0], "peak_single"
        note = ("DRT à un seul pic : Rct extrait de ce pic unique (pas de pénultième). "
                "Vérifier qu'il s'agit bien de l'arc de transfert de charge.")
    else:
        return None, None, "none", "Aucun pic DRT détecté : extraction par pic impossible."
    mask = np.abs(ln_tau - ln_tau[idx]) <= 3.0
    return mask, idx, source, note


def _integrate(tau: np.ndarray, gamma: np.ndarray, mask: np.ndarray, peak_idx: int) -> np.ndarray:
    """∫ γ dlnτ sur ``mask`` ; ``gamma`` de forme (n,) ou (tirages, n)."""
    ln_tau = np.log(np.maximum(np.asarray(tau, dtype=float), 1e-300))
    g = np.atleast_2d(gamma)
    if mask.sum() >= 2:
        x = ln_tau[mask]
        order = np.argsort(x)
        return np.trapezoid(g[:, mask][:, order], x[order], axis=1)
    return g[:, peak_idx]


# ─────────────────────────────────────────────────────────────────────────────
# Entrée et échec de calcul
# ─────────────────────────────────────────────────────────────────────────────
def _validate_spectrum(spectrum) -> Tuple[np.ndarray, np.ndarray]:
    f = np.asarray(spectrum.f, dtype=float)
    zre = np.asarray(spectrum.Zre, dtype=float)
    zim = np.asarray(spectrum.Zim, dtype=float)
    if not (f.shape == zre.shape == zim.shape) or f.ndim != 1:
        raise ValueError("f, Zre et Zim doivent être des vecteurs 1D de même longueur.")
    if f.size < MIN_POINTS:
        raise ValueError(f"Spectre trop court pour une DRT : {f.size} points < {MIN_POINTS}.")
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(zre)) and np.all(np.isfinite(zim))):
        raise ValueError("Spectre contenant des valeurs non finies (NaN/inf).")
    if np.any(f <= 0):
        raise ValueError("Fréquences ≤ 0 : spectre invalide.")
    if np.unique(f).size != f.size:
        raise ValueError("Fréquences dupliquées : la DRT exige des fréquences distinctes.")
    return f, zre - 1j * zim


class DRTComputationError(RuntimeError):
    """Une exception est survenue PENDANT le calcul DRT (après la validation d'entrée).

    ``str(exc)`` est le message court, destiné à l'utilisateur : étape, classe ET message de la
    cause, et ligne exacte d'où elle a été levée. ``detail`` est le diagnostic complet — contexte
    du spectre, réglages, version de CmdStan, avertissements bibliothèque, traceback complet de
    la cause — destiné au journal : ``core.pipeline`` l'écrit dans ``logs/eis_analyzer.log``
    (le moteur n'importe pas ``core`` et n'a donc pas ce journal). La cause d'origine est
    chaînée (``__cause__``).

    Hérite de ``RuntimeError`` : c'est le contrat de :func:`fit_drt`, que le pipeline intercepte
    pour ne perdre qu'UN spectre et non toute l'analyse.
    """

    def __init__(self, message: str, detail: str) -> None:
        super().__init__(message)
        self.detail = detail


def _short_path(filename: str) -> str:
    parts = os.path.normpath(filename).split(os.sep)
    return "/".join(parts[-2:])
