# -*- coding: utf-8 -*-
"""fits/voigt.py — circuit de Voigt (RC en série) à constantes de temps FIXÉES.

    Ẑ(ω) = R∞ + jωL + Σ_j R_j / (1 + jωτ_j)

Les τ_j sont imposés (typiquement les positions des pics de la DRT) : le modèle est LINÉAIRE en
(R∞, L, R_j), d'où des moindres carrés linéaires BORNÉS (R∞ ≥ 0, R_j ≥ 0, L libre), sans départ
ni itération non linéaire. Reprise de ``fit_voigt`` du script de référence
« NEW_Spyder_Bayesian_TRULY_COMPLETE_DRT_PFRT » :

* pondération « modulus » 1/|Z(ω_i)| des parties réelle et imaginaire empilées (comme Lin-KK,
  ``fits/kk_validation.py``) ;
* colonnes NORMALISÉES avant la résolution (ω·L couvre de nombreuses décades : sans cela le
  problème est très mal conditionné), puis coefficients remis à l'échelle ;
* ``scipy.optimize.lsq_linear(method='bvls')``.

Aucune dépendance interne (numpy, scipy).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import lsq_linear


class VoigtFit(NamedTuple):
    """Résultat de :func:`fit_voigt` (convention physique : Im(Z) < 0 pour un RC).

    Attributes:
        R_inf: résistance série haute fréquence (Ω), ≥ 0.
        L: inductance série (H), de signe libre.
        R: résistances des branches RC (Ω), ≥ 0, dans l'ordre de ``tau``.
        tau: constantes de temps imposées (s).
        Z_fit: impédance du circuit ajusté, complexe.
        rms_rel: erreur relative RMS √mean(|Z − Ẑ|²/|Z|²).
    """

    R_inf: float
    L: float
    R: np.ndarray
    tau: np.ndarray
    Z_fit: np.ndarray
    rms_rel: float

    @property
    def C(self) -> np.ndarray:
        """C_j = τ_j / R_j (F) ; NaN pour une branche inutilisée.

        Inutilisée = R_j ≤ 1e-9 × Σ R (le solveur rend ~1e-15 Ω, pas un 0 exact : τ/R
        donnerait alors une capacité absurde de 10⁸ F au lieu de « pas de branche »).
        """
        used = self.R > 1e-9 * max(float(np.sum(np.abs(self.R))), np.finfo(float).tiny)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(used, self.tau / np.where(used, self.R, 1.0), np.nan)


def fit_voigt(freq, Z, tau) -> VoigtFit:
    """Ajuste R∞, L et les R_j d'un circuit de Voigt à τ_j fixés.

    Args:
        freq: fréquences (Hz), > 0, ordre quelconque.
        Z: impédance complexe, convention PHYSIQUE (Im(Z) < 0 pour un RC), même ordre.
        tau: constantes de temps imposées (s), > 0 ; peut être vide (R∞ + jωL seuls).

    Raises:
        ValueError: entrées invalides.
    """
    freq = np.asarray(freq, dtype=float)
    Z = np.asarray(Z, dtype=complex)
    tau = np.atleast_1d(np.asarray(tau, dtype=float))
    if freq.ndim != 1 or freq.shape != Z.shape or freq.size < 3:
        raise ValueError("fit_voigt : f et Z doivent être des vecteurs 1D appariés d'au moins 3 points.")
    if np.any(~np.isfinite(freq)) or np.any(freq <= 0) or np.any(~np.isfinite(Z)) or np.any(np.abs(Z) == 0):
        raise ValueError("fit_voigt : fréquences > 0 et |Z| fini non nul requis.")
    if np.any(~np.isfinite(tau)) or np.any(tau <= 0):
        raise ValueError("fit_voigt : les τ imposés doivent être finis et > 0.")
    w = 2.0 * np.pi * freq
    weight = 1.0 / np.abs(Z)
    cols = [np.ones_like(w, dtype=complex), 1j * w] + [1.0 / (1.0 + 1j * w * t) for t in tau]
    A = np.column_stack(cols)
    Aw = np.vstack([A.real * weight[:, None], A.imag * weight[:, None]])
    b = np.concatenate([Z.real * weight, Z.imag * weight])
    scale = np.linalg.norm(Aw, axis=0)
    scale[scale == 0] = 1.0
    lb = np.zeros(A.shape[1])
    lb[1] = -np.inf                                  # L peut être négative
    ub = np.full(A.shape[1], np.inf)
    res = lsq_linear(Aw / scale, b, bounds=(lb, ub), method="bvls", lsmr_tol="auto", max_iter=None)
    p = res.x / scale
    Z_fit = A @ p
    rms = float(np.sqrt(np.mean(np.abs(Z - Z_fit) ** 2 / np.abs(Z) ** 2)))
    return VoigtFit(R_inf=float(p[0]), L=float(p[1]), R=np.asarray(p[2:], dtype=float), tau=tau,
                    Z_fit=Z_fit, rms_rel=rms)


def voigt_impedance(freq, R_inf: float, L: float, R, tau) -> np.ndarray:
    """Impédance R∞ + jωL + Σ R_j/(1 + jωτ_j) (convention physique) — reconstruction d'un fit
    enregistré (``fit_voigt``), sans réajustement."""
    w = 2.0 * np.pi * np.asarray(freq, dtype=float)
    Z = np.full(w.shape, float(R_inf), dtype=complex) + 1j * w * float(L)
    for r, t in zip(np.atleast_1d(np.asarray(R, dtype=float)), np.atleast_1d(np.asarray(tau, dtype=float))):
        if np.isfinite(r) and np.isfinite(t):
            Z = Z + r / (1.0 + 1j * w * t)
    return Z
