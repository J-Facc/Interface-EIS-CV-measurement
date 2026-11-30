"""Circuits PRÉDÉFINIS proposés par l'éditeur de circuit, et grandeurs dérivées d'un CPE (v4).

Aucun import Streamlit, aucun fit : des descriptions de circuit (même format que
``fit.circuit`` de la config) et de l'arithmétique sur des paramètres déjà ajustés.

* « Randles (configuration) » : le circuit de ``config/default.yaml`` (``fit.circuit``).
* « CPE du script de référence » : le modèle ``Z_cpe_model`` du script
  « NEW_Spyder_Bayesian_TRULY_COMPLETE_DRT_PFRT », réécrit dans la syntaxe de l'éditeur :

      Z = Re + 1/(jω·Cb + 1/(R'e + (Rct ∥ CPE) + Z_D)),  Z_D = R_D·tanh(√(jωτ_d))/√(jωτ_d)

  (diffusion bornée en SÉRIE avec Rct ∥ CPE — différent du circuit par défaut, où Rct + Z_D est
  en parallèle avec le CPE). Égalité vérifiée à 2·10⁻¹⁶ près (``tests/test_circuit_presets.py``).
  Le paramètre CPE s'appelle ``Qdl`` (``Q`` est le nom de l'élément). Bornes du script ; les
  bornes « auto » du script (Rct, R_D : 5 × étendue de Re(Z), au moins 10⁶ Ω) sont remplacées par
  des bornes fixes larges, et Re est borné comme dans le circuit par défaut. Le fit est celui de
  l'application (Orazem pondéré, multi-départ) et non l'évolution différentielle du script.
"""

from __future__ import annotations

import math
from typing import Optional

PRESET_CONFIG = "Randles (configuration)"
PRESET_CPE_SCRIPT = "CPE du script de référence (diffusion en série)"

CPE_SCRIPT_CIRCUIT = {
    "expression": "Re + parallel(Re_prime + parallel(R(Rct), Q(Qdl, alpha)) + ZD_bounded(R_D, tau_d), C(Cb))",
    "target_param": "Rct",
    "parameters": {
        "Re": {"initial": 100.0, "lower": 0.0, "upper": 1.0e5},
        "Re_prime": {"initial": 50.0, "lower": 1.0, "upper": 1.0e6},
        "Rct": {"initial": 1500.0, "lower": 1.0e2, "upper": 1.0e9},
        "Qdl": {"initial": 5.0e-6, "lower": 1.0e-13, "upper": 1.0e-3},
        "alpha": {"initial": 0.8, "lower": 0.3, "upper": 1.0},
        "R_D": {"initial": 300.0, "lower": 1.0e2, "upper": 1.0e9},
        "tau_d": {"initial": 0.2, "lower": 1.0e-6, "upper": 10.0},
        "Cb": {"initial": 3.0e-9, "lower": 1.0e-13, "upper": 1.0e-6},
    },
}


def presets(config: Optional[dict]) -> dict:
    """{nom: description de circuit} — le circuit de la configuration en premier."""
    cfg = ((config or {}).get("fit") or {}).get("circuit") or {}
    return {PRESET_CONFIG: {"expression": cfg.get("expression"), "target_param": cfg.get("target_param"),
                            "parameters": dict(cfg.get("parameters") or {})},
            PRESET_CPE_SCRIPT: CPE_SCRIPT_CIRCUIT}


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def cpe_derived(params: dict, q_name: str = "Qdl", alpha_name: str = "alpha", rct_name: str = "Rct") -> dict:
    """Grandeurs dérivées d'un CPE en parallèle avec Rct (formules du script de référence).

    * capacité effective de Hsu-Mansfeld : C = Q^(1/α)·Rct^((1−α)/α) ;
    * capacité effective de Brug : C = Q^(1/α)·(1/Rs + 1/Rct)^((α−1)/α), Rs = Re + R'e (ou Re) ;
    * fréquence caractéristique f = 1/(2π (Q·Rct)^(1/α)).

    Retourne {} si le circuit n'a pas ces paramètres ; NaN pour une grandeur non calculable.
    """
    if not all(k in params for k in (q_name, alpha_name, rct_name)):
        return {}
    Q, a, Rct = _f(params[q_name]), _f(params[alpha_name]), _f(params[rct_name])
    Rs = _f(params.get("Re", float("nan")))
    if "Re_prime" in params:
        Rs = Rs + _f(params["Re_prime"])
    nan = float("nan")
    ok = Q > 0 and Rct > 0 and 0 < a <= 1 and all(map(math.isfinite, (Q, a, Rct)))
    if not ok:
        return {"C_eff_HsuMansfeld_F": nan, "C_eff_Brug_F": nan, "f_char_Hz": nan}
    hm = Q ** (1 / a) * Rct ** ((1 - a) / a)
    brug = Q ** (1 / a) * (1 / Rs + 1 / Rct) ** ((a - 1) / a) if math.isfinite(Rs) and Rs > 0 else nan
    f_char = 1.0 / (2 * math.pi * (Q * Rct) ** (1 / a))
    return {"C_eff_HsuMansfeld_F": hm, "C_eff_Brug_F": brug, "f_char_Hz": f_char}
