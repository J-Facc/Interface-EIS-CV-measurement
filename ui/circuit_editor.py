"""Saisie du circuit équivalent (Randles par défaut, modifiable) : expression, guess/bornes, cible."""

from __future__ import annotations

import math
import zlib

import pandas as pd
import streamlit as st

from circuit import CircuitError, parse_circuit
from core.analysis import circuit_from_dict
from core.circuit_presets import PRESET_CONFIG, presets
from core.pipeline import InvalidAnalysisInput


def _num_or_none(v):
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


def circuit_editor(config: dict):
    """Retourne la description du circuit (``CircuitFit.to_dict()``) ou None si la saisie est invalide."""
    c = config["fit"]["circuit"]
    choices = presets(config)

    def _apply_preset():
        chosen = choices[st.session_state["an_circuit_preset"]]
        st.session_state["an_circuit_expr"] = chosen["expression"]
        st.session_state["an_circuit_preset_desc"] = chosen

    st.selectbox("Circuit prédéfini", list(choices), key="an_circuit_preset", on_change=_apply_preset,
                 help="Remplit l'expression, les guess et les bornes ; tout reste modifiable. « CPE du script "
                      "de référence » : diffusion en série avec Rct ∥ CPE (grandeurs dérivées C_eff et "
                      "f caractéristique ajoutées au tableau des résultats).")
    preset = st.session_state.get("an_circuit_preset_desc") or choices[PRESET_CONFIG]
    if st.session_state.get("an_circuit_expr", c["expression"]) == preset["expression"]:
        c = {**c, "parameters": preset["parameters"], "target_param": preset["target_param"]}
    expr = st.text_area("Circuit équivalent (syntaxe : docs/CIRCUIT_UTILISATEUR.md)", value=c["expression"],
                        key="an_circuit_expr", height=80,
                        help="Défaut : Randles d'Orazem Re + [R'e + (Rct + Z_D) ∥ CPE(Qdl, α)] ∥ Cb. "
                             "`+` = série, parallel(a, b, …) = parallèle.")
    try:
        _z, names = parse_circuit(expr)
    except CircuitError as exc:
        st.error(f"Circuit invalide : {exc}")
        return None
    params_cfg = c.get("parameters") or {}
    table = pd.DataFrame([{"paramètre": n, "initial": (params_cfg.get(n) or {}).get("initial"),
                           "borne basse": (params_cfg.get(n) or {}).get("lower"),
                           "borne haute": (params_cfg.get(n) or {}).get("upper")} for n in names])
    st.caption("Guess de départ et bornes (case vide = non borné). Le fit part de ce guess puis de "
               "perturbations (±0,5 décade).")
    # Clé liée à l'expression : deux circuits aux mêmes paramètres (Randles, CPE du script) ne
    # partagent pas la table éditée, qui reprend les guess et bornes du circuit choisi.
    edited = st.data_editor(table, key=f"an_circuit_params_{zlib.crc32(expr.encode('utf-8'))}_{'_'.join(names)}",
                            disabled=["paramètre"],
                            hide_index=True, width="stretch")
    default_target = c.get("target_param")
    target = st.selectbox("Paramètre cible (Rct du fit)", names,
                          index=names.index(default_target) if default_target in names else 0,
                          key="an_circuit_target")
    params = {}
    for _i, row in edited.iterrows():
        lo, hi = _num_or_none(row["borne basse"]), _num_or_none(row["borne haute"])
        params[row["paramètre"]] = {"initial": _num_or_none(row["initial"]), "lower": lo, "upper": hi}
    desc = {"expression": expr, "target_param": target, "parameters": params}
    try:
        return circuit_from_dict(desc, config).to_dict()
    except InvalidAnalysisInput as exc:
        st.error(str(exc))
        return None
