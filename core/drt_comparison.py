"""Comparaison des DRT de toutes les étapes d'une électrode, et vues du suivi des familles (v4).

Préparation PURE de données (aucun import Streamlit ni Plotly, aucun recalcul de DRT ni de fit) :

* :func:`comparison_view` — script de référence « DRT_COMPARISON_ALL_STEPS » : superposition
  normalisée (γ/R_pol, aire unité, ou γ/max), superposition absolue (première courbe — l'électrode
  nue, souvent bien plus petite — sur son propre axe), différence à une étape de référence (probe
  par défaut, ΔR_pol), carte (une ligne par étape, couleur = γ normalisée, processus du dual fit
  ou pics marqués), tableau récapitulatif ;
* :func:`dispersion_view`, :func:`family_steps_view`, :func:`decomposition_all_view` — script
  « DRT_DUAL_FIT_BATCH_TAU_DISPERSION » : dispersion des τ par étape avec la bande de chaque
  processus colorée par famille, R et τ de chaque famille selon l'étape, décomposition de toutes
  les étapes.

Chaque vue porte ``columns`` pour le CSV (``core.drt_views.csv_bytes``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from core.drt_optional import DUAL_FIT, OptionalSettings, dual_process_gammas, dual_process_rows
from core.experiment import format_concentration, step_sort_key
from core.process_families import FamilyTracking, family_stats

NORMALIZE_AREA = "area"
NORMALIZE_MAX = "max"
#: Bande d'un processus (dispersion) : là où il domine γ et dépasse cette fraction de son maximum.
BAND_FRAC = 0.05
#: Demi-largeur minimale de la bande (décades) : un processus quasi idéal reste visible.
BAND_MIN_HALF_DEC = 0.08


def step_label(g) -> str:
    if g.step in ("bare", "probe"):
        return g.step.capitalize()
    return f"{g.step} — {format_concentration(g.concentration)}" if g.concentration is not None else g.step


def _electrode_groups(results, channel_id: int, electrode: int) -> list:
    return sorted((g for g in results.eis.groups.values() if g.channel_id == channel_id and g.electrode == electrode),
                  key=lambda g: step_sort_key(g.step))


def _curve(sp):
    tau = np.asarray(sp.drt.tau, dtype=float)
    o = np.argsort(tau)
    t, g = tau[o], np.asarray(sp.drt.gamma, dtype=float)[o]
    return t, g, float(np.trapezoid(np.clip(g, 0, None), np.log(t)))


def _interp(t, g, grid):
    return np.interp(np.log(grid), np.log(t), g, left=np.nan, right=np.nan)


def comparison_view(results, channel_id: int, electrode: int, *, normalize: str = NORMALIZE_AREA,
                    tau_range: Optional[tuple] = None, reference_step: Optional[str] = "probe",
                    tracking: Optional[FamilyTracking] = None, n_grid: int = 800) -> Optional[dict]:
    """DRT des spectres MOYENS de toutes les étapes d'une électrode, sur une grille τ commune."""
    eis = results.eis
    curves = []
    for g in _electrode_groups(results, channel_id, electrode):
        sp = eis.spectra.get(g.mean_key) if g.mean_key else None
        if sp is None or sp.drt is None or sp.drt.tau is None:
            continue
        t, gam, rpol = _curve(sp)
        curves.append({"step": g.step, "label": step_label(g), "key": sp.key, "tau": t, "gamma": gam, "R_pol": rpol,
                       "gamma_max": float(np.max(gam)), "tau_at_max": float(t[int(np.argmax(gam))]), "sp": sp})
    if not curves:
        return None
    lo = max(float(c["tau"].min()) for c in curves) if tau_range is None else float(tau_range[0])
    hi = min(float(c["tau"].max()) for c in curves) if tau_range is None else float(tau_range[1])
    if not (0 < lo < hi):
        return None
    grid = np.logspace(np.log10(lo), np.log10(hi), n_grid)
    norm_label = "γ / R_pol" if normalize == NORMALIZE_AREA else "γ / γ_max"
    for c in curves:
        c["on_grid"] = _interp(c["tau"], c["gamma"], grid)
        div = c["R_pol"] if normalize == NORMALIZE_AREA else c["gamma_max"]
        c["normalized"] = c["on_grid"] / div if div > 0 else np.full(grid.size, np.nan)
    # Différence à la référence (étapes APRÈS la référence)
    ref = next((c for c in curves if c["step"] == reference_step), None) if reference_step else None
    diffs = []
    if ref is not None:
        after = curves[curves.index(ref) + 1:]
        diffs = [{"label": c["label"], "delta": c["on_grid"] - ref["on_grid"], "dR_pol": c["R_pol"] - ref["R_pol"]}
                 for c in after]
    # Marqueurs de la carte : processus du dual fit (famille) sinon pics de la table
    markers = []
    for i, c in enumerate(curves):
        sp = c["sp"]
        dual = sp.drt.extras.get(DUAL_FIT)
        if dual:
            for r in dual_process_rows(dual):
                fam = None
                if tracking is not None:
                    e = next((e for e in tracking.entries if e.spectrum_key == sp.key and e.process == r["Process"]), None)
                    fam = e.family if e is not None else None
                markers.append({"row": i, "tau": r["tau0_s"], "family": fam, "kind": "dual_fit",
                                "text": f"{r['R_Ohm']:.3g} Ω"})
        elif sp.drt.peaks is not None:
            markers += [{"row": i, "tau": r["tau_peak_s"], "family": None, "kind": "peak", "text": ""}
                        for r in sp.drt.peaks.rows]
    summary = []
    for c in curves:
        sp = c["sp"]
        peaks = sp.drt.peaks
        dual = sp.drt.extras.get(DUAL_FIT)
        summary.append({"Étape": c["label"], "R_pol_Ohm": c["R_pol"], "gamma_max_Ohm": c["gamma_max"],
                        "tau_at_gamma_max_s": c["tau_at_max"],
                        "Pics τ (s)": ", ".join(f"{r['tau_peak_s']:.3e}" for r in peaks.rows) if peaks else "",
                        "Dual fit τ0 (s)": ", ".join(f"{r['tau0_s']:.3e}" for r in dual_process_rows(dual))
                        if dual else ""})
    cols = {"tau_s": grid}
    for c in curves:
        cols[f"gamma_{c['step']}_Ohm"] = c["on_grid"]
        cols[f"norm_{c['step']}"] = c["normalized"]
    for d in diffs:
        cols[f"delta_{d['label']}_Ohm".replace(" ", "")] = d["delta"]
    for c in curves:
        c.pop("sp")
    return {"label": f"C{channel_id}_E{electrode}", "grid": grid, "curves": curves, "normalize": normalize,
            "norm_label": norm_label, "reference": None if ref is None else ref["label"], "diffs": diffs,
            "markers": markers, "summary": summary, "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# Suivi des familles
# ─────────────────────────────────────────────────────────────────────────────

def _band(tau, g, others, tau0) -> tuple:
    """Plage contiguë autour du maximum où le processus domine γ et dépasse BAND_FRAC de son maximum."""
    top = np.max(others, axis=0) if len(others) else np.zeros_like(g)
    ok = (g >= BAND_FRAC * g.max()) & (g >= top)
    k = int(np.argmax(g))
    i = j = k
    while i > 0 and ok[i - 1]:
        i -= 1
    while j < len(g) - 1 and ok[j + 1]:
        j += 1
    return min(float(tau[i]), tau0 * 10 ** -BAND_MIN_HALF_DEC), max(float(tau[j]), tau0 * 10 ** BAND_MIN_HALF_DEC)


def dispersion_view(results, tracking: FamilyTracking, channel_id: int, electrode: int,
                    opt: OptionalSettings = OptionalSettings()) -> Optional[dict]:
    """Une ligne par étape : chaque processus du spectre moyen (τ0) et sa bande, colorés par famille."""
    eis = results.eis
    rows, cols = [], {"Étape": [], "Processus": [], "tau0_s": [], "bande_min_s": [], "bande_max_s": [],
                      "R_Ohm": [], "Famille": []}
    for g in _electrode_groups(results, channel_id, electrode):
        sp = eis.spectra.get(g.mean_key) if g.mean_key else None
        dual = sp.drt.extras.get(DUAL_FIT) if sp is not None and sp.drt is not None else None
        procs = []
        if dual:
            tau = np.asarray(dual["tau"], dtype=float)
            prs, gs = dual_process_rows(dual, opt), dual_process_gammas(dual, opt)
            shown = [(r, np.asarray(gm, dtype=float)) for r, gm in zip(prs, gs) if gm is not None and (
                r["inside_measured_range"] or not tracking.settings.exclude_out_of_range)]
            for r, gm in shown:
                lo, hi = _band(tau, gm, [o for rr, o in shown if rr is not r], r["tau0_s"])
                e = next((e for e in tracking.entries if e.spectrum_key == sp.key and e.process == r["Process"]), None)
                fam = tracking.family(e.family) if e is not None else None
                procs.append({"process": r["Process"], "tau0": r["tau0_s"], "lo": lo, "hi": hi, "R": r["R_Ohm"],
                              "family": fam.index if fam else None, "family_name": fam.name if fam else "—"})
                for k, v in (("Étape", step_label(g)), ("Processus", r["Process"]), ("tau0_s", r["tau0_s"]),
                             ("bande_min_s", lo), ("bande_max_s", hi), ("R_Ohm", r["R_Ohm"]),
                             ("Famille", fam.name if fam else "—")):
                    cols[k].append(v)
        rows.append({"label": step_label(g), "has_dual": bool(dual), "processes": procs})
    if not any(r["has_dual"] for r in rows):
        return None
    return {"label": f"C{channel_id}_E{electrode}", "rows": rows, "families": tracking.families, "columns": cols}


def family_steps_view(results, tracking: FamilyTracking, channel_id: int, electrode: int) -> Optional[dict]:
    """R et τ0 de chaque famille selon l'étape : moyenne ± écart-type des réplicats (≥ 2 réplicats),
    sinon la valeur du spectre moyen (sans barre)."""
    stats = family_stats(tracking, results, channel_id, electrode)
    if not stats:
        return None
    steps = []
    for g in _electrode_groups(results, channel_id, electrode):
        if g.step not in [s for s, _l in steps]:
            steps.append((g.step, step_label(g)))
    series = []
    for f in tracking.families:
        mine = {r["Étape"]: r for r in stats if r["Famille"] == f.name}
        R, Rsd, T, Tsd = [], [], [], []
        for step, _lab in steps:
            r = mine.get(step)
            if r is None:
                R.append(np.nan), Rsd.append(np.nan), T.append(np.nan), Tsd.append(np.nan)
                continue
            rep = r["n_réplicats"] >= 2
            R.append(r["R_réplicats_Ohm"] if rep else r["R_moyenne_Ohm"])
            Rsd.append(r["R_réplicats_sd_Ohm"] if rep else np.nan)
            T.append(r["tau0_réplicats_s"] if rep else r["tau0_moyenne_s"])
            Tsd.append(r["tau0_réplicats_sd_dec"] if rep else np.nan)
        if np.any(np.isfinite(R)):
            series.append({"family": f.index, "name": f.name, "R": np.array(R, float), "R_sd": np.array(Rsd, float),
                           "tau": np.array(T, float), "tau_sd_dec": np.array(Tsd, float)})
    cols = {"Étape": [lab for _s, lab in steps]}
    for s in series:
        cols.update({f"R_{s['name']}_Ohm": s["R"], f"R_sd_{s['name']}_Ohm": s["R_sd"],
                     f"tau0_{s['name']}_s": s["tau"], f"tau0_sd_{s['name']}_dec": s["tau_sd_dec"]})
    return {"label": f"C{channel_id}_E{electrode}", "steps": [lab for _s, lab in steps], "series": series,
            "columns": cols}


def decomposition_all_view(results, tracking: FamilyTracking, channel_id: int, electrode: int,
                           opt: OptionalSettings = OptionalSettings()) -> Optional[dict]:
    """Décomposition du dual fit de chaque étape (spectre moyen), processus colorés par famille."""
    eis = results.eis
    panels, cols = [], {}
    for g in _electrode_groups(results, channel_id, electrode):
        sp = eis.spectra.get(g.mean_key) if g.mean_key else None
        dual = sp.drt.extras.get(DUAL_FIT) if sp is not None and sp.drt is not None else None
        if not dual:
            continue
        tau = np.asarray(dual["tau"], dtype=float)
        t, gam, _r = _curve(sp)
        drt = _interp(t, gam, tau)
        procs = []
        for r, gm in zip(dual_process_rows(dual, opt), dual_process_gammas(dual, opt)):
            if gm is None:
                continue
            e = next((e for e in tracking.entries if e.spectrum_key == sp.key and e.process == r["Process"]), None)
            procs.append({"gamma": np.asarray(gm, float), "family": e.family if e is not None else None,
                          "label": f"P{r['Process']} τ0 = {r['tau0_s']:.2g} s"})
        panels.append({"label": step_label(g), "tau": tau, "drt": drt, "processes": procs, "best_q": dual.get("best_q"),
                       "ylim": 1.6 * np.nanmax(drt) if np.any(np.isfinite(drt)) else None})
        cols[f"tau_{g.step}_s"] = tau
        cols[f"gamma_DRT_{g.step}_Ohm"] = drt
        for k, p in enumerate(procs, start=1):
            cols[f"gamma_{g.step}_P{k}_F{p['family']}_Ohm"] = p["gamma"]
    if not panels:
        return None
    return {"label": f"C{channel_id}_E{electrode}", "panels": panels, "columns": cols}
