"""Données des figures de l'onglet DRT (v4) — préparation PURE, aucun import Streamlit ni Plotly.

``plotting/drt_plots.py`` reçoit ces vues et ne calcule rien ; l'interface en tire aussi le CSV
« Télécharger les données » de chaque figure (:func:`csv_bytes`), équivalent des ``*_data.txt``
des scripts de référence. Tout est lu dans les enregistrements (``core.results``) : aucune DRT,
aucun fit n'est refait ici — seulement de l'arithmétique (tri, interpolation en ln τ, moyennes,
impédance d'un circuit de Voigt à paramètres ENREGISTRÉS).

Chaque vue est un dict : les tableaux du tracé, quelques métadonnées, et ``columns`` (dict
ordonné {nom de colonne: valeurs}) pour le CSV. Une vue impossible (DRT absente, calcul
optionnel non lancé) vaut ``None``.
"""

from __future__ import annotations

import io
from typing import Optional

import numpy as np

from core.drt_optional import DUAL_FIT, PFRT, OptionalSettings, dual_process_gammas, dual_process_rows
from core.drt_peaks import peak_reproducibility
from fits.voigt import voigt_impedance

#: Plafond de l'axe γ de la décomposition du dual fit, en multiple de max γ (script de référence) :
#: un processus quasi RC idéal a un pic très étroit et très haut qui écraserait le reste.
DUAL_YLIM_FACTOR = 1.6


def csv_bytes(columns: dict) -> bytes:
    """CSV (séparateur « , », point décimal, nombres en ``repr``) ; colonnes de longueurs inégales
    complétées par des cellules vides."""
    names = list(columns)
    cols = [list(np.atleast_1d(np.asarray(columns[n], dtype=object))) for n in names]
    n = max((len(c) for c in cols), default=0)
    buf = io.StringIO()
    buf.write(",".join(names) + "\n")

    def cell(v):
        if v is None:
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else repr(float(v))
        return str(v).replace(",", ";")
    for i in range(n):
        buf.write(",".join(cell(c[i]) if i < len(c) else "" for c in cols) + "\n")
    return buf.getvalue().encode("utf-8")


def _sorted(tau, *arrays):
    tau = np.asarray(tau, dtype=float)
    order = np.argsort(tau)
    return (tau[order],) + tuple(None if a is None else np.asarray(a, dtype=float)[order] for a in arrays)


def measured_window(f) -> tuple:
    f = np.asarray(f, dtype=float)
    return float(1.0 / (2 * np.pi * f.max())), float(1.0 / (2 * np.pi * f.min()))


# ─────────────────────────────────────────────────────────────────────────────
# 1. DRT avec bande de crédibilité et fenêtre mesurée
# ─────────────────────────────────────────────────────────────────────────────

def drt_view(sp) -> Optional[dict]:
    """γ(τ) du spectre ``sp`` (SpectrumRecord), bande 95 %, fenêtre mesurée."""
    d = sp.drt
    if d is None or d.tau is None or d.gamma is None:
        return None
    tau, g, lo, hi = _sorted(d.tau, d.gamma, d.gamma_lo, d.gamma_hi)
    cols = {"tau_s": tau, "gamma_Ohm": g}
    if lo is not None:
        cols.update(gamma_lo95_Ohm=lo, gamma_hi95_Ohm=hi)
    return {"label": sp.key, "tau": tau, "gamma": g, "gamma_lo": lo, "gamma_hi": hi,
            "window": measured_window(sp.f), "mode": d.mode, "engine": d.engine, "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# 2. Pics : aires d'intégration
# ─────────────────────────────────────────────────────────────────────────────

def peaks_view(sp) -> Optional[dict]:
    """γ(τ) et, par pic, sa plage d'intégration (indices dans la grille TRIÉE), son τ et son R."""
    d = sp.drt
    if d is None or d.tau is None:
        return None
    table = d.peaks
    if table is None:
        return None
    raw_tau = np.asarray(d.tau, dtype=float)
    order = np.argsort(raw_tau)
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    tau, g = raw_tau[order], np.asarray(d.gamma, dtype=float)[order]
    peaks, cols = [], {"tau_s": tau, "gamma_Ohm": g}
    for row, (ip, il, ir) in zip(table.rows, table.bounds_idx):
        a, b = sorted((int(rank[il]), int(rank[ir])))
        peaks.append({"label": row.get("Label") or f"Pic {row['Peak']}", "tau_peak": row["tau_peak_s"],
                      "gamma_peak": row["gamma_peak_Ohm"], "R": row["R_peak_Ohm"], "i0": a, "i1": b,
                      "inside": row.get("inside_measured_range")})
        area = np.zeros_like(g)
        area[a:b + 1] = np.clip(g[a:b + 1], 0, None)
        cols[f"area_peak{row['Peak']}_Ohm"] = area
    return {"label": sp.key, "tau": tau, "gamma": g, "peaks": peaks, "window": measured_window(sp.f),
            "method": table.method, "R_pol": table.R_pol, "R_outside": table.R_pol_outside_peaks, "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# 3. PFRT
# ─────────────────────────────────────────────────────────────────────────────

def pfrt_view(sp, normalized: bool = False) -> Optional[dict]:
    """DRT (axe gauche) et PFRT (axe droit), ensemble des DRT, poids relatifs — ou None si absent.

    DRT tracée : celle de la DRT principale si elle vient de hybrid-drt (même ajustement que le
    PFRT, avec sa bande 95 %), sinon la DRT de base recalculée par le PFRT (sans bande).
    """
    d = sp.drt
    p = None if d is None else d.extras.get(PFRT)
    if not p:
        return None
    tau = np.asarray(p["tau"], dtype=float)
    same = d.engine == "hybdrt" and d.tau is not None and np.asarray(d.tau).shape == tau.shape \
        and np.allclose(np.sort(np.asarray(d.tau, dtype=float)), tau)
    if same:
        _t, g, lo, hi = _sorted(d.tau, d.gamma, d.gamma_lo, d.gamma_hi)
    else:
        g, lo, hi = np.asarray(p["gamma_base"], dtype=float), None, None
    curve = np.asarray(p["curve_norm"] if normalized else p["curve_abs"], dtype=float)
    fac = np.asarray(p["factors"], dtype=float)
    w = np.asarray(p["weights_rel"], dtype=float)
    tau_e = np.asarray(p.get("tau_ensemble") or p["tau"], dtype=float)
    ens = np.asarray(p["ensemble"], dtype=float)
    cols = {"tau_s": tau, "gamma_Ohm": g, ("PFRT_rel" if normalized else "PFRT_prob"): curve}
    if lo is not None:
        cols.update(gamma_lo95_Ohm=lo, gamma_hi95_Ohm=hi)
    cols["tau_ensemble_s"] = tau_e
    for k, (f, gk) in enumerate(zip(fac, ens)):
        cols[f"gamma_factor{f:.3g}_w{w[k]:.3g}_Ohm"] = gk
    return {"label": sp.key, "tau": tau, "gamma": g, "gamma_lo": lo, "gamma_hi": hi, "curve": curve,
            "normalized": bool(normalized), "tau_ensemble": tau_e, "ensemble": ens, "factors": fac,
            "weights_rel": w, "window": measured_window(sp.f), "same_fit": bool(same), "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# 4. Dual fit
# ─────────────────────────────────────────────────────────────────────────────

def dual_view(sp, settings: OptionalSettings = OptionalSettings()) -> Optional[dict]:
    """Facteurs de Bayes vs Q (trois critères) et décomposition du meilleur modèle — ou None."""
    d = sp.drt
    dual = None if d is None else d.extras.get(DUAL_FIT)
    if not dual:
        return None
    cands = sorted(dual.get("candidates") or [], key=lambda r: r.get("num_peaks", 0))
    q = np.array([r.get("num_peaks", np.nan) for r in cands], dtype=float)
    bayes = {c: np.array([np.nan if r.get(f"B_{c}") is None else r[f"B_{c}"] for r in cands], dtype=float)
             for c in ("bic", "lml", "lml-bic")}
    tau = np.asarray(dual.get("tau") or [], dtype=float)
    rows = dual_process_rows(dual, settings)
    gammas = [np.asarray(g, dtype=float) if g is not None else None for g in dual_process_gammas(dual, settings)]
    total = None if dual.get("total_gamma") is None else np.asarray(dual["total_gamma"], dtype=float)
    drt = None
    if d.tau is not None and tau.size:
        t_d, g_d = _sorted(d.tau, d.gamma)
        drt = np.interp(np.log(tau), np.log(t_d), g_d, left=np.nan, right=np.nan)
    ref = np.nanmax(drt) if drt is not None and np.any(np.isfinite(drt)) else (
        np.nanmax(total) if total is not None else np.nan)
    ylim = DUAL_YLIM_FACTOR * ref if np.isfinite(ref) and ref > 0 else None
    cut = [r["Process"] for r, g in zip(rows, gammas) if ylim is not None and g is not None and np.max(g) > ylim]
    cols = {"tau_s": tau}
    if drt is not None:
        cols["gamma_DRT_Ohm"] = drt
    if total is not None:
        cols["gamma_total_dual_Ohm"] = total
    for r, g in zip(rows, gammas):
        if g is not None:
            cols[f"gamma_process{r['Process']}_{r['element']}_Ohm"] = g
    cols.update({"Q": q, **{f"B_{c}": v for c, v in bayes.items()}})
    return {"label": sp.key, "q": q, "bayes": bayes, "criterion": dual.get("criterion", "bic"),
            "best_q": dual.get("best_q"), "tau": tau, "drt": drt, "total": total, "processes": rows,
            "process_gammas": gammas, "ylim": ylim, "cut": cut, "window": measured_window(sp.f), "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# 5. Ajustements : Nyquist et résidus de chaque modèle
# ─────────────────────────────────────────────────────────────────────────────

def fits_view(sp) -> dict:
    """Données, reconstruction DRT, circuit RC (Voigt aux pics), circuit ajusté ; résidus relatifs.

    Résidus = (Z − Ẑ)/|Z| en %, partie réelle, imaginaire (convention −Im(Z) de l'app) et module.
    """
    f = np.asarray(sp.f, dtype=float)
    Z = np.asarray(sp.Zre, dtype=float) - 1j * np.asarray(sp.Zim, dtype=float)
    models = {}
    if sp.drt is not None and sp.drt.Zfit_re is not None:
        models["Reconstruction DRT"] = np.asarray(sp.drt.Zfit_re, float) - 1j * np.asarray(sp.drt.Zfit_im, float)
    table = sp.drt.peaks if sp.drt is not None else None
    if table is not None and table.voigt is not None and table.rows:
        models["Circuit RC (τ aux pics)"] = voigt_impedance(
            f, table.voigt["R_inf_Ohm"], table.voigt["L_H"], table.column("R_fit_Ohm"), table.column("tau_peak_s"))
    if sp.fit is not None and sp.fit.Zfit_re is not None:
        models["Circuit ajusté"] = np.asarray(sp.fit.Zfit_re, float) - 1j * np.asarray(sp.fit.Zfit_im, float)
    absz = np.abs(Z)
    residuals = {}
    cols = {"f_Hz": f, "Zre_Ohm": Z.real, "minus_Zim_Ohm": -Z.imag}
    for name, Zm in models.items():
        r = Z - Zm
        residuals[name] = {"re_pct": 100 * r.real / absz, "im_pct": -100 * r.imag / absz,
                           "mod_pct": 100 * (absz - np.abs(Zm)) / absz,
                           "rms_pct": float(100 * np.sqrt(np.mean(np.abs(r) ** 2 / absz ** 2)))}
        tag = {"Reconstruction DRT": "DRT", "Circuit RC (τ aux pics)": "RC", "Circuit ajusté": "circuit"}[name]
        cols.update({f"Zre_{tag}_Ohm": Zm.real, f"minus_Zim_{tag}_Ohm": -Zm.imag,
                     f"res_re_{tag}_pct": residuals[name]["re_pct"], f"res_im_{tag}_pct": residuals[name]["im_pct"],
                     f"res_mod_{tag}_pct": residuals[name]["mod_pct"]})
    return {"label": sp.key, "f": f, "Z": Z, "models": models, "residuals": residuals, "columns": cols}


# ─────────────────────────────────────────────────────────────────────────────
# 6. Validité KK
# ─────────────────────────────────────────────────────────────────────────────

def kk_view(sp) -> Optional[dict]:
    d = sp.kk_details or {}
    if d.get("res_re_pct") is None:
        return None
    f = np.asarray(sp.f, dtype=float)
    re, im = np.asarray(d["res_re_pct"], dtype=float), np.asarray(d["res_im_pct"], dtype=float)
    verdict = {True: "verdict : conforme", False: "verdict : NON conforme"}.get(sp.kk_conform, "verdict : —")
    return {"label": sp.key, "f": f, "res_re_pct": re, "res_im_pct": im, "M": d.get("M"), "mu": d.get("mu"),
            "rms_pct": d.get("rms_pct"), "max_pct": d.get("max_pct"), "verdict": verdict,
            "columns": {"f_Hz": f, "res_re_pct": re, "res_im_pct": im}}


# ─────────────────────────────────────────────────────────────────────────────
# 7. Réplicats d'un groupe
# ─────────────────────────────────────────────────────────────────────────────

def replicates_view(results, gkey: str, match_tol_dec: float = 0.30) -> Optional[dict]:
    """DRT de chaque réplicat, leur moyenne ± écart-type (ddof = 1) sur la grille τ du spectre
    moyen (interpolation en ln τ, hors de leur grille : NaN), DRT du spectre moyen, Nyquist de
    chacun, reproductibilité des pics."""
    eis = results.eis
    g = eis.groups.get(gkey)
    if g is None:
        return None
    reps = [eis.spectra[k] for k in g.replicate_keys if k in eis.spectra]
    mean = eis.spectra.get(g.mean_key) if g.mean_key else None
    base = mean if mean is not None and mean.drt is not None else next((r for r in reps if r.drt is not None), None)
    if base is None:
        return None
    tau, g_mean_sp = _sorted(base.drt.tau, base.drt.gamma)
    curves = []
    for r in reps:
        if r.drt is None:
            continue
        t, gr = _sorted(r.drt.tau, r.drt.gamma)
        curves.append((r.label, np.interp(np.log(tau), np.log(t), gr, left=np.nan, right=np.nan)))
    arr = np.array([c for _l, c in curves]) if curves else np.empty((0, tau.size))
    n = np.sum(np.isfinite(arr), axis=0) if arr.size else np.zeros(tau.size)
    with np.errstate(invalid="ignore"):
        avg = np.nanmean(arr, axis=0) if arr.shape[0] else np.full(tau.size, np.nan)
        sd = np.nanstd(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.full(tau.size, np.nan)
    sd = np.where(n > 1, sd, np.nan)
    cols = {"tau_s": tau}
    for lab, c in curves:
        cols[f"gamma_{lab}_Ohm"] = c
    cols.update(gamma_replicates_mean_Ohm=avg, gamma_replicates_sd_Ohm=sd)
    if mean is not None and mean.drt is not None:
        cols["gamma_mean_spectrum_Ohm"] = g_mean_sp
    nyq = [(r.label, np.asarray(r.Zre, float), np.asarray(r.Zim, float)) for r in reps]
    if mean is not None:
        nyq.append(("moyenne", np.asarray(mean.Zre, float), np.asarray(mean.Zim, float)))
    repro = []
    if mean is not None and mean.drt is not None and mean.drt.peaks is not None:
        repro = peak_reproducibility(mean.drt.peaks, [r.drt.peaks if r.drt is not None else None for r in reps],
                                     match_tol_dec)
    nyq_cols = {}
    for lab, zre, zim in nyq:
        nyq_cols[f"Zre_{lab}_Ohm"] = zre
        nyq_cols[f"minus_Zim_{lab}_Ohm"] = zim
    return {"label": gkey, "tau": tau, "curves": curves, "avg": avg, "sd": sd, "n_replicates": len(curves),
            "nyquist_columns": nyq_cols,
            "mean_spectrum": g_mean_sp if mean is not None and mean.drt is not None else None,
            "nyquist": nyq, "reproducibility": repro, "window": measured_window(base.f), "columns": cols}
