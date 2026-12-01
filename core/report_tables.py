"""Tableaux de résultats prêts à afficher / exporter (v3) — aucun import Streamlit.

Source UNIQUE des tableaux de la page Analyse, des CSV de l'archive et des rapports PDF/HTML :
ils lisent tous ces fonctions, jamais les enregistrements bruts à leur façon. Rien n'est
recalculé ici : chaque valeur est lue dans ``core.results``.
"""

from __future__ import annotations

import math

from core.circuit_presets import CPE_SCRIPT_CIRCUIT, cpe_derived
from core.drt_optional import (CROSSCHECK, DUAL_FIT, OPTIONAL_PEAK_COLUMNS, PFRT, OptionalSettings,
                                 dual_candidate_rows, dual_process_rows)
from core.drt_peaks import PEAK_COLUMNS, peak_reproducibility
from core.experiment import format_concentration, step_sort_key
from core.results import KK_NONCONFORM, WEIGHTING_LABELS, AnalysisResults


def _sort_key(rec) -> tuple:
    return (rec.channel_id, rec.electrode, step_sort_key(rec.step), rec.replicate is None, rec.replicate or 0)


def _kk_txt(conform) -> str:
    return "—" if conform is None else ("conforme" if conform else "⚠️ non conforme")


def param_names(results: AnalysisResults) -> list:
    """Paramètres du circuit, dans l'ordre de sa description."""
    return list((results.eis.circuit or {}).get("parameters") or {})


def rct_rows(results: AnalysisResults, include_means: bool = True) -> list:
    """Onglet « Rct (fit) » : une ligne par spectre — paramètres du fit, χ²ᵣ, Rct_DRT.

    Colonnes : canal, électrode, étape, concentration, réplicat (« moyenne » pour le spectre
    moyen), chaque paramètre du circuit, χ²ᵣ, convergé, pondération, verdict KK du spectre,
    Rct_DRT (aire du pic principal) et Rct DRT du moteur (pic pénultième, contrôle).
    """
    names = param_names(results)
    # Grandeurs dérivées du CPE (Hsu-Mansfeld, Brug, f caractéristique) : seulement pour le circuit
    # du script de référence, où le CPE est EXACTEMENT en parallèle avec Rct (hypothèse des formules).
    derived = (results.eis.circuit or {}).get("expression") == CPE_SCRIPT_CIRCUIT["expression"]
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        if rec.is_mean and not include_means:
            continue
        row = {"Canal": rec.channel_id, "Électrode": rec.electrode, "Étape": rec.step,
               "[c] (mol/L)": rec.concentration, "Réplicat": rec.label}
        fit = rec.fit
        for p in names:
            row[p] = fit.params.get(p, math.nan) if fit else math.nan
        if derived:
            row.update(cpe_derived(fit.params if fit else {p: math.nan for p in names}))
        row["χ²ᵣ"] = fit.chi2_reduced if fit else math.nan
        row["Convergé"] = (fit.converged if fit else None)
        row["Pondération"] = (fit.weighting if fit else None)
        row["KK"] = _kk_txt(rec.kk_conform)
        row["Rct_DRT (pic principal, Ω)"] = rec.drt.rct_main if rec.drt else math.nan
        row["Rct DRT moteur (contrôle, Ω)"] = rec.drt.rct_engine if rec.drt else math.nan
        row["Remarques"] = " ; ".join(([rec.fit_error] if rec.fit_error else [])
                                      + (fit.warnings if fit else [])
                                      + ([f"DRT : {rec.drt_error}"] if rec.drt_error else []))
        rows.append(row)
    return rows


def group_rows(results: AnalysisResults) -> list:
    """Récapitulatif par groupe : statut, pondération, verdict KK, Rct moyen ± s."""
    target = (results.eis.circuit or {}).get("target_param", "Rct")
    rows = []
    for g in sorted(results.eis.groups.values(), key=lambda g: (g.channel_id, g.electrode, step_sort_key(g.step))):
        agg = g.aggregate.get(target) or {}
        rows.append({"Canal": g.channel_id, "Électrode": g.electrode, "Étape": g.step,
                     "Biomarqueur": g.biomarker, "[c]": format_concentration(g.concentration)
                     if g.concentration else "—", "Réplicats": g.n_replicates,
                     "Statut": {"ok": "✅ fit Orazem", "fallback": "🟠 repli", "failed": "❌ échec"}.get(g.status,
                                                                                                       g.status),
                     "Pondération": WEIGHTING_LABELS.get(g.weighting, "—"),
                     "KK": ("⚠️ " if g.kk_state == KK_NONCONFORM else "") + g.kk_state,
                     f"{target} moyen (Ω)": agg.get("mean", math.nan),
                     f"{target} s inter (Ω)": agg.get("std_between", math.nan),
                     "Message": g.message})
    return rows


def drt_rows(results: AnalysisResults) -> list:
    """Diagnostics DRT par spectre : mode, pic principal, Rct, contrôle moteur, HMC, erreurs."""
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        d = rec.drt
        row = {"Canal": rec.channel_id, "Électrode": rec.electrode, "Étape": rec.step, "Réplicat": rec.label,
               "Spectre": rec.key}
        if d is None:
            row.update({"État": "❌ " + rec.drt_error if rec.drt_error else "— non calculée"})
            rows.append(row)
            continue
        diag = d.diagnostics or {}
        row.update({
            "État": "✅" if d.peak.ok else "⚠️ pic absent", "Moteur": d.engine, "Mode": d.mode,
            "τ pic (s)": d.peak.tau_peak, "Rct_DRT pic principal (Ω)": d.rct_main,
            "Rct moteur (pénultième, Ω)": d.rct_engine, "Rp (Ω)": d.rp,
            "R̂ max": diag.get("rhat_max"), "Divergences": diag.get("divergences"),
            "ESS bulk min": diag.get("ess_bulk_min"), "Durée (s)": diag.get("duration_s"),
            "Remarques": " ; ".join(([d.peak.message] if d.peak.message else []) + list(d.warnings)),
        })
        rows.append(row)
    return rows


def peak_rows(results: AnalysisResults, keys=None) -> list:
    """Pics de γ(τ) (``core/drt_peaks.py``) : une ligne par pic et par spectre.

    ``keys`` : spectres à inclure (None = tous). Colonnes : identification du spectre puis
    :data:`core.drt_peaks.PEAK_COLUMNS` (glossaire : ``ui/help_texts.PEAK_GLOSSARY``).
    """
    wanted = None if keys is None else set(keys)
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        if (wanted is not None and rec.key not in wanted) or rec.drt is None:
            continue
        table = rec.drt.peaks
        if table is None:
            continue
        for r in table.rows:
            row = {"Spectre": rec.key, "Canal": rec.channel_id, "Électrode": rec.electrode, "Étape": rec.step,
                   "Réplicat": rec.label}
            row.update({c: r.get(c) for c in PEAK_COLUMNS + OPTIONAL_PEAK_COLUMNS if c in r})
            rows.append(row)
    return rows


def peak_summary_rows(results: AnalysisResults, keys=None) -> list:
    """Par spectre : méthode de détection, nombre de pics, R_pol, part hors pics, fit RC."""
    wanted = None if keys is None else set(keys)
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        if (wanted is not None and rec.key not in wanted) or rec.drt is None or rec.drt.peaks is None:
            continue
        t = rec.drt.peaks
        v = t.voigt or {}
        rows.append({"Spectre": rec.key, "Méthode": t.method, "Pics": t.n_peaks, "R_pol": t.R_pol,
                     "R_pol_peaks_sum": t.R_pol_peaks_sum, "R_pol_outside_peaks": t.R_pol_outside_peaks,
                     "R_inf_Ohm": v.get("R_inf_Ohm"), "L_H": v.get("L_H"),
                     "rms_rel": v.get("rms_rel"), "Remarques": t.message})
    return rows


def peak_reproducibility_rows(results: AnalysisResults, gkey: str, match_tol_dec: float = 0.30) -> list:
    """Reproductibilité des pics d'un groupe : pics de la MOYENNE retrouvés dans les réplicats.

    Arithmétique pure sur les tables enregistrées (rien n'est recalculé de la DRT).
    """
    g = results.eis.groups.get(gkey)
    if g is None or not g.mean_key or g.mean_key not in results.eis.spectra:
        return []
    mean = results.eis.spectra[g.mean_key]
    if mean.drt is None or mean.drt.peaks is None:
        return []
    reps = [results.eis.spectra[k].drt.peaks if results.eis.spectra.get(k) is not None
            and results.eis.spectra[k].drt is not None else None for k in g.replicate_keys]
    return peak_reproducibility(mean.drt.peaks, reps, match_tol_dec)


def optional_status_rows(results: AnalysisResults, keys=None) -> list:
    """État des calculs optionnels par spectre : fait (durée), résultat principal, échec."""
    wanted = None if keys is None else set(keys)
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        if (wanted is not None and rec.key not in wanted) or rec.drt is None:
            continue
        ex, errs = rec.drt.extras, rec.drt.extras.get("optional_errors") or {}

        def state(kind, summary):
            if kind in errs:
                return "❌ " + errs[kind]
            if isinstance(ex.get(kind), dict):
                return f"✅ {summary(ex[kind])} ({ex[kind].get('duration_s', math.nan):.1f} s)"
            return "—"
        rows.append({"Spectre": rec.key, "Réplicat": rec.label,
                     "PFRT": state(PFRT, lambda d: f"{len(d.get('factors') or [])} DRT"),
                     "Dual fit": state(DUAL_FIT, lambda d: f"Q = {d.get('best_q')} ({d.get('criterion', '').upper()})"),
                     "Recoupement bayes_drt2": state(CROSSCHECK, lambda d: f"{len(d.get('peak_tau') or [])} pic(s)")})
    return rows


def dual_fit_tables(results: AnalysisResults, key: str, settings: OptionalSettings = OptionalSettings()) -> tuple:
    """(candidats, processus) du dual fit d'un spectre — listes vides s'il n'a pas été calculé."""
    rec = results.eis.spectra.get(key)
    dual = rec.drt.extras.get(DUAL_FIT) if rec is not None and rec.drt is not None else None
    return dual_candidate_rows(dual), dual_process_rows(dual, settings)


def kk_rows(results: AnalysisResults, keys=None) -> list:
    """Validité Kramers-Kronig par spectre : verdict UNIQUE (kk_verdict) + indicateurs Lin-KK.

    Les indicateurs (M, µ, RMS %, max %) sont ceux du script de référence, affichés à titre
    d'information : ils ne décident de rien.
    """
    wanted = None if keys is None else set(keys)
    rows = []
    for rec in sorted(results.eis.spectra.values(), key=_sort_key):
        if wanted is not None and rec.key not in wanted:
            continue
        d = rec.kk_details or {}
        rows.append({"Spectre": rec.key, "Canal": rec.channel_id, "Électrode": rec.electrode, "Étape": rec.step,
                     "Réplicat": rec.label, "Verdict KK": _kk_txt(rec.kk_conform), "M": d.get("M"),
                     "µ": d.get("mu"), "RMS (%)": d.get("rms_pct"), "max (%)": d.get("max_pct"),
                     "Remarques": d.get("error") or rec.kk_message})
    return rows


def cv_rows(results: AnalysisResults) -> list:
    """Courants de pic anodique, I_probe et ΔI/I par courbe CV."""
    out = []
    for f in sorted(results.cv.values(), key=_sort_key):
        out.append({"Canal": f.channel_id, "Électrode": f.electrode, "Étape": f.step, "Réplicat": f.replicate,
                    "[c] (mol/L)": f.concentration, "E pic (V)": f.e_peak, "I pic (µA)": f.i_peak * 1e6,
                    "I_probe (µA)": f.i_probe * 1e6, "ΔI/I": f.delta_i_norm, "Remarque": f.message})
    return out


def failure_rows(results: AnalysisResults) -> list:
    stage = {"fit": "fit du circuit", "drt": "DRT", "cv": "CV", "tâche": "tâche"}
    return [{"Élément": f.key, "Étape du calcul": stage.get(f.stage, f.stage), "Cause": f.message}
            for f in results.failures]


def calibration_level_rows(curves: list) -> list:
    """Points moyens des courbes d'étalonnage (affichage et CSV)."""
    rows = []
    for c in curves:
        for lv in c.levels:
            rows.append({"Courbe": c.label, "Biomarqueur": c.biomarker, "Grandeur": c.quantity, "Source": c.source,
                         "[c] (mol/L)": lv.concentration, "log10([c])": lv.log_c, "Moyenne": lv.mean,
                         "Écart-type (ddof=1)": lv.std, "n réplicats": lv.n, "Remarque": lv.note})
            if c.source == "family":            # barres combinées : réplicats ⊕ référence probe propagée
                rows[-1].update({"dont réplicats": lv.std_replicates, "dont probe (propagé)": lv.std_probe})
    return rows


def calibration_regression_rows(curves: list) -> list:
    """Paramètres de régression de chaque courbe (y = a·log10([c]) + b)."""
    return [{"Courbe": c.label, "Biomarqueur": c.biomarker, "Grandeur": c.quantity, "Source": c.source,
             "Niveaux": len(c.levels), "Pente a": c.slope, "Ordonnée b": c.intercept, "R²": c.r2,
             "p-value": c.pvalue, "Erreur-type pente": c.stderr, "Remarque": c.message} for c in curves]


def calibration_point_rows(curves: list) -> list:
    """Chaque réplicat (inclus ou exclu, avec la raison)."""
    rows = []
    for c in curves:
        for p in c.points:
            rows.append({"Courbe": c.label, "Canal": p.channel_id, "Électrode": p.electrode, "Étape": p.step,
                         "Réplicat": p.replicate, "[c] (mol/L)": p.concentration, "Valeur": p.value,
                         "Référence probe": p.reference, "Normalisé": p.y,
                         "Inclus": "oui" if p.included else "non", "Raison": p.reason,
                         "KK": "⚠️ non conforme" if p.kk_nonconform else ""})
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Sections v4 des rapports (PDF et HTML) : uniquement si les résultats existent
# ─────────────────────────────────────────────────────────────────────────────

def drt_report_sections(results: AnalysisResults, experiment) -> list:
    """Sections ``(type, argument)`` de l'analyse DRT v4, communes aux rapports PDF et HTML.

    * ``("peaks", (canal, électrode))`` — pics des spectres moyens (si table des pics) ;
    * ``("kk", (canal, électrode))`` — résidus Lin-KK des spectres moyens (si indicateurs) ;
    * ``("pfrt", clé)`` / ``("dual", clé)`` — spectres MOYENS où le calcul optionnel a été fait ;
    * ``("comparison", (canal, électrode))`` — au moins deux étapes avec DRT ;
    * ``("families", (biomarqueur, canal, électrode))`` — familles de processus (dual fit des moyennes) ;
    * ``("cal_family", biomarqueur)`` — étalonnage par famille, s'il a au moins une courbe.

    Une section sans résultat n'est JAMAIS produite (pas de page vide).
    """
    from core.calibration import family_calibration
    from core.process_families import FamilySettings, track_families

    eis = results.eis
    means = sorted((s for s in eis.spectra.values() if s.is_mean and s.drt is not None), key=_sort_key)
    elecs = sorted({(s.channel_id, s.electrode) for s in means})
    out = []
    for ce in elecs:
        mine = [s for s in means if (s.channel_id, s.electrode) == ce]
        if any(s.drt.peaks is not None and s.drt.peaks.rows for s in mine):
            out.append(("peaks", ce))
    for ce in sorted({(s.channel_id, s.electrode) for s in eis.spectra.values()
                      if s.is_mean and (s.kk_details or {}).get("res_re_pct") is not None}):
        out.append(("kk", ce))
    out += [("pfrt", s.key) for s in means if isinstance(s.drt.extras.get(PFRT), dict)]
    out += [("dual", s.key) for s in means if isinstance(s.drt.extras.get(DUAL_FIT), dict)]
    out += [("comparison", ce) for ce in elecs if sum((s.channel_id, s.electrode) == ce for s in means) >= 2]
    config = results.config or {}
    try:
        fset, opt = FamilySettings.from_config(config), OptionalSettings.from_config(config)
    except (TypeError, ValueError):
        return out
    for bio in sorted({ch.biomarker for ch in experiment.channels}):
        tr = track_families(results, experiment, bio, fset, opt)
        if not tr.families:
            continue
        for ce in sorted({(e.channel_id, e.electrode) for e in tr.entries if e.is_mean}):
            out.append(("families", (bio,) + ce))
        if any(c.levels for c in family_calibration(results, experiment, tr)):
            out.append(("cal_family", bio))
    return out
