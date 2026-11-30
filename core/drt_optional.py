"""Calculs DRT OPTIONNELS (v4) : réglages, post-traitements purs, estimation des durées.

Les calculs eux-mêmes sont dans ``drt/engine_hybdrt.py`` (``run_pfrt``, ``run_dual_fit``) et
``drt/engine.py`` (recoupement par bayes_drt2) ; ils sont lancés À LA DEMANDE, en arrière-plan,
par ``core.analysis.DRTExtrasRun``. Ce module ne fait que de l'arithmétique sur leurs résultats
(dicts JSON rangés dans ``DRTRecord.extras``) — aucun import Streamlit :

* :func:`dual_process_rows` : processus du meilleur modèle du dual fit, doublons fusionnés
  (deux éléments à moins de ``merge_dec`` décade = un processus coupé en deux : R sommés, τ0
  moyenne géométrique pondérée par R — script « DRT_DUAL_FIT_BATCH_TAU_DISPERSION ») ;
* :func:`annotate_peaks` : colonnes ``PFRT_p``, ``ensemble_stability_pct`` et
  ``found_in_bayes_drt2`` de la table des pics (script « …TRULY_COMPLETE_DRT_PFRT ») ;
* :func:`estimate_seconds` : durée annoncée avant lancement.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Sequence

import numpy as np

from core.drt_peaks import PeakSettings, PeakTable

PFRT = "pfrt"
DUAL_FIT = "dual_fit"
CROSSCHECK = "crosscheck"
OPTIONAL_KINDS = (PFRT, DUAL_FIT, CROSSCHECK)
OPTIONAL_LABELS = {PFRT: "PFRT d'ensemble (hybrid-drt)", DUAL_FIT: "Dual fit (hybrid-drt)",
                   CROSSCHECK: "Recoupement des pics par bayes_drt2 (CmdStan)"}

#: Durées par spectre (s) annoncées tant qu'aucune n'a été mesurée dans la session —
#: mesurées sur des Randles synthétiques de 40 points (drt/PROVENANCE.md §6.4 ; PFRT avec la
#: DRT et les pics des 11 membres de l'ensemble). Les durées réelles les remplacent ensuite.
DEFAULT_SECONDS = {PFRT: 3.0, DUAL_FIT: 1.0, CROSSCHECK: 2.0}

#: Colonnes ajoutées à la table des pics par les calculs optionnels (glossaire : ui/help_texts).
OPTIONAL_PEAK_COLUMNS = ("PFRT_p", "ensemble_stability_pct", "found_in_bayes_drt2")
#: Colonnes de la table des processus du dual fit.
DUAL_PROCESS_COLUMNS = ("Process", "element", "tau0_s", "tau_peak_s", "f_peak_Hz", "R_Ohm", "R_fraction_pct",
                        "C_F", "alpha_asymmetry", "beta_broadening", "near_ideal_RC", "inside_measured_range",
                        "merged")
DUAL_CANDIDATE_COLUMNS = ("num_peaks", "llh", "bic", "lml", "lml-bic", "B_bic", "B_lml", "B_lml-bic", "is_best")


@dataclass(frozen=True)
class OptionalSettings:
    """Réglages des calculs optionnels (``fit.drt.pfrt`` et ``fit.drt.dual_fit``).

    Attributes:
        pfrt_log10_min, pfrt_log10_max, pfrt_n_factors: facteurs de régularisation de l'ensemble
            PFRT = logspace(min, max, n) (défaut amont : 10⁻¹ … 10¹, 11 facteurs).
        dual_criterion: critère de choix du nombre de processus : ``bic`` (défaut, conservateur),
            ``lml`` ou ``lml-bic``.
        merge_dec: deux éléments d'un même modèle plus proches (décades) sont fusionnés.
        near_ideal_beta: β ≥ ce seuil → processus « quasi RC idéal » (γ très étroite).
    """

    pfrt_log10_min: float = -1.0
    pfrt_log10_max: float = 1.0
    pfrt_n_factors: int = 11
    dual_criterion: str = "bic"
    merge_dec: float = 0.10
    near_ideal_beta: float = 0.98

    def __post_init__(self):
        if not (self.pfrt_log10_min < self.pfrt_log10_max):
            raise ValueError("fit.drt.pfrt : log10_min doit être < log10_max.")
        if isinstance(self.pfrt_n_factors, bool) or int(self.pfrt_n_factors) < 2:
            raise ValueError("fit.drt.pfrt.n_factors doit être un entier ≥ 2.")
        if self.dual_criterion not in ("bic", "lml", "lml-bic"):
            raise ValueError(f"fit.drt.dual_fit.criterion doit valoir bic, lml ou lml-bic "
                             f"(reçu {self.dual_criterion!r}).")
        if not (0.0 <= float(self.merge_dec) <= 1.0):
            raise ValueError("fit.drt.dual_fit.merge_dec doit être dans [0, 1] décade.")
        if not (0.0 < float(self.near_ideal_beta) <= 1.0):
            raise ValueError("fit.drt.dual_fit.near_ideal_beta doit être dans ]0, 1].")

    @property
    def pfrt_factors(self) -> tuple:
        return tuple(float(x) for x in np.logspace(self.pfrt_log10_min, self.pfrt_log10_max,
                                                   int(self.pfrt_n_factors)))

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "OptionalSettings":
        d = (((config or {}).get("fit") or {}).get("drt") or {})
        p, q = d.get("pfrt") or {}, d.get("dual_fit") or {}
        kw = {"pfrt_log10_min": p.get("log10_min"), "pfrt_log10_max": p.get("log10_max"),
              "pfrt_n_factors": p.get("n_factors"), "dual_criterion": q.get("criterion"),
              "merge_dec": q.get("merge_dec"), "near_ideal_beta": q.get("near_ideal_beta")}
        return cls(**{k: v for k, v in kw.items() if v is not None})

    def to_dict(self) -> dict:
        return asdict(self)


# ─────────────────────────────────────────────────────────────────────────────
# Dual fit : processus
# ─────────────────────────────────────────────────────────────────────────────

def merge_duplicates(processes: Sequence[dict], element_gamma: Optional[dict] = None,
                     merge_dec: float = 0.10) -> list:
    """Fusionne les éléments d'un même modèle à moins de ``merge_dec`` décade (un processus coupé).

    R sommés ; τ0 = moyenne géométrique pondérée par R ; γ sommées ; ``element`` = « HN1+HN2 » ;
    ``merged = True``. Retourne de NOUVEAUX dicts triés par τ0, chacun avec sa ``gamma`` (liste)
    si ``element_gamma`` est fourni.
    """
    element_gamma = element_gamma or {}
    out: list = []
    for p in sorted(processes, key=lambda d: d["tau0_s"]):
        g = element_gamma.get(p["element"])
        cur = dict(p, merged=False, gamma=None if g is None else np.asarray(g, dtype=float))
        if out and merge_dec > 0 and abs(np.log10(cur["tau0_s"] / out[-1]["tau0_s"])) < merge_dec:
            q = out[-1]
            R = q["R_Ohm"] + cur["R_Ohm"]
            w = q["R_Ohm"] / R if R > 0 else 0.5
            q["tau0_s"] = float(np.exp(w * np.log(q["tau0_s"]) + (1 - w) * np.log(cur["tau0_s"])))
            q["R_Ohm"] = R
            if q["gamma"] is not None and cur["gamma"] is not None:
                q["gamma"] = q["gamma"] + cur["gamma"]
            q["element"] = f"{q['element']}+{cur['element']}"
            q["merged"] = True
        else:
            out.append(cur)
    for q in out:
        if q["gamma"] is not None:
            q["gamma"] = [float(x) for x in q["gamma"]]
    return out


def dual_process_rows(dual: Optional[dict], settings: OptionalSettings = OptionalSettings()) -> list:
    """Table des processus du meilleur modèle (colonnes :data:`DUAL_PROCESS_COLUMNS`), τ0 croissant.

    Après fusion des doublons : R_fraction_pct (part de la somme des R), C = τ0/R,
    ``near_ideal_RC`` (β ≥ near_ideal_beta : γ très étroite, son aire R reste juste), τ_pic recalculé
    sur la γ fusionnée.
    """
    if not dual or not dual.get("processes"):
        return []
    tau = np.asarray(dual.get("tau") or [], dtype=float)
    procs = merge_duplicates(dual["processes"], dual.get("element_gamma"), settings.merge_dec)
    R_tot = float(sum(p["R_Ohm"] for p in procs if np.isfinite(p["R_Ohm"])))
    rows = []
    for k, p in enumerate(procs, start=1):
        t_pk = float(tau[int(np.argmax(p["gamma"]))]) if p.get("gamma") is not None and tau.size else p["tau_peak_s"]
        R, beta = float(p["R_Ohm"]), float(p.get("beta_broadening", float("nan")))
        rows.append({
            "Process": k, "element": p["element"], "tau0_s": float(p["tau0_s"]), "tau_peak_s": t_pk,
            "f_peak_Hz": 1.0 / (2 * np.pi * t_pk), "R_Ohm": R,
            "R_fraction_pct": 100.0 * R / R_tot if R_tot > 0 else float("nan"),
            "C_F": p["tau0_s"] / R if R > 0 else float("nan"),
            "alpha_asymmetry": float(p.get("alpha_asymmetry", float("nan"))), "beta_broadening": beta,
            "near_ideal_RC": bool(np.isfinite(beta) and beta >= settings.near_ideal_beta),
            "inside_measured_range": bool(p.get("inside_measured_range")), "merged": bool(p["merged"]),
        })
    return rows


def dual_process_gammas(dual: Optional[dict], settings: OptionalSettings = OptionalSettings()) -> list:
    """γ de chaque processus (après fusion), dans l'ordre de :func:`dual_process_rows`."""
    if not dual or not dual.get("processes"):
        return []
    return [p.get("gamma") for p in merge_duplicates(dual["processes"], dual.get("element_gamma"),
                                                     settings.merge_dec)]


def dual_candidate_rows(dual: Optional[dict]) -> list:
    """Candidats Q = 1, 2, 3… (colonnes :data:`DUAL_CANDIDATE_COLUMNS`)."""
    if not dual:
        return []
    return [{c: r.get(c) for c in DUAL_CANDIDATE_COLUMNS} for r in dual.get("candidates") or []]


# ─────────────────────────────────────────────────────────────────────────────
# Table des pics : colonnes optionnelles
# ─────────────────────────────────────────────────────────────────────────────

def _near(taus, t0: float, tol_dec: float) -> bool:
    taus = np.asarray(taus, dtype=float)
    taus = taus[np.isfinite(taus) & (taus > 0)]
    return bool(taus.size and np.any(np.abs(np.log10(taus) - np.log10(t0)) <= tol_dec))


def annotate_peaks(table: Optional[PeakTable], *, pfrt: Optional[dict] = None,
                   crosscheck_peak_tau: Optional[Sequence[float]] = None,
                   settings: PeakSettings = PeakSettings()) -> Optional[PeakTable]:
    """Ajoute à chaque pic (sur place) les colonnes des calculs optionnels disponibles.

    * ``PFRT_p`` : plus grande probabilité PFRT absolue à ±``pfrt_window_dec`` du pic ;
    * ``ensemble_stability_pct`` : part pondérée (poids a posteriori) des DRT de l'ensemble PFRT
      qui ont un pic à ±``stability_tol_dec`` ;
    * ``found_in_bayes_drt2`` : « oui »/« non » — la DRT bayes_drt2 a-t-elle un pic à
      ±``match_tol_dec`` ?

    Sans le calcul correspondant, la colonne n'est pas ajoutée (jamais de valeur inventée).
    """
    if table is None:
        return None
    for r in table.rows:
        t0 = float(r["tau_peak_s"])
        if pfrt:
            tau = np.asarray(pfrt["tau"], dtype=float)
            win = np.abs(np.log10(tau) - np.log10(t0)) <= settings.pfrt_window_dec
            r["PFRT_p"] = float(np.max(np.asarray(pfrt["curve_abs"], dtype=float)[win])) if win.any() else float("nan")
            w = np.asarray(pfrt.get("weights_rel") or [], dtype=float)
            ens = pfrt.get("ensemble_peak_tau") or []
            if w.size and len(ens) == w.size and w.sum() > 0:
                found = np.array([_near(e, t0, settings.stability_tol_dec) for e in ens], dtype=float)
                r["ensemble_stability_pct"] = float(100.0 * np.sum(w * found) / np.sum(w))
            else:
                r["ensemble_stability_pct"] = float("nan")
        if crosscheck_peak_tau is not None:
            r["found_in_bayes_drt2"] = "oui" if _near(crosscheck_peak_tau, t0, settings.match_tol_dec) else "non"
    return table


# ─────────────────────────────────────────────────────────────────────────────
# Durées
# ─────────────────────────────────────────────────────────────────────────────

def measured_seconds(records: Sequence) -> dict:
    """Durée médiane par spectre de chaque calcul optionnel déjà fait (``DRTRecord.extras``)."""
    out = {}
    for kind in OPTIONAL_KINDS:
        vals = [float(r.extras[kind]["duration_s"]) for r in records
                if r is not None and isinstance(r.extras.get(kind), dict) and r.extras[kind].get("duration_s")]
        if vals:
            out[kind] = float(np.median(vals))
    return out


def estimate_seconds(kinds: Sequence[str], n_spectra: int, measured: Optional[dict] = None,
                     workers: int = 1) -> float:
    """Durée totale estimée (s) : n × durée par spectre (mesurée si possible) / processus."""
    measured = measured or {}
    per = sum(measured.get(k, DEFAULT_SECONDS[k]) for k in kinds)
    return per * max(0, int(n_spectra)) / max(1, int(workers))
