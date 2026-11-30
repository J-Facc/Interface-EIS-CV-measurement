"""Analyse des pics de γ(τ) : positions, limites d'intégration, R de chaque pic, fit RC (v4).

Post-traitement PUR de la DRT (aucun import Streamlit, aucun calcul de DRT), indépendant du
moteur. Reprise de la logique du script de référence « NEW_Spyder_Bayesian_TRULY_COMPLETE_DRT_PFRT »
(``snap_to_maxima``, ``peak_limits``, ``analyze_peaks_hybdrt``, ``fit_voigt``,
``peak_reproducibility``), réglages dans ``fit.drt.peaks`` (:class:`PeakSettings`).

Ce module COMPLÈTE ``core/drt_peak.py`` (Rct_DRT = aire du pic PRINCIPAL dans
``fit.drt.tau_window``, signal d'étalonnage), qu'il ne remplace ni ne modifie : ici, TOUS les
pics sont décrits.

Pics
----
* Moteur hybrid-drt : positions données par ``DRT.find_peaks`` dans la COURBURE de γ
  (``drt_extras['peak_tau_candidates']``) — un épaulement sans maximum propre y est un pic
  distinct. Chaque position est ensuite « aimantée » sur le maximum local de γ situé à
  ±``snap_dec`` décade s'il en existe un (:func:`snap_to_maxima`) ; un épaulement reste où il est.
* Sinon (bayes_drt2, ou candidats indisponibles) : maxima locaux de γ de proéminence
  ≥ ``prominence`` × max γ, distants d'au moins ``distance_dec`` décade (:func:`detect_peaks`).

Limites d'intégration (:func:`peak_limits`), R_k = ∫ max(γ, 0) d ln τ entre elles
-------------------------------------------------------------------------------
* entre deux pics voisins : la VALLÉE (minimum de γ) ; sans vallée (épaulement), le point de plus
  forte courbure γ'' entre les deux — là où un pic « passe la main » au suivant ;
* côté extérieur du premier et du dernier pic : on monte au sommet, puis on descend le flanc
  jusqu'à γ < ``edge_frac`` × hauteur du pic, ou jusqu'à une vallée si elle vient avant ;
* ce qui reste hors de tous les pics est rapporté : ``R_pol_outside_peaks``.

Fit RC (:func:`fits.voigt.fit_voigt`) : R∞ + jωL + Σ R_j/(1 + jωτ_j), τ_j fixés aux pics ;
donne ``R_fit_Ohm`` et ``C_fit_F = τ/R_fit``, à comparer à ``R_peak_Ohm`` (aire).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.signal import find_peaks

from fits.voigt import fit_voigt

#: Colonnes NUMÉRIQUES de la table des pics (NaN ↔ null en JSON).
_FLOAT_COLUMNS = ("tau_peak_s", "f_peak_Hz", "gamma_peak_Ohm", "tau_left_bound_s", "tau_right_bound_s",
                  "R_peak_Ohm", "R_peak_fraction_pct", "C_peak_F", "gamma_peak_lo95_Ohm",
                  "gamma_peak_hi95_Ohm", "R_fit_Ohm", "C_fit_F")
#: Ordre d'affichage des colonnes de la table des pics (glossaire : ``ui/help_texts.py``).
PEAK_COLUMNS = ("Peak", "Label", "tau_peak_s", "f_peak_Hz", "gamma_peak_Ohm", "tau_left_bound_s",
                "tau_right_bound_s", "R_peak_Ohm", "R_peak_fraction_pct", "C_peak_F", "R_fit_Ohm", "C_fit_F",
                "inside_measured_range", "gamma_peak_lo95_Ohm", "gamma_peak_hi95_Ohm")
#: Colonnes de la table de reproductibilité entre réplicats.
REPRODUCIBILITY_COLUMNS = ("Peak", "Label", "tau_peak_avg_s", "R_peak_avg_Ohm", "found_in_files",
                           "tau_mean_files_s", "tau_std_files_dec", "R_mean_files_Ohm", "R_std_files_Ohm",
                           "R_CV_files_pct")

METHOD_CURVATURE = "hybdrt_curvature"
METHOD_MAXIMA = "maxima"
METHOD_LABELS = {METHOD_CURVATURE: "courbure de γ (hybrid-drt, sépare les épaulements)",
                 METHOD_MAXIMA: "maxima locaux de γ (les épaulements ne sont pas séparés)"}


@dataclass(frozen=True)
class PeakSettings:
    """Réglages de l'analyse des pics (``fit.drt.peaks``), en unités physiques (décades de τ).

    Attributes:
        method: ``"auto"`` — pics du moteur dans la courbure de γ s'il les fournit (hybrid-drt,
            comme le script de référence), sinon maxima ; ``"maxima"`` — toujours les maxima
            locaux. Mesuré : sur un arc dispersé (CPE, α = 0,85), la courbure découpe UN pic large
            en trois ; « maxima » n'en garde qu'un, mais ne sépare plus les vrais épaulements.
        prominence: détection par maxima — proéminence minimale, fraction de max γ.
        distance_dec: détection par maxima — écart minimal entre deux pics (décades).
        edge_frac: limite extérieure d'un pic : γ < edge_frac × hauteur du pic (0 = jusqu'à la
            vallée suivante ou au bord de la grille).
        snap_dec: demi-fenêtre (décades) où un pic trouvé dans la courbure est aimanté sur un maximum.
        stability_tol_dec: tolérance (décades) pour dire qu'un pic est « retrouvé » dans une autre
            DRT de la même mesure (ensemble PFRT).
        match_tol_dec: tolérance (décades) d'appariement des pics entre réplicats et moyenne.
        pfrt_window_dec: demi-fenêtre (décades) où lire la probabilité PFRT d'un pic.
        labels: étiquettes physiques par plage de τ : ``[(τ_min, τ_max, nom), …]`` (s).
    """

    method: str = "auto"
    prominence: float = 0.03
    distance_dec: float = 0.25
    edge_frac: float = 0.01
    snap_dec: float = 0.15
    stability_tol_dec: float = 0.15
    match_tol_dec: float = 0.30
    pfrt_window_dec: float = 0.15
    labels: tuple = ()

    def __post_init__(self):
        if self.method not in ("auto", "maxima"):
            raise ValueError(f"fit.drt.peaks.method doit valoir 'auto' ou 'maxima' (reçu {self.method!r}).")
        for name in ("prominence", "edge_frac"):
            v = getattr(self, name)
            if not (0.0 <= float(v) < 1.0):
                raise ValueError(f"fit.drt.peaks.{name} doit être dans [0, 1[ (reçu {v!r}).")
        for name in ("distance_dec", "snap_dec", "stability_tol_dec", "match_tol_dec", "pfrt_window_dec"):
            v = getattr(self, name)
            if not (0.0 <= float(v) <= 3.0):
                raise ValueError(f"fit.drt.peaks.{name} doit être dans [0, 3] décades (reçu {v!r}).")
        labels = tuple((float(a), float(b), str(n)) for a, b, n in (self.labels or ()))
        for a, b, n in labels:
            if not (0 < a < b):
                raise ValueError(f"fit.drt.peaks.labels : plage invalide pour « {n} » ([{a}, {b}]).")
        object.__setattr__(self, "labels", labels)

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "PeakSettings":
        p = dict(((((config or {}).get("fit") or {}).get("drt") or {}).get("peaks") or {}))
        if p.get("labels"):
            p["labels"] = tuple((d["tau_min"], d["tau_max"], d["name"]) if isinstance(d, dict) else tuple(d)
                                for d in p["labels"])
        return cls(**{k: v for k, v in p.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["labels"] = [{"tau_min": a, "tau_max": b, "name": n} for a, b, n in self.labels]
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Détection et limites (indices sur une grille τ CROISSANTE)
# ─────────────────────────────────────────────────────────────────────────────

def detect_peaks(tau: np.ndarray, gamma: np.ndarray, settings: PeakSettings = PeakSettings()) -> np.ndarray:
    """Maxima locaux de γ (proéminence ≥ prominence·max γ, écart ≥ distance_dec). τ croissant."""
    tau = np.asarray(tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if tau.size < 3:
        return np.array([], dtype=int)
    gmax = float(np.nanmax(gamma))
    if not np.isfinite(gmax) or gmax <= 0:
        return np.array([], dtype=int)
    dlog = float(np.mean(np.diff(np.log10(tau))))
    dist_pts = max(1, int(round(settings.distance_dec / dlog))) if dlog > 0 else 1
    pk, _ = find_peaks(np.nan_to_num(gamma, nan=0.0), prominence=settings.prominence * gmax, distance=dist_pts)
    return pk.astype(int)


def snap_to_maxima(tau: np.ndarray, gamma: np.ndarray, peak_idx, window_dec: float = 0.15) -> np.ndarray:
    """Déplace chaque pic sur le maximum local de γ à ±``window_dec`` décade, s'il y en a un.

    Les pics trouvés dans la courbure peuvent être un peu à côté du sommet visible ; un
    épaulement (aucun maximum local proche) reste où il est.
    """
    lt = np.log10(np.asarray(tau, dtype=float))
    gamma = np.asarray(gamma, dtype=float)
    out = []
    for k in np.asarray(peak_idx, dtype=int):
        w = np.where(np.abs(lt - lt[k]) <= window_dec)[0]
        j = int(w[int(np.argmax(gamma[w]))])
        is_local_max = 0 < j < len(tau) - 1 and gamma[j] >= gamma[j - 1] and gamma[j] >= gamma[j + 1]
        out.append(j if is_local_max else int(k))
    return np.array(out, dtype=int)


def peak_limits(tau: np.ndarray, gamma: np.ndarray, peak_idx, edge_frac: float = 0.01) -> tuple:
    """Bornes d'intégration ``(start, end)`` (indices) de chaque pic — voir l'en-tête du module.

    ``peak_idx`` triés par τ croissant.
    """
    ln_tau = np.log(np.asarray(tau, dtype=float))
    g = np.clip(np.asarray(gamma, dtype=float), 0, None)
    d2 = np.gradient(np.gradient(g, ln_tau), ln_tau)                # courbure γ''
    peak_idx = np.asarray(peak_idx, dtype=int)
    n = len(peak_idx)
    sep = []                                                         # frontière entre i et i+1
    for i in range(n - 1):
        a, b = peak_idx[i], peak_idx[i + 1]
        seg = g[a:b + 1]
        loc = np.where((seg[1:-1] <= seg[:-2]) & (seg[1:-1] <= seg[2:]))[0] + 1     # vallées
        if len(loc):
            sep.append(a + int(loc[np.argmin(seg[loc])]))
        elif b - a > 2:
            sep.append(a + 1 + int(np.argmax(d2[a + 1:b])))           # épaulement : courbure max
        else:
            sep.append(a)

    def outer_walk(k: int, step: int, stop: int) -> int:
        """Monte au sommet local (si k est sur le flanc), puis descend jusqu'à γ < seuil ou vallée."""
        j = k
        while j != stop and g[j + step] >= g[j]:
            j += step
        thr = edge_frac * g[j]
        while j != stop and g[j] > thr and g[j + step] <= g[j] * 1.000001:
            j += step
        return j

    start, end = np.zeros(n, int), np.zeros(n, int)
    for i, k in enumerate(peak_idx):
        start[i] = sep[i - 1] if i > 0 else outer_walk(int(k), -1, 0)
        end[i] = sep[i] if i < n - 1 else outer_walk(int(k), +1, len(g) - 1)
    return start, end


def peak_label(tau_pk: float, index: int, labels: Sequence = ()) -> str:
    """Étiquette physique par PLAGE de τ (pas par rang), sinon « Pic k »."""
    for lo, hi, name in labels:
        if lo <= tau_pk < hi:
            return name
    return f"Pic {index + 1}"


# ─────────────────────────────────────────────────────────────────────────────
# Table des pics
# ─────────────────────────────────────────────────────────────────────────────

def _nan(x) -> float:
    return float("nan") if x is None else float(x)


def _clean(x):
    if isinstance(x, (float, np.floating)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


@dataclass
class PeakTable:
    """Pics d'UNE DRT. ``rows`` : un dict par pic (colonnes :data:`PEAK_COLUMNS`), τ croissant.

    ``R_pol`` = ∫ max(γ, 0) d ln τ sur toute la grille ; ``R_pol_outside_peaks`` = R_pol − Σ R_peak.
    ``voigt`` : R∞, L et erreur relative RMS du fit RC (None si non calculé) ; ``bounds_idx`` :
    indices (dans la grille τ TELLE QUE FOURNIE) du sommet et des bornes de chaque pic — pour
    colorer les aires sans recalcul.
    """

    method: str
    rows: list = field(default_factory=list)
    R_pol: float = float("nan")
    R_pol_peaks_sum: float = float("nan")
    R_pol_outside_peaks: float = float("nan")
    voigt: Optional[dict] = None
    bounds_idx: list = field(default_factory=list)        # [[i_pic, i_gauche, i_droite], …]
    message: str = ""

    @property
    def n_peaks(self) -> int:
        return len(self.rows)

    def column(self, name: str) -> np.ndarray:
        return np.array([_nan(r.get(name)) for r in self.rows], dtype=float)

    def to_dict(self) -> dict:
        return {"method": self.method, "rows": [{k: _clean(v) for k, v in r.items()} for r in self.rows],
                "R_pol": _clean(self.R_pol), "R_pol_peaks_sum": _clean(self.R_pol_peaks_sum),
                "R_pol_outside_peaks": _clean(self.R_pol_outside_peaks),
                "voigt": None if self.voigt is None else {k: _clean(v) for k, v in self.voigt.items()},
                "bounds_idx": [list(map(int, b)) for b in self.bounds_idx], "message": self.message}

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["PeakTable"]:
        if not d:
            return None
        rows = []
        for r in d.get("rows") or []:
            r = dict(r)
            for k in _FLOAT_COLUMNS:
                if k in r:
                    r[k] = _nan(r[k])
            rows.append(r)
        voigt = d.get("voigt")
        return cls(method=d.get("method") or "", rows=rows, R_pol=_nan(d.get("R_pol")),
                   R_pol_peaks_sum=_nan(d.get("R_pol_peaks_sum")),
                   R_pol_outside_peaks=_nan(d.get("R_pol_outside_peaks")),
                   voigt=None if voigt is None else {k: _nan(v) for k, v in voigt.items()},
                   bounds_idx=[list(b) for b in d.get("bounds_idx") or []], message=d.get("message") or "")


def analyze_peaks(tau, gamma, *, freq=None, Z=None, peak_tau=None, gamma_lo=None, gamma_hi=None,
                  settings: PeakSettings = PeakSettings()) -> PeakTable:
    """Table des pics de γ(τ) (et fit RC si ``freq`` et ``Z`` sont donnés).

    Args:
        tau, gamma: DRT (τ en s, γ en Ω), ordre quelconque.
        freq: fréquences mesurées (Hz) — fenêtre mesurée et fit RC. None : ``inside_measured_range``
            vaut None et pas de fit RC.
        Z: impédance complexe PHYSIQUE (Im < 0), même ordre que ``freq`` — fit RC.
        peak_tau: positions τ des pics trouvées par le moteur dans la courbure (hybrid-drt) ;
            None → détection par maxima (:func:`detect_peaks`).
        gamma_lo, gamma_hi: bande de crédibilité (même grille), facultative.
    """
    tau = np.asarray(tau, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if settings.method == "maxima":
        peak_tau = None
    method = METHOD_CURVATURE if peak_tau is not None else METHOD_MAXIMA
    if tau.size < 3 or tau.shape != gamma.shape or np.any(~np.isfinite(tau)) or np.any(tau <= 0):
        return PeakTable(method=method, message="DRT absente ou invalide : pas d'analyse des pics.")
    order = np.argsort(tau)
    t, g = tau[order], np.nan_to_num(gamma[order], nan=0.0)
    lo = None if gamma_lo is None else np.asarray(gamma_lo, dtype=float)[order]
    hi = None if gamma_hi is None else np.asarray(gamma_hi, dtype=float)[order]
    ln_t = np.log(t)
    g_pos = np.clip(g, 0, None)
    R_pol = float(np.trapezoid(g_pos, ln_t))

    if peak_tau is not None:
        cand = [float(x) for x in np.atleast_1d(np.asarray(peak_tau, dtype=float)) if np.isfinite(x) and x > 0]
        idx = np.array([int(np.argmin(np.abs(ln_t - np.log(x)))) for x in cand], dtype=int)
        idx = np.unique(snap_to_maxima(t, g, idx, settings.snap_dec)) if idx.size else idx
    else:
        idx = detect_peaks(t, g, settings)
    if idx.size == 0:
        return PeakTable(method=method, R_pol=R_pol, R_pol_peaks_sum=0.0, R_pol_outside_peaks=R_pol,
                         message="Aucun pic détecté dans γ(τ).")
    start, end = peak_limits(t, g, idx, settings.edge_frac)
    window = None
    if freq is not None:
        f = np.asarray(freq, dtype=float)
        window = (1.0 / (2 * np.pi * f.max()), 1.0 / (2 * np.pi * f.min()))

    rows, bounds = [], []
    for i, p in enumerate(idx):
        sl = slice(start[i], end[i] + 1)
        Rpk = float(np.trapezoid(g_pos[sl], ln_t[sl])) if end[i] > start[i] else float("nan")
        tpk = float(t[p])
        row = {
            "Peak": i + 1,
            "Label": peak_label(tpk, i, settings.labels),
            "tau_peak_s": tpk,
            "f_peak_Hz": 1.0 / (2 * np.pi * tpk),
            "gamma_peak_Ohm": float(g[p]),
            "tau_left_bound_s": float(t[start[i]]),
            "tau_right_bound_s": float(t[end[i]]),
            "R_peak_Ohm": Rpk,
            "R_peak_fraction_pct": 100.0 * Rpk / R_pol if R_pol > 0 and np.isfinite(Rpk) else float("nan"),
            "C_peak_F": tpk / Rpk if np.isfinite(Rpk) and Rpk > 0 else float("nan"),
            "inside_measured_range": None if window is None else bool(window[0] <= tpk <= window[1]),
        }
        if lo is not None and hi is not None:
            row["gamma_peak_lo95_Ohm"] = float(lo[p])
            row["gamma_peak_hi95_Ohm"] = float(hi[p])
        rows.append(row)
        bounds.append([int(order[p]), int(order[start[i]]), int(order[end[i]])])
    total = float(np.nansum([r["R_peak_Ohm"] for r in rows]))
    table = PeakTable(method=method, rows=rows, R_pol=R_pol, R_pol_peaks_sum=total,
                      R_pol_outside_peaks=R_pol - total, bounds_idx=bounds)
    if freq is not None and Z is not None:
        add_voigt_fit(table, freq, Z)
    return table


def add_voigt_fit(table: PeakTable, freq, Z) -> PeakTable:
    """Fit RC à τ fixés aux pics de ``table`` : ``R_fit_Ohm``, ``C_fit_F`` et ``table.voigt``."""
    taus = table.column("tau_peak_s")
    try:
        v = fit_voigt(freq, Z, taus)
    except ValueError as exc:
        table.message = (table.message + " " if table.message else "") + f"Fit RC impossible : {exc}"
        return table
    C = v.C
    for r, R, c in zip(table.rows, v.R, C):
        r["R_fit_Ohm"] = float(R)
        r["C_fit_F"] = float(c)
    table.voigt = {"R_inf_Ohm": v.R_inf, "L_H": v.L, "rms_rel": v.rms_rel}
    return table


# ─────────────────────────────────────────────────────────────────────────────
# Reproductibilité entre réplicats
# ─────────────────────────────────────────────────────────────────────────────

def peak_reproducibility(average: PeakTable, replicates: Sequence[Optional[PeakTable]],
                         match_tol_dec: float = 0.30) -> list:
    """Chaque pic de la MOYENNE retrouvé dans les réplicats (le plus proche à ±``match_tol_dec``).

    Retourne une ligne par pic de la moyenne (colonnes :data:`REPRODUCIBILITY_COLUMNS`) :
    ``found_in_files`` « n/N », τ moyen géométrique et écart-type en décades, R moyen, écart-type
    (``ddof = 1`` ; un seul réplicat retrouvé → NaN, jamais 0) et coefficient de variation.
    """
    reps = [r for r in replicates if r is not None]
    if average is None or not average.rows or not reps:
        return []
    out = []
    for pa in average.rows:
        taus, Rs = [], []
        for rep in reps:
            if not rep.rows:
                continue
            t = rep.column("tau_peak_s")
            d = np.abs(np.log10(t) - np.log10(pa["tau_peak_s"]))
            j = int(np.argmin(d))
            if d[j] <= match_tol_dec:
                taus.append(float(t[j]))
                Rs.append(float(rep.rows[j]["R_peak_Ohm"]))
        taus, Rs = np.array(taus), np.array(Rs)
        n = len(taus)
        mean_R = float(Rs.mean()) if n else float("nan")
        sd_R = float(Rs.std(ddof=1)) if n > 1 else float("nan")
        out.append({
            "Peak": int(pa["Peak"]), "Label": pa.get("Label", ""),
            "tau_peak_avg_s": float(pa["tau_peak_s"]), "R_peak_avg_Ohm": _nan(pa.get("R_peak_Ohm")),
            "found_in_files": f"{n}/{len(reps)}",
            "tau_mean_files_s": float(np.exp(np.mean(np.log(taus)))) if n else float("nan"),
            "tau_std_files_dec": float(np.std(np.log10(taus), ddof=1)) if n > 1 else float("nan"),
            "R_mean_files_Ohm": mean_R,
            "R_std_files_Ohm": sd_R,
            "R_CV_files_pct": 100.0 * sd_R / mean_R if n > 1 and mean_R > 0 else float("nan"),
        })
    return out
