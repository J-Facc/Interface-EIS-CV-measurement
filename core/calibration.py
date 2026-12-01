"""Étalonnages EIS et CV (v3) — logique métier pure, source UNIQUE des calculs d'étalonnage.

Les figures (``plotting/calibration_plots.py``, ``plotting/mpl_plots.py``), la page Analyse,
l'archive et les rapports lisent ces fonctions : mêmes points, mêmes moyennes, mêmes
régressions partout. ``plotting/`` ne calcule rien.

* ``eis_calibration`` : log10(Rct/Rct_probe) vs log10([c]), Rct par DRT (aire du pic
  principal) ou par le fit Randles ;
* ``cv_calibration`` : ΔI/I = (I_probe − I) / I_probe vs log10([c]) ;
* ``legacy_curves`` : courbes de la v2 (spectre moyen, |Rct_probe − Rct_c| / Rct_probe et
  log10(Rct)), conservées.

Un verdict Kramers-Kronig « non conforme » n'EXCLUT jamais un point (il est signalé :
``CalPoint.kk_nonconform``) ; seule la vue v2 « stricte » l'exclut, pour comparaison. Un point
exclu n'est jamais perdu en silence : ``CalPoint.reason`` dit pourquoi.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy import stats

#: Raisons d'exclusion d'un point de calibration (texte affiché tel quel par l'UI).
REASON_NOT_CONVERGED = "fit non convergé"
REASON_KK_NONCONFORM = "KK non conforme"
REASON_NO_FIT = "fit non réalisé"
REASON_DRT_MISSING = "DRT non calculée"
REASON_NONPOSITIVE = "valeur cible ≤ 0"

#: Nombre minimal de points retenus pour calculer une régression EIS (pente, R², p-value…).
#: Avec 2 points la droite passe exactement par eux (R² = 1 trivial, aucun degré de liberté) :
#: les points restent exposés, la régression est absente (champs ``None``).
MIN_POINTS_REGRESSION = 3
#: Message affiché (figures, UI) quand il y a trop peu de points pour la régression.
MSG_REGRESSION_MIN_POINTS = (
    f"Au moins {MIN_POINTS_REGRESSION} concentrations sont nécessaires "
    "pour la régression d'étalonnage"
)


# ═════════════════════════════════════════════════════════════════════════════
# v3 — Étalonnages par réplicat : normalisation par électrode, moyenne ± écart-type
# ═════════════════════════════════════════════════════════════════════════════
#
# 1. Chaque RÉPLICAT est normalisé par la moyenne « probe » de SON électrode :
#    EIS : y = log10(Rct / Rct_probe) ; CV : y = ΔI/I = (I_probe − I) / I_probe.
# 2. Par concentration : moyenne ± écart-type ENTRE RÉPLICATS (ddof = 1) ; un seul
#    réplicat → pas d'écart-type (NaN), et c'est signalé.
# 3. Régression linéaire des moyennes sur log10([c]) (≥ MIN_POINTS_REGRESSION niveaux).
#
# Deux vues : « par électrode » (une courbe par canal/électrode) et « regroupé par
# biomarqueur » (tous les réplicats de toutes les électrodes du biomarqueur à la même
# concentration). Les deux modes de canal (une concentration par canal / plusieurs sur un
# canal) sont traités de la même façon : chaque point (canal, électrode, étape, réplicat)
# est ramené à (concentration, valeur normalisée) puis regroupé par concentration.

SOURCE_DRT = "drt"          # Rct_DRT = aire du pic principal
SOURCE_FIT = "fit"          # Rct du fit Randles (paramètre cible)
SOURCE_LABELS = {SOURCE_DRT: "DRT (aire du pic principal)", SOURCE_FIT: "fit Randles"}

VIEW_ELECTRODE = "electrode"
VIEW_BIOMARKER = "biomarker"

REASON_NO_PROBE = "aucune référence probe sur cette électrode"
REASON_NO_VALUE = "valeur non calculée"
MSG_SINGLE_REPLICATE = "1 seul réplicat : pas d'écart-type"


@dataclass
class CalPoint:
    """Un réplicat d'étalonnage (inclus ou non, avec la raison)."""

    biomarker: str
    channel_id: int
    electrode: int
    step: str
    replicate: int
    concentration: float
    value: float                 # Rct (Ω) ou I_pic (A)
    reference: float             # moyenne probe de l'électrode
    y: float                     # valeur normalisée
    included: bool = True
    reason: str = ""
    kk_nonconform: bool = False
    family: str = ""             # étalonnage par famille de processus : nom de la famille
    reference_sd: float = float("nan")   # écart-type (ddof = 1) des réplicats probe (famille)


@dataclass
class CalLevel:
    """Une concentration d'une courbe : moyenne ± écart-type (ddof = 1) des réplicats."""

    concentration: float
    log_c: float
    mean: float
    std: float                   # NaN si n < 2
    n: int
    note: str = ""
    # Étalonnage par famille : std = √(std_replicates² + std_probe²), std_probe = incertitude
    # propagée de la référence probe (moyenne quadratique sur les points du niveau).
    std_replicates: float = float("nan")
    std_probe: float = float("nan")


@dataclass
class CalCurve:
    """Une courbe d'étalonnage (une électrode ou un biomarqueur)."""

    biomarker: str
    label: str
    quantity: str                # « log10(Rct/Rct_probe) » ou « ΔI/I »
    source: str
    levels: list = field(default_factory=list)
    points: list = field(default_factory=list)       # tous les CalPoint, exclus compris
    slope: Optional[float] = None
    intercept: Optional[float] = None
    r2: Optional[float] = None
    pvalue: Optional[float] = None
    stderr: Optional[float] = None
    message: str = ""

    @property
    def has_regression(self) -> bool:
        return self.slope is not None


def _probe_reference(values: list) -> float:
    vals = [v for v in values if np.isfinite(v) and v > 0]
    return float(np.mean(vals)) if vals else float("nan")


def eis_replicate_value(spectrum, source: str) -> tuple:
    """(valeur, raison si indisponible) du Rct d'un réplicat selon la source."""
    if source == SOURCE_DRT:
        if spectrum.drt is None:
            return float("nan"), REASON_DRT_MISSING
        if not spectrum.drt.peak.ok:
            return float("nan"), "pic principal absent de la fenêtre τ"
        return float(spectrum.drt.rct_main), ""
    if spectrum.fit is None:
        return float("nan"), REASON_NO_FIT
    if not spectrum.fit.converged:
        return float("nan"), REASON_NOT_CONVERGED
    return float(spectrum.fit.target_value), ""


def eis_points(results, experiment, source: str = SOURCE_DRT) -> list:
    """Points d'étalonnage EIS (réplicats des étapes conc_i), normalisés par le probe de l'électrode."""
    spectra = [s for s in results.eis.spectra.values() if not s.is_mean]
    refs: dict = {}
    for s in spectra:
        if s.step == "probe":
            v, _ = eis_replicate_value(s, source)
            refs.setdefault((s.channel_id, s.electrode), []).append(v)
    out = []
    for s in spectra:
        if s.concentration is None or s.step in ("bare", "probe"):
            continue
        ch = experiment.channel(s.channel_id)
        ref = _probe_reference(refs.get((s.channel_id, s.electrode), []))
        v, why = eis_replicate_value(s, source)
        p = CalPoint(biomarker=ch.biomarker if ch else "", channel_id=s.channel_id, electrode=s.electrode,
                     step=s.step, replicate=s.replicate, concentration=float(s.concentration), value=v,
                     reference=ref, y=float("nan"), kk_nonconform=s.kk_conform is False)
        if why:
            p.included, p.reason = False, why
        elif not v > 0:
            p.included, p.reason = False, REASON_NONPOSITIVE
        elif not np.isfinite(ref):
            p.included, p.reason = False, REASON_NO_PROBE
        else:
            p.y = float(np.log10(v / ref))
        out.append(p)
    return out


def cv_points(results, experiment) -> list:
    """Points d'étalonnage CV : ΔI/I = (I_probe − I) / I_probe de chaque réplicat conc_i."""
    out = []
    for f in results.cv.values():
        if f.concentration is None or f.step in ("bare", "probe"):
            continue
        ch = experiment.channel(f.channel_id)
        p = CalPoint(biomarker=ch.biomarker if ch else "", channel_id=f.channel_id, electrode=f.electrode,
                     step=f.step, replicate=f.replicate, concentration=float(f.concentration), value=f.i_peak,
                     reference=f.i_probe, y=f.delta_i_norm)
        if not f.ok:
            p.included, p.reason = False, f.message or "pic anodique introuvable"
        elif not np.isfinite(f.i_probe):
            p.included, p.reason = False, REASON_NO_PROBE
        elif not np.isfinite(f.delta_i_norm):
            p.included, p.reason = False, REASON_NO_VALUE
        out.append(p)
    return out


def calibration_levels(points: list) -> list:
    """Regroupe les points INCLUS par concentration : moyenne, écart-type ddof = 1, n."""
    by_c: dict = {}
    for p in points:
        if p.included and np.isfinite(p.y):
            by_c.setdefault(p.concentration, []).append(p.y)
    levels = []
    for c in sorted(by_c):
        ys = np.asarray(by_c[c], dtype=float)
        n = int(ys.size)
        std = float(np.std(ys, ddof=1)) if n >= 2 else float("nan")
        levels.append(CalLevel(concentration=float(c), log_c=float(np.log10(c)), mean=float(ys.mean()),
                               std=std, n=n, note=MSG_SINGLE_REPLICATE if n == 1 else ""))
    return levels


def _regress(curve: CalCurve) -> CalCurve:
    if len(curve.levels) >= MIN_POINTS_REGRESSION:
        x = np.array([lv.log_c for lv in curve.levels])
        y = np.array([lv.mean for lv in curve.levels])
        reg = stats.linregress(x, y)
        curve.slope, curve.intercept = float(reg.slope), float(reg.intercept)
        curve.r2, curve.pvalue, curve.stderr = float(reg.rvalue ** 2), float(reg.pvalue), float(reg.stderr)
    else:
        curve.message = (f"{len(curve.levels)} concentration(s) exploitable(s) : "
                         f"{MSG_REGRESSION_MIN_POINTS} (points affichés sans droite).")
    if any(lv.n == 1 for lv in curve.levels):
        curve.message = (curve.message + " " if curve.message else "") + \
            "Concentration(s) à 1 seul réplicat : sans barre d'erreur."
    return curve


def build_curves(points: list, view: str = VIEW_BIOMARKER, quantity: str = "", source: str = "") -> list:
    """Une courbe par biomarqueur (``VIEW_BIOMARKER``) ou par canal/électrode (``VIEW_ELECTRODE``)."""
    groups: dict = {}
    for p in points:
        key = (p.biomarker,) if view == VIEW_BIOMARKER else (p.biomarker, p.channel_id, p.electrode)
        groups.setdefault(key + ((p.family,) if p.family else ()), []).append(p)
    curves = []
    for key in sorted(groups):
        n_base = 1 if view == VIEW_BIOMARKER else 3
        label = key[0] if view == VIEW_BIOMARKER else f"{key[0]} — canal {key[1]} · électrode {key[2]}"
        if len(key) > n_base:
            label += f" — {key[n_base]}"
        pts = groups[key]
        curves.append(_regress(CalCurve(biomarker=key[0], label=label, quantity=quantity, source=source,
                                        levels=calibration_levels(pts), points=pts)))
    return curves


def eis_calibration(results, experiment, source: str = SOURCE_DRT, view: str = VIEW_BIOMARKER) -> list:
    """Étalonnage EIS : log10(Rct/Rct_probe) vs log10([c]), une courbe par biomarqueur ou électrode."""
    return build_curves(eis_points(results, experiment, source), view, "log10(Rct / Rct_probe)", source)


# ── Étalonnage par FAMILLE de processus (dual fit, core/process_families.py) ──────
#
# Valeur d'un réplicat = R de la famille dans le dual fit de ce réplicat (somme si deux processus
# y tombent). Référence = moyenne des R de la famille dans les réplicats « probe » de la MÊME
# électrode (à défaut : le spectre moyen probe). Si aucun réplicat d'une étape n'a de dual fit, le
# spectre MOYEN de l'étape fournit un point unique (signalé, sans barre d'erreur). Deux grandeurs :
# log10(R/R_probe) (défaut, cohérente avec l'étalonnage EIS) ou (R − R_probe)/R_probe (script
# « DRT_DUAL_FIT_BATCH »). Barres d'erreur : écart-type des réplicats (ddof = 1) COMBINÉ à
# l'incertitude propagée de la référence probe (écart-type de ses réplicats, ddof = 1).

QUANTITY_LOG = "log"
QUANTITY_REL = "relative"
FAMILY_QUANTITIES = {QUANTITY_LOG: "log10(R / R_probe)", QUANTITY_REL: "(R − R_probe) / R_probe"}
SOURCE_FAMILY = "family"
REASON_FAMILY_ABSENT = "famille absente de ce spectre"
NOTE_MEAN_SPECTRUM = "spectre moyen (dual fit des réplicats non calculé)"


def _family_y(v: float, ref: float, quantity: str) -> float:
    return float(np.log10(v / ref)) if quantity == QUANTITY_LOG else float((v - ref) / ref)


def _family_dy_dref(v: float, ref: float, quantity: str) -> float:
    return -1.0 / (ref * np.log(10.0)) if quantity == QUANTITY_LOG else -v / ref ** 2


def family_points(results, experiment, tracking, quantity: str = QUANTITY_LOG) -> list:
    """Points d'étalonnage (étapes conc_i) de chaque famille d'un ``FamilyTracking``."""
    eis = results.eis
    bio_channels = {ch.id for ch in experiment.channels if ch.biomarker == tracking.biomarker}
    out = []
    for f in tracking.families:
        refs: dict = {}
        for g in eis.groups.values():
            if g.channel_id not in bio_channels or g.step != "probe":
                continue
            vals = [tracking.value(k, f.index) for k in g.replicate_keys]
            vals = [v for v in vals if np.isfinite(v) and v > 0]
            if not vals and g.mean_key:
                mv = tracking.value(g.mean_key, f.index)
                vals = [mv] if np.isfinite(mv) and mv > 0 else []
            refs[(g.channel_id, g.electrode)] = vals
        for g in eis.groups.values():
            if g.channel_id not in bio_channels or g.step in ("bare", "probe") or g.concentration is None:
                continue
            ref_vals = refs.get((g.channel_id, g.electrode), [])
            ref = float(np.mean(ref_vals)) if ref_vals else float("nan")
            ref_sd = float(np.std(ref_vals, ddof=1)) if len(ref_vals) > 1 else float("nan")
            reps = [eis.spectra[k] for k in g.replicate_keys if k in eis.spectra]
            have_dual = [s for s in reps if s.drt is not None and "dual_fit" in s.drt.extras]
            sources = [(s.key, s.replicate, "") for s in have_dual] or (
                [(g.mean_key, 0, NOTE_MEAN_SPECTRUM)] if g.mean_key else [])
            for key, rep, note in sources:
                v = tracking.value(key, f.index)
                sp = eis.spectra.get(key)
                p = CalPoint(biomarker=tracking.biomarker, channel_id=g.channel_id, electrode=g.electrode,
                             step=g.step, replicate=int(rep or 0), concentration=float(g.concentration), value=v,
                             reference=ref, y=float("nan"), kk_nonconform=bool(sp is not None and sp.kk_conform is False),
                             family=f.name, reference_sd=ref_sd, reason=note)
                if not np.isfinite(v):
                    p.included, p.reason = False, REASON_FAMILY_ABSENT
                elif not v > 0:
                    p.included, p.reason = False, REASON_NONPOSITIVE
                elif not np.isfinite(ref):
                    p.included, p.reason = False, REASON_NO_PROBE
                else:
                    p.y = _family_y(v, ref, quantity)
                out.append(p)
    return out


def family_calibration(results, experiment, tracking, quantity: str = QUANTITY_LOG,
                       view: str = VIEW_BIOMARKER) -> list:
    """Étalonnage par famille : une courbe par (biomarqueur | électrode) × famille."""
    if quantity not in FAMILY_QUANTITIES:
        raise ValueError(f"Grandeur d'étalonnage inconnue : {quantity!r}.")
    pts = family_points(results, experiment, tracking, quantity)
    curves = build_curves(pts, view, FAMILY_QUANTITIES[quantity], SOURCE_FAMILY)
    for c in curves:
        for lv in c.levels:
            mine = [p for p in c.points if p.included and p.concentration == lv.concentration]
            u2 = [(_family_dy_dref(p.value, p.reference, quantity) * p.reference_sd) ** 2 for p in mine
                  if np.isfinite(p.reference_sd)]
            lv.std_replicates = lv.std
            lv.std_probe = float(np.sqrt(np.mean(u2))) if u2 else float("nan")
            if np.isfinite(lv.std) and np.isfinite(lv.std_probe):
                lv.std = float(np.sqrt(lv.std ** 2 + lv.std_probe ** 2))
            if any(p.reason == NOTE_MEAN_SPECTRUM for p in mine):
                lv.note = (lv.note + " ; " if lv.note else "") + NOTE_MEAN_SPECTRUM
    return curves


def cv_calibration(results, experiment, view: str = VIEW_BIOMARKER) -> list:
    """Étalonnage CV : ΔI/I vs log10([c]), une courbe par biomarqueur ou électrode."""
    return build_curves(cv_points(results, experiment), view, "ΔI/I = (I_probe − I) / I_probe", "cv")


# ── Anciennes courbes (v2), recalculées sur les résultats v3 ─────────────────
# Valeur d'un groupe = paramètre du spectre MOYEN : Rct du fit (source « fit ») ou Rct DRT du
# moteur (pic pénultième, source « drt »). Signal = |R_probe − R_c| / |R_probe| (ou log10 R
# pour la vue log-log), une courbe par électrode, sans écart-type (un spectre moyen par groupe).

LEGACY_SIGNAL = "signal"
LEGACY_LOGLOG = "loglog"


def legacy_curves(results, experiment, source: str = SOURCE_FIT, kind: str = LEGACY_SIGNAL,
                  strict: bool = False) -> list:
    """Courbes d'étalonnage de la v2 (spectre moyen), une par canal/électrode."""
    curves = []
    for ch_id, el in results.eis.electrodes():
        ch = experiment.channel(ch_id)
        means = {g.step: results.eis.spectra.get(g.mean_key) for g in results.eis.groups.values()
                 if (g.channel_id, g.electrode) == (ch_id, el) and g.mean_key}
        kk = {g.step: g.kk_state for g in results.eis.groups.values() if (g.channel_id, g.electrode) == (ch_id, el)}

        def val(sp):
            if sp is None:
                return float("nan"), REASON_NO_FIT
            if source == SOURCE_DRT:
                return ((float(sp.drt.rct_engine), "") if sp.drt is not None and sp.drt.converged
                        else (float("nan"), REASON_DRT_MISSING))
            return eis_replicate_value(sp, SOURCE_FIT)

        ref, ref_why = val(means.get("probe"))
        pts = []
        for step, sp in means.items():
            if step in ("bare", "probe") or sp is None or sp.concentration is None:
                continue
            v, why = val(sp)
            p = CalPoint(biomarker=ch.biomarker if ch else "", channel_id=ch_id, electrode=el, step=step,
                         replicate=0, concentration=float(sp.concentration), value=v, reference=ref,
                         y=float("nan"), kk_nonconform=kk.get(step) == "non conforme")
            if why:
                p.included, p.reason = False, why
            elif not v > 0:
                p.included, p.reason = False, REASON_NONPOSITIVE
            elif strict and p.kk_nonconform:
                p.included, p.reason = False, REASON_KK_NONCONFORM
            elif kind == LEGACY_LOGLOG:
                p.y = float(np.log10(v))
            elif not (np.isfinite(ref) and ref != 0):
                p.included, p.reason = False, f"{REASON_NO_PROBE}{' (' + ref_why + ')' if ref_why else ''}"
            else:
                p.y = float(abs(ref - v) / abs(ref))
            pts.append(p)
        if not pts:
            continue
        quantity = "log10(Rct)" if kind == LEGACY_LOGLOG else "|Rct_probe − Rct_c| / Rct_probe"
        label = f"{ch.biomarker if ch else ''} — canal {ch_id} · électrode {el}"
        c = _regress(CalCurve(biomarker=ch.biomarker if ch else "", label=label, quantity=quantity, source=source,
                              levels=calibration_levels(pts), points=pts))
        c.message = c.message.replace(" Concentration(s) à 1 seul réplicat : sans barre d'erreur.", "") \
                             .replace("Concentration(s) à 1 seul réplicat : sans barre d'erreur.", "")
        curves.append(c)
    return curves
