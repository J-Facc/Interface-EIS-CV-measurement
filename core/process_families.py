"""Familles de processus : le MÊME processus suivi d'une étape à l'autre (v4) — logique pure.

Reprise de ``build_families`` du script de référence « DRT_DUAL_FIT_BATCH_TAU_DISPERSION ».
Entrée : les processus du dual fit (``core.drt_optional.dual_process_rows``, doublons fusionnés)
des spectres d'un biomarqueur. Aucun import Streamlit, aucun calcul de DRT ni de dual fit.

Familles AUTOMATIQUES (``fit.drt.families.manual`` vide)
---------------------------------------------------------
Pour chaque électrode du biomarqueur, étape par étape dans l'ordre bare → probe → conc_1 → …, les
processus du SPECTRE MOYEN sont appariés UN-À-UN (``scipy.optimize.linear_sum_assignment``, coût
|Δ log10 τ0|) aux familles déjà connues, en comparant à la position où chaque famille a été vue
EN DERNIER sur cette électrode (à défaut, au centre de la famille) : un processus peut donc dériver
lentement d'étape en étape, et une famille peut être absente de certaines étapes. Écart maximal :
``tol_dec`` (0,25 décade) ; un processus sans famille assez proche en crée une. Les familles sont
ensuite numérotées par τ croissant (F1 = la plus rapide).

Les processus des RÉPLICATS d'une étape sont appariés un-à-un à ceux du spectre moyen de la même
étape ; un processus sans correspondant prend la famille dont le centre est le plus proche (à
``tol_dec`` près), sinon il reste « non attribué ».

Familles MANUELLES : fenêtres de τ nommées (``fit.drt.families.manual``) ; un processus hors de
toutes les fenêtres est « non attribué ».

Un processus dont τ0 est hors de la fenêtre mesurée [1/(2π f_max) ; 1/(2π f_min)] est gardé dans
les tables (« hors fenêtre ») mais n'entre dans aucune famille (``exclude_out_of_range``).

⚠ Les cas limites (deux familles à ≈ tol_dec l'une de l'autre) sont un CHOIX, pas une mesure :
à vérifier sur le graphique de dispersion des τ et à corriger par des familles manuelles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from core.drt_optional import DUAL_FIT, OptionalSettings, dual_process_rows
from core.experiment import step_sort_key

STATUS_FAMILY = "famille"
STATUS_OUT = "hors fenêtre"
STATUS_UNASSIGNED = "non attribué"
MEAN_DATASET = "moyenne"


@dataclass(frozen=True)
class FamilySettings:
    """Réglages des familles (``fit.drt.families``)."""

    tol_dec: float = 0.25
    exclude_out_of_range: bool = True
    manual: tuple = ()          # ((nom, τ_min, τ_max), …), s

    def __post_init__(self):
        if not (0.0 < float(self.tol_dec) <= 2.0):
            raise ValueError(f"fit.drt.families.tol_dec doit être dans ]0, 2] décades (reçu {self.tol_dec!r}).")
        manual = tuple((str(n), float(a), float(b)) for n, a, b in (self.manual or ()))
        for n, a, b in manual:
            if not (0 < a < b):
                raise ValueError(f"fit.drt.families.manual : plage invalide pour « {n} » ([{a}, {b}]).")
        object.__setattr__(self, "manual", manual)

    @classmethod
    def from_config(cls, config: Optional[dict]) -> "FamilySettings":
        d = dict(((((config or {}).get("fit") or {}).get("drt") or {}).get("families") or {}))
        if d.get("manual"):
            d["manual"] = tuple((m["name"], m["tau_min"], m["tau_max"]) if isinstance(m, dict) else tuple(m)
                                for m in d["manual"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["manual"] = [{"name": n, "tau_min": a, "tau_max": b} for n, a, b in self.manual]
        return d


@dataclass
class Family:
    index: int                 # 1, 2, … (F1 = τ le plus court)
    name: str
    center_log10: float
    tau_min: float
    tau_max: float
    manual: bool = False


@dataclass
class ProcessEntry:
    """Un processus du dual fit d'un spectre, avec sa famille."""

    spectrum_key: str
    channel_id: int
    electrode: int
    step: str
    dataset: str               # « moyenne » ou « r1 », « r2 »…
    process: int
    tau0_s: float
    R_Ohm: float
    inside_measured_range: bool
    family: Optional[int] = None
    status: str = STATUS_UNASSIGNED

    @property
    def is_mean(self) -> bool:
        return self.dataset == MEAN_DATASET


@dataclass
class FamilyTracking:
    """Familles d'un biomarqueur et attribution de chaque processus."""

    biomarker: str
    families: list = field(default_factory=list)
    entries: list = field(default_factory=list)
    settings: FamilySettings = field(default_factory=FamilySettings)
    message: str = ""

    def family(self, index: Optional[int]) -> Optional[Family]:
        return next((f for f in self.families if f.index == index), None)

    def value(self, spectrum_key: str, family: int) -> float:
        """R (Ω) de la famille dans un spectre (somme si deux processus y tombent), NaN si absente."""
        rs = [e.R_Ohm for e in self.entries if e.spectrum_key == spectrum_key and e.family == family]
        return float(np.sum(rs)) if rs else float("nan")

    def tau0(self, spectrum_key: str, family: int) -> float:
        ts = [e.tau0_s for e in self.entries if e.spectrum_key == spectrum_key and e.family == family]
        return float(np.exp(np.mean(np.log(ts)))) if ts else float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# Appariement
# ─────────────────────────────────────────────────────────────────────────────

def match_one_to_one(lt_proc, lt_ref, tol: float) -> dict:
    """Appariement un-à-un (log10 τ) à coût minimal ; seules les paires à ≤ ``tol`` comptent.

    Retourne {indice processus: indice référence}.
    """
    if len(lt_proc) == 0 or len(lt_ref) == 0:
        return {}
    cost = np.abs(np.subtract.outer(np.asarray(lt_proc, float), np.asarray(lt_ref, float)))
    rows, cols = linear_sum_assignment(np.where(cost <= tol, cost, 1e6))
    return {int(r): int(c) for r, c in zip(rows, cols) if cost[r, c] <= tol}


def _entries_of(sp, opt: OptionalSettings, dataset: str) -> list:
    d = sp.drt.extras.get(DUAL_FIT) if sp.drt is not None else None
    if not d:
        return []
    return [ProcessEntry(spectrum_key=sp.key, channel_id=sp.channel_id, electrode=sp.electrode, step=sp.step,
                         dataset=dataset, process=int(r["Process"]), tau0_s=float(r["tau0_s"]),
                         R_Ohm=float(r["R_Ohm"]), inside_measured_range=bool(r["inside_measured_range"]))
            for r in dual_process_rows(d, opt)]


def track_families(results, experiment, biomarker: str, settings: FamilySettings = FamilySettings(),
                   opt: OptionalSettings = OptionalSettings()) -> FamilyTracking:
    """Familles des processus du dual fit pour toutes les électrodes d'un biomarqueur."""
    eis = results.eis
    channels = {ch.id for ch in experiment.channels if ch.biomarker == biomarker}
    groups = sorted((g for g in eis.groups.values() if g.channel_id in channels),
                    key=lambda g: (g.channel_id, g.electrode, step_sort_key(g.step)))
    tr = FamilyTracking(biomarker=biomarker, settings=settings)
    per_group = []                                    # (groupe, entrées moyenne, {réplicat: entrées})
    for g in groups:
        mean = eis.spectra.get(g.mean_key) if g.mean_key else None
        m_entries = _entries_of(mean, opt, MEAN_DATASET) if mean is not None else []
        reps = {}
        for k in g.replicate_keys:
            sp = eis.spectra.get(k)
            if sp is not None:
                reps[k] = _entries_of(sp, opt, sp.label)
        per_group.append((g, m_entries, reps))
        tr.entries += m_entries + [e for es in reps.values() for e in es]
    if not any(m for _g, m, _r in per_group):
        tr.message = ("Aucun dual fit sur les spectres moyens de ce biomarqueur : lancer le calcul optionnel "
                      "« Dual fit » (onglet DRT).")
        return tr

    def eligible(e: ProcessEntry) -> bool:
        if settings.exclude_out_of_range and not e.inside_measured_range:
            e.status = STATUS_OUT
            return False
        return True

    if settings.manual:
        tr.families = [Family(index=i + 1, name=n, center_log10=0.5 * (np.log10(a) + np.log10(b)), tau_min=a,
                              tau_max=b, manual=True)
                       for i, (n, a, b) in enumerate(sorted(settings.manual, key=lambda m: m[1]))]
        for e in tr.entries:
            if eligible(e):
                f = next((f for f in tr.families if f.tau_min <= e.tau0_s < f.tau_max), None)
                e.family, e.status = (f.index, STATUS_FAMILY) if f else (None, STATUS_UNASSIGNED)
        return tr

    # 1) spectres moyens, électrode par électrode, étape par étape
    members: list = []                                # par famille : [log10 τ0]
    last: list = []                                   # par famille : {électrode: log10 τ0 vu en dernier}
    for g, m_entries, _reps in per_group:
        el = (g.channel_id, g.electrode)
        procs = [e for e in m_entries if eligible(e)]
        lt = [np.log10(e.tau0_s) for e in procs]
        refs = [lst.get(el, float(np.mean(mem))) for lst, mem in zip(last, members)]
        match = match_one_to_one(lt, refs, settings.tol_dec)
        for i, e in enumerate(procs):
            if i in match:
                k = match[i]
            else:
                members.append([])
                last.append({})
                k = len(members) - 1
            members[k].append(lt[i])
            last[k][el] = lt[i]
            e.family, e.status = k, STATUS_FAMILY
    order = np.argsort([np.mean(m) for m in members])
    new_id = {int(old): new + 1 for new, old in enumerate(order)}
    for e in tr.entries:
        if e.is_mean and e.family is not None:
            e.family = new_id[e.family]
    for new, old in enumerate(order, start=1):
        m = members[old]
        c = float(np.mean(m))
        tr.families.append(Family(index=new, name=f"F{new} (τ ≈ {10 ** c:.1e} s)", center_log10=c,
                                  tau_min=float(10 ** min(m)), tau_max=float(10 ** max(m))))

    # 2) réplicats : appariés aux processus du spectre moyen de la MÊME étape
    for _g, m_entries, reps in per_group:
        ref = [e for e in m_entries if e.family is not None]
        for entries in reps.values():
            procs = [e for e in entries if eligible(e)]
            lt = [np.log10(e.tau0_s) for e in procs]
            match = match_one_to_one(lt, [np.log10(r.tau0_s) for r in ref], settings.tol_dec)
            for i, e in enumerate(procs):
                if i in match:
                    e.family = ref[match[i]].family
                else:
                    d = [abs(lt[i] - f.center_log10) for f in tr.families]
                    e.family = tr.families[int(np.argmin(d))].index if d and min(d) <= settings.tol_dec else None
                e.status = STATUS_FAMILY if e.family is not None else STATUS_UNASSIGNED
    return tr


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

FAMILY_STAT_COLUMNS = ("Famille", "Canal", "Électrode", "Étape", "présente (moyenne)", "tau0_moyenne_s",
                       "R_moyenne_Ohm", "n_réplicats", "tau0_réplicats_s", "tau0_réplicats_sd_dec",
                       "R_réplicats_Ohm", "R_réplicats_sd_Ohm")


def family_stats(tracking: FamilyTracking, results, channel_id: Optional[int] = None,
                 electrode: Optional[int] = None) -> list:
    """Par famille × électrode × étape : τ0 et R du spectre moyen ; moyenne ± écart-type (ddof = 1)
    des réplicats (un seul réplicat : pas d'écart-type)."""
    eis = results.eis
    rows = []
    groups = sorted((g for g in eis.groups.values()
                     if (channel_id is None or g.channel_id == channel_id)
                     and (electrode is None or g.electrode == electrode)
                     and any(e.channel_id == g.channel_id and e.electrode == g.electrode for e in tracking.entries)),
                    key=lambda g: (g.channel_id, g.electrode, step_sort_key(g.step)))
    for f in tracking.families:
        for g in groups:
            mean_R = tracking.value(g.mean_key, f.index) if g.mean_key else float("nan")
            rep_R = np.array([tracking.value(k, f.index) for k in g.replicate_keys])
            rep_t = np.array([tracking.tau0(k, f.index) for k in g.replicate_keys])
            ok = np.isfinite(rep_R)
            n = int(ok.sum())
            rows.append({
                "Famille": f.name, "Canal": g.channel_id, "Électrode": g.electrode, "Étape": g.step,
                "présente (moyenne)": bool(np.isfinite(mean_R)),
                "tau0_moyenne_s": tracking.tau0(g.mean_key, f.index) if g.mean_key else float("nan"),
                "R_moyenne_Ohm": mean_R, "n_réplicats": n,
                "tau0_réplicats_s": float(np.exp(np.mean(np.log(rep_t[ok])))) if n else float("nan"),
                "tau0_réplicats_sd_dec": float(np.std(np.log10(rep_t[ok]), ddof=1)) if n > 1 else float("nan"),
                "R_réplicats_Ohm": float(np.mean(rep_R[ok])) if n else float("nan"),
                "R_réplicats_sd_Ohm": float(np.std(rep_R[ok], ddof=1)) if n > 1 else float("nan"),
            })
    return rows


def entry_rows(tracking: FamilyTracking, channel_id: Optional[int] = None, electrode: Optional[int] = None) -> list:
    """Tous les processus (moyennes et réplicats, hors fenêtre compris) avec leur famille."""
    out = []
    for e in sorted(tracking.entries, key=lambda e: (e.channel_id, e.electrode, step_sort_key(e.step),
                                                     not e.is_mean, e.dataset, e.tau0_s)):
        if (channel_id is not None and e.channel_id != channel_id) or (electrode is not None and e.electrode != electrode):
            continue
        f = tracking.family(e.family)
        out.append({"Canal": e.channel_id, "Électrode": e.electrode, "Étape": e.step, "Spectre": e.dataset,
                    "Processus": e.process, "tau0_s": e.tau0_s, "R_Ohm": e.R_Ohm,
                    "Dans la fenêtre mesurée": e.inside_measured_range,
                    "Famille": f.name if f else e.status})
    return out
