"""Load YAML configuration and validate with Pydantic."""

import os
from typing import Optional, Union

import yaml
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class CircuitParameterSettings(BaseModel):
    """Guess et bornes d'UN paramètre du circuit (``None`` = non borné de ce côté)."""

    initial: float
    lower: Optional[float] = None
    upper: Optional[float] = None
    scale: Optional[float] = None


_DEFAULT_CIRCUIT = (
    "Re + parallel(Re_prime + parallel(R(Rct) + ZD_bounded(R_D, tau_d), Q(Qdl, alpha)), C(Cb))"
)


def _default_circuit_parameters() -> dict:
    return {
        "Re": CircuitParameterSettings(initial=100.0, lower=0.0, upper=1e5),
        "Re_prime": CircuitParameterSettings(initial=50.0, lower=0.0, upper=1e5),
        "Rct": CircuitParameterSettings(initial=1500.0, lower=0.0, upper=1e9),
        "R_D": CircuitParameterSettings(initial=300.0, lower=0.0, upper=1e7),
        "tau_d": CircuitParameterSettings(initial=0.2, lower=1e-6, upper=1e4),
        "Qdl": CircuitParameterSettings(initial=5e-6, lower=0.0, upper=1e-2),
        "alpha": CircuitParameterSettings(initial=0.8, lower=0.3, upper=1.0),
        "Cb": CircuitParameterSettings(initial=3e-9, lower=0.0, upper=1e-3),
    }


class CircuitSettings(BaseModel):
    """Circuit ajusté par le fit Orazem — valeurs PAR DÉFAUT proposées par l'UI.

    La validation (expression sûre, paramètres couverts exactement, bornes cohérentes)
    est faite par ``fits.orazem_fit.compile_circuit_fit`` avant toute analyse : la
    config ne fait que transporter la saisie.
    """

    expression: str = _DEFAULT_CIRCUIT
    target_param: str = "Rct"
    parameters: dict[str, CircuitParameterSettings] = Field(
        default_factory=_default_circuit_parameters)


class HybDRTEngineSettings(BaseModel):
    # Réglages du moteur hybrid-drt (drt/engine_hybdrt.py, fit.drt.engine = hybdrt). Valeurs
    # = défauts du moteur (DEFAULT_*, justifiés dans drt/engine_hybdrt.py et drt/PROVENANCE.md
    # §6) : tests/test_config.py garde cette égalité. Clé inconnue refusée.
    model_config = ConfigDict(extra="forbid")

    nonneg: bool = True
    max_iter: int = 200          # itérations QPHB (amont : 50, non convergé sur Randles)
    n_tau: int = 2000            # points de la grille τ d'évaluation
    extend_decades: float = 1.0  # grille τ prolongée de N décades au-delà de la fenêtre mesurée


class PeakLabelSettings(BaseModel):
    # Étiquette physique d'un pic de γ(τ), attribuée par PLAGE de τ (s), pas par rang.
    model_config = ConfigDict(extra="forbid")

    tau_min: float
    tau_max: float
    name: str


class DRTPeakSettings(BaseModel):
    # Analyse de TOUS les pics de γ(τ) (core/drt_peaks.py), post-traitement indépendant du
    # moteur ; défauts = core.drt_peaks.PeakSettings (tests/test_config.py garde l'égalité).
    # Unités physiques : décades de τ, fractions de max γ. Clé inconnue refusée.
    model_config = ConfigDict(extra="forbid")

    method: str = "auto"             # auto : courbure (hybrid-drt) sinon maxima ; maxima : toujours
    prominence: float = 0.03         # détection par maxima : proéminence ≥ 3 % de max γ
    distance_dec: float = 0.25       # détection par maxima : pics distants d'au moins 0,25 décade
    edge_frac: float = 0.01          # borne extérieure : γ < 1 % de la hauteur du pic
    snap_dec: float = 0.15           # pic de courbure aimanté sur un maximum à ±0,15 décade
    stability_tol_dec: float = 0.15  # pic « retrouvé » dans une autre DRT de la même mesure
    match_tol_dec: float = 0.30      # appariement des pics réplicats ↔ moyenne
    pfrt_window_dec: float = 0.15    # probabilité PFRT d'un pic : max à ±0,15 décade
    labels: list[PeakLabelSettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self):
        from core.drt_peaks import PeakSettings     # mêmes règles que le calcul (source unique)

        PeakSettings(**{k: v for k, v in self.model_dump().items() if k != "labels"},
                     labels=tuple((lb.tau_min, lb.tau_max, lb.name) for lb in self.labels))
        return self


class PFRTSettings(BaseModel):
    # PFRT d'ensemble (hybrid-drt, calcul OPTIONNEL lancé depuis l'onglet DRT) : facteurs de
    # régularisation = logspace(log10_min, log10_max, n_factors). Défaut amont : 10⁻¹…10¹, 11.
    model_config = ConfigDict(extra="forbid")

    log10_min: float = -1.0
    log10_max: float = 1.0
    n_factors: int = 11


class DualFitSettings(BaseModel):
    # Dual fit (hybrid-drt, calcul OPTIONNEL) : critère de choix du nombre de processus
    # (bic : conservateur, défaut ; lml ; lml-bic), fusion des éléments à moins de merge_dec
    # décade (un processus coupé en deux), seuil β du « quasi RC idéal ».
    model_config = ConfigDict(extra="forbid")

    criterion: str = "bic"
    merge_dec: float = 0.10
    near_ideal_beta: float = 0.98


class ManualFamilySettings(BaseModel):
    # Famille de processus définie à la main : fenêtre de τ0 (s) nommée.
    model_config = ConfigDict(extra="forbid")

    name: str
    tau_min: float
    tau_max: float


class FamiliesSettings(BaseModel):
    # Familles de processus (core/process_families.py) : le même processus du dual fit suivi
    # d'une étape à l'autre. Automatiques (manual vide) : appariement un-à-un à ±tol_dec décade
    # de la dernière position connue ; manuelles : fenêtres de τ0 nommées.
    model_config = ConfigDict(extra="forbid")

    tol_dec: float = 0.25
    exclude_out_of_range: bool = True
    manual: list[ManualFamilySettings] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self):
        from core.process_families import FamilySettings     # mêmes règles que le calcul

        FamilySettings(tol_dec=self.tol_dec, exclude_out_of_range=self.exclude_out_of_range,
                       manual=tuple((m.name, m.tau_min, m.tau_max) for m in self.manual))
        return self


#: Moteurs DRT reconnus (drt/engine.py : ENGINES) — dupliqués ici pour que la validation de la
#: config n'importe pas le moteur ; tests/test_config.py garde l'égalité.
DRT_ENGINES = ("bayes_drt2", "hybdrt")


class DRTSettings(BaseModel):
    # DRT du pipeline (drt/engine.py, façade), sur chaque réplicat brut ET la moyenne de
    # chaque groupe. Moteur choisi par `engine` :
    #   * bayes_drt2 (défaut) : 'optimize' (MAP, aperçu ~1 s) ou 'sample' (HMC, diagnostics
    #     de convergence et intervalles, plusieurs minutes par spectre) — réglages À PLAT
    #     ci-dessous (inchangés : anciennes configs et archives restent valides) ;
    #   * hybdrt : hybrid-drt (QPHB, ~0,3 s/spectre, bande de crédibilité) — réglages dans
    #     le sous-bloc `hybdrt`. `mode` et les réglages HMC/L-BFGS ne s'y appliquent pas.
    # La grille τ de bayes_drt2 n'est PAS configurée ici : il la construit depuis les
    # fréquences mesurées.
    #
    # Les réglages d'inversion ci-dessous reprennent À L'IDENTIQUE les défauts de
    # drt/engine_bayes.py (DEFAULT_*, justifiés dans drt/VALIDATION_REGLAGES.md) :
    # tests/test_config.py garde cette égalité. Les omettre = ces défauts.
    # Clé inconnue = ValidationError (extra='forbid') : une faute de frappe ne doit
    # pas être ignorée en silence. Ni tau_min ni tau_max n'existent : le moteur ne les lit pas.
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    engine: str = "bayes_drt2"
    hybdrt: HybDRTEngineSettings = Field(default_factory=HybDRTEngineSettings)
    peaks: DRTPeakSettings = Field(default_factory=DRTPeakSettings)
    pfrt: PFRTSettings = Field(default_factory=PFRTSettings)
    dual_fit: DualFitSettings = Field(default_factory=DualFitSettings)
    families: FamiliesSettings = Field(default_factory=FamiliesSettings)
    mode: str = "optimize"

    @model_validator(mode="after")
    def _optional_valid(self):
        from core.drt_optional import OptionalSettings     # mêmes règles que le calcul (source unique)

        OptionalSettings.from_config({"fit": {"drt": {"pfrt": self.pfrt.model_dump(),
                                                      "dual_fit": self.dual_fit.model_dump()}}})
        return self
    nonneg: bool = True
    init_from_ridge: bool = True
    random_seed: int = 1234
    chains: int = 4             # HMC seulement
    warmup: int = 500           # HMC seulement
    samples: int = 2000         # HMC seulement
    adapt_delta: float = 0.99   # HMC seulement
    max_iter: int = 50000       # L-BFGS ('optimize') seulement
    # Fenêtre de τ (s) où chercher le pic PRINCIPAL de γ(τ) dont l'aire donne Rct_DRT
    # (core/drt_peak.py, v3). Post-traitement de γ : n'est PAS transmise au moteur.
    tau_window: list[float] = Field(default_factory=lambda: [1.0e-5, 1.0e-1])

    @field_validator("tau_window")
    @classmethod
    def _tau_window_valid(cls, v: list) -> list:
        if len(v) != 2 or not (0 < v[0] < v[1]):
            raise ValueError(f"fit.drt.tau_window doit valoir [tau_min, tau_max] avec 0 < tau_min < tau_max "
                             f"(reçu {v!r})")
        return [float(v[0]), float(v[1])]

    @field_validator("engine")
    @classmethod
    def _engine_valid(cls, v: str) -> str:
        if v not in DRT_ENGINES:
            raise ValueError(f"fit.drt.engine doit valoir l'un de {DRT_ENGINES} (reçu {v!r})")
        return v

    @field_validator("mode")
    @classmethod
    def _mode_valid(cls, v: str) -> str:
        if v not in ("optimize", "sample"):
            raise ValueError(f"fit.drt.mode doit valoir 'optimize' ou 'sample' (reçu {v!r})")
        return v


class ErrorStructureSettings(BaseModel):
    """Structure d'erreur d'Orazem — caractérisée par le measurement model
    (``core/measurement_model.py``) sur les réplicats de CHAQUE groupe, à chaque
    analyse. Aucun coefficient n'est persisté ni relu (AUDIT.md ERR-2).

    - min_replicates : nombre minimal de réplicats pour caractériser (≥ 3 recommandé).
    """

    min_replicates: int = 3

    @field_validator("min_replicates")
    @classmethod
    def _min_rep_valid(cls, v: int) -> int:
        if v < 2:
            raise ValueError(f"error_structure.min_replicates doit être ≥ 2 (reçu {v})")
        return v


class FitSettings(BaseModel):
    # Pondération UNIQUE : structure d'erreur d'Orazem (core/measurement_model.py).
    error_structure: ErrorStructureSettings = Field(
        default_factory=ErrorStructureSettings
    )
    n_freqs_parasites: list = Field(default_factory=lambda: [50.0, 100.0])
    tol_parasites: float = 3.0
    max_iter: int = 10000
    circuit: CircuitSettings = Field(default_factory=CircuitSettings)
    drt: DRTSettings = Field(default_factory=DRTSettings)


class AcquisitionSettings(BaseModel):
    # Bornes de la plage de balayage EIS, utilisées pour reconstruire l'axe
    # fréquence des fichiers EC-Lab qui n'exportent QUE Re(Z)/-Im(Z) (pas de
    # colonne fréquence). Balayage logarithmique fixe f_max → f_min (HF→BF).
    f_max_hz: float = 1.0e6
    f_min_hz: float = 0.1


class CVSettings(BaseModel):
    """Extraction du courant de pic CV (core/cv.py).

    - peak_window_V : fenêtre de potentiel (V) où chercher le maximum de I sur la branche
      ANODIQUE (E croissant) du cycle retenu ;
    - cycle : cycle conservé au nettoyage — "last" (défaut), "first" ou un numéro (1, 2…).
    """

    model_config = ConfigDict(extra="forbid")

    peak_window_V: list[float] = Field(default_factory=lambda: [0.0, 0.25])
    cycle: Union[int, str] = "last"

    @field_validator("peak_window_V")
    @classmethod
    def _window_valid(cls, v: list) -> list:
        if len(v) != 2 or not v[0] < v[1]:
            raise ValueError(f"cv.peak_window_V doit valoir [E_min, E_max] avec E_min < E_max (reçu {v!r})")
        return [float(v[0]), float(v[1])]

    @field_validator("cycle")
    @classmethod
    def _cycle_valid(cls, v):
        if isinstance(v, str) and v not in ("last", "first"):
            raise ValueError(f"cv.cycle doit valoir 'last', 'first' ou un entier ≥ 1 (reçu {v!r})")
        if isinstance(v, int) and v < 1:
            raise ValueError(f"cv.cycle doit être ≥ 1 (reçu {v})")
        return v


class AnalysisSettings(BaseModel):
    """Calcul en arrière-plan (core/background.py).

    - max_workers : nombre de processus ; None = os.cpu_count() − 1 (minimum 1).
    """

    model_config = ConfigDict(extra="forbid")

    max_workers: Optional[int] = None


class AppSettings(BaseModel):
    acquisition: AcquisitionSettings = Field(default_factory=AcquisitionSettings)
    fit: FitSettings = Field(default_factory=FitSettings)
    cv: CVSettings = Field(default_factory=CVSettings)
    analysis: AnalysisSettings = Field(default_factory=AnalysisSettings)


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "default.yaml"


def load_config(path: Path = _DEFAULT_CONFIG_PATH) -> AppSettings:
    """Load YAML config file and validate with Pydantic.

    Args:
        path: Path to YAML config file.

    Returns:
        Validated AppSettings instance.
    """
    if not path.exists():
        return AppSettings()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return AppSettings.model_validate(raw)


def config_to_dict(settings: AppSettings) -> dict:
    """Convert AppSettings to a plain dict for use in fits and pipeline.

    Args:
        settings: AppSettings instance.

    Returns:
        Nested dict matching the YAML structure.
    """
    return settings.model_dump()


# ─────────────────────────────────────────────────────────────────────────────
# Données utilisateur persistantes (v3) — HORS du dossier de l'application
# ─────────────────────────────────────────────────────────────────────────────

#: Variable d'environnement qui force le dossier des données utilisateur (tests, usages avancés).
USER_DATA_ENV = "EIS_USER_DATA_DIR"
#: Nom du dossier extrait par launch.bat : le code y est REMPLACÉ à chaque mise à jour.
LAUNCHER_APP_DIRNAME = "eis_app"


def app_root() -> Path:
    """Dossier racine du code de l'application (celui qui contient app.py)."""
    return Path(__file__).resolve().parent.parent


def user_data_dir(root: Optional[Path] = None) -> Path:
    """Dossier des données utilisateur persistantes (``biomarkers.json``…).

    launch.bat ré-extrait le code dans ``eis_app/`` à chaque mise à jour : rien de
    persistant ne doit y vivre. Quand l'application tourne depuis ``<lanceur>/eis_app/``,
    les données vont dans ``<lanceur>/user_data/`` (à côté de launch.bat) ; sinon (clone de
    développement) dans ``<dépôt>/user_data/`` (ignoré par git).

    Args:
        root: racine du code (défaut : :func:`app_root`) — paramétrable pour les tests.
    """
    forced = os.environ.get(USER_DATA_ENV)
    if forced:
        return Path(forced)
    root = Path(root) if root is not None else app_root()
    if root.name.lower() == LAUNCHER_APP_DIRNAME:
        return root.parent / "user_data"
    return root / "user_data"
