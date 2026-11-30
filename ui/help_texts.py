"""Textes d'aide de l'analyse DRT — SOURCE UNIQUE (interface et rapport HTML).

Chaînes pures, sans import Streamlit ni calcul : la page Analyse les affiche dans des menus
déroulants (« ℹ️ Comment lire… »), ``exports/report_html.py`` les reprend en sections
repliables. Les glossaires de colonnes reprennent les feuilles ``DESC_*`` du script de référence
« NEW_Spyder_Bayesian_TRULY_COMPLETE_DRT_PFRT », traduites, et nomment chaque colonne EXACTEMENT
comme les tables (``core/drt_peaks.py`` : ``PEAK_COLUMNS``, ``REPRODUCIBILITY_COLUMNS``) —
``tests/test_help_texts.py`` vérifie qu'aucune colonne n'est sans explication.
"""

from __future__ import annotations

# ─────────────────────────────────────────────────────────────────────────────
# Glossaires de colonnes : {colonne: (signification, unité)}
# ─────────────────────────────────────────────────────────────────────────────

PEAK_GLOSSARY = {
    "Peak": ("Numéro du pic, par τ croissant (1 = le plus rapide).", "—"),
    "Label": ("Étiquette physique attribuée par PLAGE de τ (fit.drt.peaks.labels), sinon « Pic k ».", "—"),
    "tau_peak_s": ("Temps de relaxation au sommet du pic.", "s"),
    "f_peak_Hz": ("Fréquence caractéristique f = 1/(2πτ) du pic.", "Hz"),
    "gamma_peak_Ohm": ("Hauteur γ(τ) au sommet du pic.", "Ω"),
    "tau_left_bound_s": ("Borne gauche d'intégration : vallée avec le pic voisin, point de plus forte "
                         "courbure pour un épaulement, ou γ < edge_frac × hauteur côté extérieur.", "s"),
    "tau_right_bound_s": ("Borne droite d'intégration (mêmes règles que la borne gauche).", "s"),
    "R_peak_Ohm": ("Résistance du pic = ∫ γ d ln τ entre ses bornes (l'aire colorée du graphique).", "Ω"),
    "R_peak_fraction_pct": ("Part de R_pol (aire totale de γ) portée par ce pic.", "%"),
    "C_peak_F": ("Capacité équivalente d'un RC idéal : τ_pic / R_pic.", "F"),
    "R_fit_Ohm": ("R de la branche RC du fit de Voigt R∞ + jωL + Σ R/(1 + jωτ), τ fixés aux pics. "
                  "Proche de R_peak si le pic est bien isolé ; s'en écarte quand des pics se recouvrent "
                  "ou qu'un pic est très large (une branche RC idéale décrit mal un arc dispersé).", "Ω"),
    "C_fit_F": ("C = τ_pic / R_fit.", "F"),
    "inside_measured_range": ("Faux : le pic est hors de la fenêtre mesurée [1/(2π f_max) ; 1/(2π f_min)], "
                              "donc extrapolé — à interpréter avec prudence.", "booléen"),
    "gamma_peak_lo95_Ohm": ("Borne basse de l'intervalle de crédibilité à 95 % de γ au sommet du pic "
                            "(hybrid-drt, ou bayes_drt2 en mode sample).", "Ω"),
    "gamma_peak_hi95_Ohm": ("Borne haute de l'intervalle de crédibilité à 95 % de γ au sommet du pic.", "Ω"),
}

PEAK_TABLE_SUMMARY_GLOSSARY = {
    "R_pol": ("Résistance de polarisation = ∫ max(γ, 0) d ln τ sur toute la grille τ.", "Ω"),
    "R_pol_peaks_sum": ("Somme des R_peak de tous les pics.", "Ω"),
    "R_pol_outside_peaks": ("R_pol − Σ R_peak : petites queues et bosses hors des bornes de tous les pics.", "Ω"),
    "R_inf_Ohm": ("R∞ (résistance série haute fréquence) du fit de Voigt.", "Ω"),
    "L_H": ("Inductance série du fit de Voigt (peut être négative : artefact de câblage).", "H"),
    "rms_rel": ("Erreur relative RMS du fit de Voigt, √mean(|Z − Ẑ|²/|Z|²).", "—"),
}

REPRODUCIBILITY_GLOSSARY = {
    "Peak": ("Numéro du pic dans la DRT du spectre MOYEN du groupe.", "—"),
    "Label": ("Étiquette du pic (voir la table des pics).", "—"),
    "tau_peak_avg_s": ("τ du pic dans la DRT du spectre moyen.", "s"),
    "R_peak_avg_Ohm": ("R du pic dans la DRT du spectre moyen.", "Ω"),
    "found_in_files": ("Dans combien de réplicats ce pic est retrouvé (pic le plus proche à "
                       "±fit.drt.peaks.match_tol_dec décade).", "n/N"),
    "tau_mean_files_s": ("Moyenne géométrique des τ retrouvés dans les réplicats.", "s"),
    "tau_std_files_dec": ("Écart-type des log10 τ retrouvés (ddof = 1) ; vide avec un seul réplicat.", "décade"),
    "R_mean_files_Ohm": ("Moyenne des R du pic dans les réplicats.", "Ω"),
    "R_std_files_Ohm": ("Écart-type des R entre réplicats (ddof = 1) ; vide avec un seul réplicat.", "Ω"),
    "R_CV_files_pct": ("Coefficient de variation R_std / R_mean.", "%"),
}

# ─────────────────────────────────────────────────────────────────────────────
# Menus « Comment lire… » : titre, puis paragraphes (Markdown)
# ─────────────────────────────────────────────────────────────────────────────

PEAKS_HOW_TO_READ = {
    "title": "ℹ️ Comment lire la table des pics",
    "sections": [
        ("Ce que montre la table",
         "Un pic de γ(τ) par ligne : sa position τ (ou f = 1/(2πτ)), sa hauteur, ses bornes "
         "d'intégration et sa résistance R_peak = ∫ γ d ln τ entre ces bornes. La somme des R_peak "
         "plus ce qui reste hors des pics redonne R_pol, l'aire totale de γ."),
        ("Comment elle est calculée",
         "Avec hybrid-drt, les pics sont cherchés dans la COURBURE de γ (un épaulement sans maximum "
         "propre devient un pic), puis placés sur le sommet voisin s'il existe. Sinon (bayes_drt2, ou "
         "fit.drt.peaks.method = maxima), ce sont les maxima locaux de γ. Entre deux pics, la borne est "
         "la vallée ; sans vallée, le point de plus forte courbure. Côté extérieur, le flanc est suivi "
         "jusqu'à γ < 1 % de la hauteur du pic. Le fit RC (Voigt) recalcule une résistance par pic "
         "directement sur l'impédance, τ fixés aux pics."),
        ("Comment la lire",
         "R_peak et R_fit proches : pic bien isolé, résistance fiable. inside_measured_range = Faux : "
         "pic extrapolé hors des fréquences mesurées, ne pas l'interpréter physiquement. C_peak "
         "(τ/R) donne un ordre de grandeur de capacité : double couche (µF/cm²) ou couche bloquante."),
        ("Ce qu'il faut surveiller",
         "Un arc très dispersé (CPE, α < 0,9) peut être découpé en plusieurs pics par la recherche "
         "dans la courbure : c'est alors la SOMME de ces pics qui a un sens (ou passer "
         "fit.drt.peaks.method à maxima). Un grand R_pol_outside_peaks signale des queues non "
         "attribuées. Un pic sans intervalle de crédibilité étroit est peu contraint par les données."),
        ("Limites",
         "Les bornes sont une convention de partage de l'aire entre pics qui se recouvrent : la "
         "somme est robuste, la répartition l'est moins. Un RC idéal (Debye) donne un pic très "
         "étroit que la régularisation élargit."),
    ],
}

REPRODUCIBILITY_HOW_TO_READ = {
    "title": "ℹ️ Comment lire la reproductibilité entre réplicats",
    "sections": [
        ("Ce que montre la table",
         "Pour chaque pic de la DRT du spectre MOYEN du groupe : dans combien de réplicats il est "
         "retrouvé, et la dispersion de sa position et de sa résistance d'un réplicat à l'autre."),
        ("Comment elle est calculée",
         "Pour chaque réplicat, on prend son pic le plus proche du pic de la moyenne ; il compte s'il "
         "est à moins de fit.drt.peaks.match_tol_dec décade (0,30 par défaut). Écarts-types avec "
         "ddof = 1."),
        ("Comment la lire",
         "found_in_files = N/N et un CV de quelques % : processus reproductible. Un pic retrouvé dans "
         "une partie seulement des réplicats est fragile (bruit, dérive entre mesures)."),
        ("Limites",
         "L'appariement n'est pas un-à-un : deux pics de la moyenne proches peuvent prendre le même "
         "pic d'un réplicat. Avec un seul réplicat retrouvé, aucun écart-type n'est donné."),
    ],
}


def glossary_rows(glossary: dict) -> list:
    """Glossaire en lignes de tableau ``{"Colonne", "Signification", "Unité"}``."""
    return [{"Colonne": k, "Signification": v[0], "Unité": v[1]} for k, v in glossary.items()]


def how_to_read_markdown(text: dict) -> str:
    """Un menu « Comment lire… » en Markdown (une sous-partie en gras par section)."""
    return "\n\n".join(f"**{title}.** {body}" for title, body in text["sections"])
