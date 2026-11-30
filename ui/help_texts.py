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

OPTIONAL_PEAK_GLOSSARY = {
    "PFRT_p": ("Probabilité (0–1) qu'un pic existe à cette position : plus grande valeur du PFRT à "
               "±fit.drt.peaks.pfrt_window_dec décade (calcul optionnel PFRT).", "—"),
    "ensemble_stability_pct": ("Part, pondérée par leur probabilité a posteriori, des DRT de l'ensemble PFRT "
                               "(régularisation ×0,1 à ×10) qui montrent ce pic à ±stability_tol_dec décade.", "%"),
    "found_in_bayes_drt2": ("Recoupement : la DRT de bayes_drt2 a-t-elle un pic à ±match_tol_dec décade ? "
                            "(calcul optionnel, exige CmdStan)", "oui / non"),
}

DUAL_CANDIDATE_GLOSSARY = {
    "num_peaks": ("Q : nombre de processus (éléments de Havriliak-Negami) du modèle candidat.", "—"),
    "llh": ("Log-vraisemblance : qualité d'ajustement, augmente TOUJOURS avec Q.", "—"),
    "bic": ("Critère d'information bayésien k·ln(n) − 2·ln(L) : PLUS BAS = plus plausible ; chaque "
            "paramètre ajouté coûte ln(n), ce qui favorise les modèles simples.", "—"),
    "lml": ("Log-vraisemblance marginale (évidence bayésienne) : PLUS HAUT = plus plausible ; pénalise la "
            "complexité automatiquement (rasoir d'Occam).", "—"),
    "lml-bic": ("Combinaison de LML et BIC utilisée par hybrid-drt : PLUS HAUT = plus plausible.", "—"),
    "B_bic": ("Facteur de Bayes normalisé selon BIC : 1 = modèle le plus plausible ; 0,01 = 100 fois moins.", "—"),
    "B_lml": ("Facteur de Bayes normalisé selon LML.", "—"),
    "B_lml-bic": ("Facteur de Bayes normalisé selon LML-BIC.", "—"),
    "is_best": ("Modèle retenu selon fit.drt.dual_fit.criterion.", "booléen"),
}

DUAL_PROCESS_GLOSSARY = {
    "Process": ("Numéro du processus, par τ0 croissant (1 = le plus rapide).", "—"),
    "element": ("Élément(s) du modèle ; « HN1+HN2 » = deux éléments à moins de merge_dec décade fusionnés "
                "(un même processus coupé en deux par l'ajustement).", "—"),
    "tau0_s": ("Constante de temps τ0 de l'élément de Havriliak-Negami Z = R/(1 + (jωτ0)^β)^α.", "s"),
    "tau_peak_s": ("Position du maximum de la γ de l'élément (≠ τ0 quand α < 1).", "s"),
    "f_peak_Hz": ("1/(2π τ_peak).", "Hz"),
    "R_Ohm": ("Résistance du processus.", "Ω"),
    "R_fraction_pct": ("Part de la somme des R de tous les processus.", "%"),
    "C_F": ("τ0 / R.", "F"),
    "alpha_asymmetry": ("α : 1 = pic symétrique, < 1 = queue vers les τ courts.", "—"),
    "beta_broadening": ("β : 1 = RC idéal (γ infiniment étroite), plus petit = pic plus large.", "—"),
    "near_ideal_RC": ("β ≥ near_ideal_beta : γ très étroite et très haute ; son aire R reste juste.", "booléen"),
    "inside_measured_range": ("τ0 entre 1/(2π f_max) et 1/(2π f_min).", "booléen"),
    "merged": ("Vrai si des éléments ont été fusionnés.", "booléen"),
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

KK_GLOSSARY = {
    "Verdict KK": ("Verdict UNIQUE du dépôt (fits.kk_validation.kk_verdict) : les résidus sont-ils de "
                   "l'ordre du bruit mesuré (structure d'erreur des réplicats) ? « — » sans niveau de bruit. "
                   "Signalé, jamais excluant.", "—"),
    "M": ("Nombre d'éléments RC du circuit de Voigt Lin-KK (τ fixés, log-espacés sur la fenêtre mesurée), "
          "choisi par le critère µ de Schönleber.", "—"),
    "µ": ("µ = 1 − Σ|R_k < 0| / Σ R_k ≥ 0 : passe sous 0,85 quand le circuit commence à suivre le bruit.", "—"),
    "RMS (%)": ("√(moyenne(r_Re² + r_Im²)/2), r = (Z − Z_KK)/|Z| : formule du script de référence.", "%"),
    "max (%)": ("Plus grand |r_Re| ou |r_Im|.", "%"),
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


KK_HOW_TO_READ = {
    "title": "ℹ️ Comment lire la validité Kramers-Kronig",
    "sections": [
        ("Ce que montre le graphique",
         "L'écart, en % de |Z|, entre le spectre mesuré et le circuit de Voigt Lin-KK qui l'approche "
         "le mieux, pour la partie réelle et la partie imaginaire, en fonction de la fréquence. Un tel "
         "circuit respecte par construction les relations de Kramers-Kronig (système linéaire, causal, "
         "stable) : ce qu'il ne peut pas reproduire n'est pas KK-cohérent."),
        ("Comment il est calculé",
         "Lin-KK (Boukamp 1995) : R0 + Σ R_k/(1 + jωτ_k) + 1/(jωC) + jωL, τ_k fixés et log-espacés, "
         "moindres carrés linéaires pondérés par 1/|Z|. Le nombre d'éléments M est choisi par le critère "
         "µ de Schönleber (2014) : on retient le début de la DERNIÈRE plage où µ < 0,85 (le script de "
         "référence s'arrête au premier franchissement, M y est un peu plus petit)."),
        ("Comment le lire",
         "Des résidus petits et répartis au hasard autour de 0 : données KK-cohérentes. Une TENDANCE "
         "(résidus de même signe sur une plage de fréquences, en S, en marche) signe une violation : "
         "dérive du système pendant la mesure, non-linéarité, changement de calibre de l'appareil."),
        ("Ce qu'il faut surveiller",
         "Le verdict ne vient PAS d'un seuil fixe sur la RMS. Il compare chaque résidu au bruit mesuré "
         "sur les réplicats du groupe (structure d'erreur d'Orazem) et compte les points hors de ±2σ. "
         "Exemple mesuré : un saut de 2 % sous 10 Hz laisse la RMS à 0,30 % (« conforme » au seuil "
         "de 1 % du script) mais est déclaré NON conforme par ce test. À l'inverse, une RMS de 1,5 % "
         "peut être conforme si le spectre est très bruité."),
        ("Limites",
         "Sans au moins 3 réplicats, le niveau de bruit est inconnu et aucun verdict n'est rendu. Un "
         "RC idéal (Debye) étroit est mal décrit par une grille de τ fixés : petits résidus "
         "oscillants sans violation réelle. Le verdict est signalé, jamais excluant : le spectre reste "
         "analysé."),
    ],
}


OPTIONAL_HOW_TO_READ = {
    "title": "ℹ️ Comment lire les calculs optionnels (PFRT, dual fit, recoupement)",
    "sections": [
        ("Ce que montrent ces calculs",
         "Trois façons de juger si les pics de la DRT sont réels : le PFRT donne une probabilité "
         "d'existence de chaque pic ; le dual fit cherche combien de processus distincts les données "
         "justifient vraiment ; le recoupement vérifie qu'un second moteur (bayes_drt2) trouve les "
         "mêmes pics."),
        ("Comment ils sont calculés",
         "PFRT (Huang et al.) : 11 ajustements hybrid-drt avec une régularisation multipliée de 0,1 à "
         "10, chacun pondéré par sa probabilité a posteriori ; dans chacun, les pics sont cherchés dans "
         "la courbure et probabilisés ; PFRT(τ) en est la moyenne pondérée. Dual fit : modèles discrets "
         "à Q = 1, 2, 3… éléments de Havriliak-Negami construits à partir de la DRT, classés par facteurs "
         "de Bayes (BIC par défaut). Ces calculs refont leur propre ajustement hybrid-drt : ils sont "
         "possibles même si la DRT principale vient de bayes_drt2."),
        ("Comment les lire",
         "PFRT_p proche de 1 et ensemble_stability_pct élevé : pic robuste. PFRT_p faible : pic "
         "probablement créé par le bruit ou la régularisation. Dual fit : un facteur de Bayes B < 0,05 "
         "écarte nettement un modèle ; deux modèles à B proches de 1 = choix incertain du nombre de "
         "processus."),
        ("Ce qu'il faut surveiller",
         "Un processus « near_ideal_RC » a une γ très étroite (pic coupé sur le graphique) mais une aire "
         "juste. Des éléments fusionnés (merged) signalent un processus que l'ajustement a coupé en deux."),
        ("Limites",
         "Calculés par défaut sur les spectres MOYENS (les réplicats sur demande). Le recoupement exige "
         "CmdStan. Les durées annoncées sont des estimations, mesurées ensuite dans la session."),
    ],
}

