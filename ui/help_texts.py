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



# ─────────────────────────────────────────────────────────────────────────────
# Onglet DRT : guide global et un menu par figure (clés de FIGURE_HELP = figures des sous-onglets)
# ─────────────────────────────────────────────────────────────────────────────

DRT_GUIDE = {
    "title": "📘 Guide de lecture de la DRT",
    "sections": [
        ("τ et γ",
         "La distribution des temps de relaxation (DRT) décompose l'impédance en une infinité de "
         "processus RC élémentaires : Z(ω) = R∞ + ∫ γ(ln τ) / (1 + jωτ) d ln τ. L'axe horizontal est "
         "le temps de relaxation τ (s, échelle log ; f = 1/(2πτ)), l'axe vertical γ (Ω) dit combien de "
         "résistance relaxe autour de chaque τ."),
        ("Une aire est une résistance",
         "R = ∫ γ d ln τ : l'aire sous γ entre deux τ est la résistance des processus de cette plage. "
         "L'aire totale est R_pol, la résistance de polarisation (≈ Re(Z) basse fréquence − Re(Z) haute "
         "fréquence quand le spectre se referme). La HAUTEUR d'un pic, elle, dépend aussi de sa largeur."),
        ("Fenêtre mesurée",
         "Seuls les τ entre 1/(2π f_max) et 1/(2π f_min) sont contraints par les mesures. Au-delà "
         "(zones grisées), γ est extrapolée par la régularisation : un pic qui s'y trouve n'est pas "
         "une mesure."),
        ("Pics et épaulements",
         "Chaque pic correspond à un processus (transfert de charge, diffusion, couche…). Un épaulement "
         "(un pic sans maximum propre, collé à un autre) est un processus voisin ; hybrid-drt le détecte "
         "dans la courbure de γ."),
        ("Pseudo-pics",
         "Une DRT est un problème mal posé : la régularisation peut créer des oscillations, élargir un "
         "RC idéal, ou couper un arc dispersé (CPE) en plusieurs pics. Les outils PFRT, dual fit et la "
         "comparaison des réplicats servent à séparer les vrais processus des artefacts."),
    ],
}

FIGURE_HELP = {
    "drt": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "γ(τ) du spectre choisi, avec sa bande de crédibilité à 95 % "
             "(hybrid-drt, ou bayes_drt2 en mode sample) ; zones grisées hors de la fenêtre mesurée."),
            ("Comment il est calculé", "hybrid-drt : modèle bayésien hiérarchique (QPHB), grille de 2000 τ "
             "prolongée d'une décade de part et d'autre de la fenêtre mesurée ; bande = quantiles 2,5–97,5 % "
             "de l'approximation gaussienne a posteriori, ramenée à 0 sous la contrainte γ ≥ 0. bayes_drt2 : "
             "MAP (optimize) ou HMC (sample)."),
            ("Comment le lire", "Chaque pic est un processus ; son aire est sa résistance. Une bande étroite "
             "= γ bien contrainte par les données."),
            ("Ce qu'il faut surveiller", "Pics dans les zones grisées (extrapolés) ; bande très large autour "
             "d'un pic (pic peu contraint) ; oscillations régulières (sur-ajustement du bruit)."),
            ("Limites", "La bande ne reflète que l'incertitude du modèle, pas un biais de la régularisation ; "
             "en mode optimize de bayes_drt2, il n'y a pas de bande."),
        ],
    },
    "peaks": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "La DRT avec l'aire attribuée à chaque pic colorée, la position de "
             "chaque pic en pointillé et sa résistance R dans la légende."),
            ("Comment il est calculé", "Voir « Comment lire la table des pics » : positions par la courbure "
             "(hybrid-drt) ou par maxima, bornes à la vallée, au point de plus forte courbure (épaulement) ou "
             "à 1 % de la hauteur côté extérieur ; R = ∫ γ d ln τ entre les bornes."),
            ("Comment le lire", "Les aires colorées additionnées + la partie blanche (hors pics) = R_pol, rappelé "
             "dans le titre."),
            ("Ce qu'il faut surveiller", "Un arc large découpé en plusieurs couleurs voisines : c'est souvent UN "
             "processus dispersé (additionner leurs R, ou fit.drt.peaks.method = maxima)."),
            ("Limites", "Le partage de l'aire entre pics qui se recouvrent est une convention."),
        ],
    },
    "pfrt": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "La DRT (axe gauche) et le PFRT (axe droit) : pour chaque τ, la "
             "probabilité qu'un pic s'y trouve. Option : PFRT relatif (maximum ramené à 1, classement seul)."),
            ("Comment il est calculé", "Ensemble de 11 DRT hybrid-drt dont la régularisation va de ×0,1 à ×10, "
             "pondérées par leur probabilité a posteriori ; dans chacune, pics trouvés dans la courbure et "
             "probabilisés par l'incertitude ; PFRT = moyenne pondérée (Huang et al.)."),
            ("Comment le lire", "Un pic de la DRT sous un PFRT proche de 1 est robuste ; un pic sous un PFRT "
             "faible est probablement un artefact (bruit, régularisation)."),
            ("Ce qu'il faut surveiller", "Des pics du PFRT là où la DRT n'en montre pas (épaulements) ; un "
             "PFRT faible sur un pic utilisé pour l'étalonnage."),
            ("Limites", "Probabilité conditionnelle au modèle (forme de la régularisation, structure "
             "d'erreur) ; la DRT n'a de bande que si elle vient du même ajustement hybrid-drt."),
        ],
    },
    "pfrt_ensemble": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Les 11 DRT de l'ensemble PFRT, colorées par la force de "
             "régularisation (faible = DRT détaillée, forte = DRT lissée)."),
            ("Comment il est calculé", "Même spectre, même modèle hybrid-drt ; seule la force de "
             "régularisation change (× 1/facteur, facteurs logspace(−1, 1, 11))."),
            ("Comment le lire", "Un pic présent dans toutes les couleurs est robuste ; un pic qui n'apparaît "
             "qu'aux faibles régularisations peut être du bruit suivi par le modèle."),
            ("Ce qu'il faut surveiller", "Des pics qui fusionnent quand la régularisation augmente : la "
             "séparation des deux processus est fragile."),
            ("Limites", "Toutes les courbes n'ont pas le même poids : voir le graphique de sensibilité."),
        ],
    },
    "pfrt_sensitivity": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Les mêmes DRT, colorées et épaissies selon leur poids a "
             "posteriori relatif (1 = l'ajustement le plus plausible)."),
            ("Comment il est calculé", "Poids = vraisemblance marginale × loi a priori sur ln(facteur) "
             "(défauts amont de hybrid-drt : moyenne −4, écart-type 0,5, facteur effectif 0,5)."),
            ("Comment le lire", "Les courbes épaisses dominent le PFRT ; si elles se ressemblent, la DRT est "
             "peu sensible à la régularisation."),
            ("Ce qu'il faut surveiller", "Plusieurs courbes de poids élevé très différentes : DRT mal "
             "déterminée, interpréter les détails avec prudence."),
            ("Limites", "Les poids dépendent de la loi a priori choisie par hybrid-drt."),
        ],
    },
    "bayes_factors": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Pour chaque modèle discret à Q processus, son facteur de Bayes "
             "normalisé B (1 = le plus plausible) selon trois critères ; celui utilisé est en gras."),
            ("Comment il est calculé", "Dual fit hybrid-drt : modèles à Q éléments de Havriliak-Negami "
             "construits à partir de la DRT, puis comparés par BIC (k·ln n − 2 ln L), LML (évidence "
             "bayésienne) ou leur combinaison. Ajouter un processus améliore TOUJOURS l'ajustement ; le "
             "critère pénalise la complexité."),
            ("Comment le lire", "B < 0,05 : modèle nettement écarté. Le Q retenu est celui où B = 1 pour le "
             "critère utilisé."),
            ("Ce qu'il faut surveiller", "Deux Q voisins à B proches de 1, ou des critères en désaccord : le "
             "nombre de processus n'est pas tranché par les données."),
            ("Limites", "Les éléments de Havriliak-Negami sont un choix de forme ; BIC favorise les modèles "
             "simples, LML est une approximation."),
        ],
    },
    "dual_decomposition": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Le meilleur modèle du dual fit décomposé : la γ de chaque "
             "processus colorée, leur total en pointillé gris, la DRT en noir."),
            ("Comment il est calculé", "γ de chaque élément de Havriliak-Negami Z = R/(1 + (jωτ0)^β)^α du "
             "modèle retenu ; éléments à moins de 0,10 décade fusionnés."),
            ("Comment le lire", "Total proche de la DRT : la décomposition rend bien compte du spectre. τ0, R, "
             "α, β de chaque processus sont dans la table."),
            ("Ce qu'il faut surveiller", "Un processus quasi RC idéal (β ≥ 0,98) a un pic très étroit et très "
             "haut : l'axe est plafonné à 1,6 × max γ et ces pics coupés sont signalés — leur aire reste juste."),
            ("Limites", "Un processus hors de la fenêtre mesurée (voir la table) n'est pas une mesure."),
        ],
    },
    "fits_nyquist": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Le Nyquist mesuré (points) et trois modèles : la reconstruction "
             "par la DRT, le circuit RC à τ fixés aux pics, et le circuit équivalent ajusté. Axes à la même "
             "échelle (un demi-cercle reste un demi-cercle)."),
            ("Comment il est calculé", "Reconstruction DRT : Z de la DRT ajustée. Circuit RC : R∞ + jωL + "
             "Σ R/(1 + jωτ), τ aux pics (table des pics). Circuit ajusté : fit pondéré du circuit choisi."),
            ("Comment le lire", "La RMS de chaque modèle est en légende : la DRT reproduit en général le "
             "spectre au niveau du bruit ; un circuit qui s'en écarte nettement est mal choisi."),
            ("Ce qu'il faut surveiller", "Écarts systématiques à basse fréquence (diffusion mal modélisée) "
             "ou à haute fréquence (inductance, câblage)."),
            ("Limites", "Le circuit RC à τ fixés ne décrit pas un arc dispersé (CPE) : il sert de contrôle "
             "des R des pics, pas de modèle physique."),
        ],
    },
    "fit_residuals": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Les résidus (Z − Ẑ)/|Z| en % de chaque modèle, pour la partie "
             "réelle, la partie imaginaire et le module, en fonction de la fréquence."),
            ("Comment il est calculé", "Différence point à point entre la mesure et chaque modèle du "
             "graphique de Nyquist, rapportée au module mesuré."),
            ("Comment le lire", "Des résidus au niveau du bruit (≈ 0,5–1 %) et sans tendance : modèle "
             "adéquat. Une forme en S ou en vague : un processus manque ou est mal décrit."),
            ("Ce qu'il faut surveiller", "Résidus qui croissent aux extrémités de la plage (artefacts "
             "instrumentaux, dérive) ; comparer avec les résidus Kramers-Kronig."),
            ("Limites", "Les résidus d'un modèle très flexible (DRT) peuvent être petits même pour des "
             "données non conformes : c'est le rôle du test KK."),
        ],
    },
    "kk": KK_HOW_TO_READ,
    "replicates_drt": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "La DRT de chaque réplicat, la moyenne de ces DRT ± leur "
             "écart-type, et la DRT du spectre moyen du groupe."),
            ("Comment il est calculé", "DRT des réplicats ramenées sur la grille τ du spectre moyen "
             "(interpolation en ln τ), moyenne et écart-type point par point (ddof = 1)."),
            ("Comment le lire", "Une bande étroite et des pics alignés : mesures reproductibles. La DRT du "
             "spectre moyen doit rester dans la bande."),
            ("Ce qu'il faut surveiller", "Un réplicat isolé (mesure défectueuse, dérive) ; un pic présent dans "
             "certains réplicats seulement (voir la table de reproductibilité)."),
            ("Limites", "DRT d'une moyenne ≠ moyenne des DRT (la DRT n'est pas linéaire à cause de la "
             "régularisation) ; avec un seul réplicat, pas d'écart-type."),
        ],
    },
    "replicates_nyquist": {
        "title": "ℹ️ Comment lire ce graphique",
        "sections": [
            ("Ce que montre le graphique", "Le Nyquist de chaque réplicat et du spectre moyen du groupe, "
             "axes à la même échelle."),
            ("Comment il est calculé", "Données nettoyées ; spectre moyen = moyenne point par point des "
             "réplicats (celui qu'ajuste l'analyse)."),
            ("Comment le lire", "Des arcs superposés : réplicats cohérents ; un décalage d'ensemble = "
             "changement de l'électrode entre deux mesures."),
            ("Ce qu'il faut surveiller", "Un réplicat qui dérive dans un sens régulier (r1 → r3) : système "
             "non stationnaire, le verdict KK peut le signaler."),
            ("Limites", "Graphique de contrôle : il ne quantifie rien."),
        ],
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Comparaison des étapes, suivi des processus, étalonnage par famille (phase 6)
# ─────────────────────────────────────────────────────────────────────────────

def _menu(*sections) -> dict:
    return {"title": "ℹ️ Comment lire ce graphique", "sections": list(sections)}


FIGURE_HELP.update({
    "comparison_normalized": _menu(
        ("Ce que montre le graphique", "La DRT du spectre moyen de chaque étape de l'électrode (bare, probe, "
         "concentrations), divisée par son aire (γ/R_pol) ou par sa hauteur (γ/γ_max), sur une même grille τ."),
        ("Comment il est calculé", "DRT enregistrées, interpolées en ln τ sur la plage τ commune à toutes les "
         "étapes ; R_pol = ∫ max(γ, 0) d ln τ de chaque étape."),
        ("Comment le lire", "La normalisation efface la TAILLE : on compare la FORME et la POSITION des pics. "
         "Un pic qui se déplace d'une étape à l'autre = un processus dont la cinétique change ; un pic qui "
         "apparaît = un processus nouveau (couche d'ADN, hybridation…)."),
        ("Ce qu'il faut surveiller", "La première courbe (électrode nue, en rouge) a souvent une forme très "
         "différente : c'est attendu. Des formes identiques avec des tailles différentes : seule la résistance change."),
        ("Limites", "γ/γ_max dépend de la largeur des pics ; γ/R_pol est préférable pour comparer des parts de "
         "résistance."),
    ),
    "comparison_absolute": _menu(
        ("Ce que montre le graphique", "Les mêmes DRT, en Ω. La première étape (souvent l'électrode nue, bien "
         "plus petite) peut être placée sur son propre axe à droite (pointillés)."),
        ("Comment il est calculé", "DRT enregistrées des spectres moyens, sur la grille τ commune."),
        ("Comment le lire", "La hauteur et l'aire de chaque pic sont directement comparables entre étapes "
         "(même axe) : c'est là que se voit l'effet des concentrations."),
        ("Ce qu'il faut surveiller", "Ne pas comparer la courbe de l'axe droit aux autres : son échelle diffère."),
        ("Limites", "Les DRT des spectres MOYENS : la dispersion entre réplicats est dans le sous-onglet Réplicats."),
    ),
    "comparison_difference": _menu(
        ("Ce que montre le graphique", "γ(étape) − γ(référence), par défaut la référence est l'étape probe : ce "
         "que chaque concentration AJOUTE (positif) ou retire (négatif) à la résistance de la sonde, τ par τ. "
         "ΔR_pol en légende."),
        ("Comment il est calculé", "Les deux DRT interpolées en ln τ sur la même grille, puis soustraites."),
        ("Comment le lire", "Un pic positif localisé = un processus dont la résistance augmente avec la "
         "cible ; sa position dit lequel. ΔR_pol croissant avec la concentration = réponse du capteur."),
        ("Ce qu'il faut surveiller", "Une alternance positif/négatif autour d'un pic : le pic s'est DÉPLACÉ, "
         "sans forcément changer d'aire."),
        ("Limites", "Petites différences au niveau de la bande de crédibilité : non significatives."),
    ),
    "drt_map": _menu(
        ("Ce que montre le graphique", "Les DRT normalisées vues de dessus : une ligne par étape, τ en "
         "abscisse, couleur = γ normalisée (sombre = là où est la résistance). Les processus du dual fit sont "
         "marqués par un trait de la couleur de leur famille (sinon, les pics en blanc)."),
        ("Comment il est calculé", "Mêmes courbes que la superposition normalisée ; familles : sous-onglet "
         "« Suivi des processus »."),
        ("Comment le lire", "On suit d'un coup d'œil un processus qui se déplace ou apparaît d'une étape à "
         "l'autre : même couleur de trait = même famille."),
        ("Ce qu'il faut surveiller", "Des traits de familles différentes très proches : affectation limite "
         "(tolérance fit.drt.families.tol_dec)."),
        ("Limites", "La couleur est relative à chaque ligne (normalisation) : comparer les tailles sur la "
         "superposition absolue."),
    ),
    "dispersion": _menu(
        ("Ce que montre le graphique", "Une barre par étape ; chaque processus du dual fit du spectre moyen est "
         "un trait noir à son τ0 et une bande colorée par FAMILLE (même couleur = même processus suivi d'une "
         "étape à l'autre)."),
        ("Comment il est calculé", "Familles : appariement un-à-un (coût |Δ log10 τ0|, linear_sum_assignment) "
         "à ±0,25 décade de la dernière position connue de chaque famille, étape par étape ; bande = plage où "
         "le processus domine γ et dépasse 5 % de son maximum."),
        ("Comment le lire", "Une famille présente à toutes les étapes avec un τ0 stable : processus robuste, "
         "utilisable pour l'étalonnage. Une famille qui apparaît à partir d'une étape : processus créé par la "
         "fonctionnalisation ou l'hybridation."),
        ("Ce qu'il faut surveiller", "Deux familles à environ 0,25 décade l'une de l'autre : leur séparation est "
         "un CHOIX de l'algorithme, pas une mesure — la corriger au besoin par des familles manuelles "
         "(fit.drt.families.manual)."),
        ("Limites", "Processus hors de la fenêtre mesurée exclus des familles (gardés dans les tables)."),
    ),
    "family_steps": _menu(
        ("Ce que montre le graphique", "Pour chaque famille : sa résistance R (gauche) et son τ0 (droite) à "
         "chaque étape, échelles log."),
        ("Comment il est calculé", "Moyenne ± écart-type (ddof = 1) des réplicats quand au moins deux ont un "
         "dual fit ; sinon la valeur du spectre moyen, sans barre."),
        ("Comment le lire", "Une famille dont R croît régulièrement avec la concentration est un bon signal "
         "d'étalonnage ; τ0 stable confirme qu'il s'agit bien du même processus."),
        ("Ce qu'il faut surveiller", "Des barres d'erreur plus grandes que l'écart entre étapes : la famille ne "
         "distingue pas les concentrations."),
        ("Limites", "Sans dual fit des réplicats, aucune barre d'erreur (lancer le calcul « moyennes ET "
         "réplicats »)."),
    ),
    "decomposition_all": _menu(
        ("Ce que montre le graphique", "Le meilleur modèle du dual fit de chaque étape, processus colorés par "
         "famille, avec la DRT."),
        ("Comment il est calculé", "Éléments de Havriliak-Negami du meilleur modèle (critère BIC par défaut), "
         "doublons fusionnés ; axe plafonné à 1,6 × max γ."),
        ("Comment le lire", "On voit quels processus composent chaque étape, et lesquels apparaissent ou "
         "grossissent avec la cible."),
        ("Ce qu'il faut surveiller", "Un nombre de processus Q qui change d'une étape à l'autre : une famille "
         "absente peut n'être que fusionnée avec sa voisine."),
        ("Limites", "Pics très étroits (quasi RC idéaux) coupés par l'axe ; leur aire reste juste."),
    ),
    "calibration_family": _menu(
        ("Ce que montre le graphique", "Une courbe d'étalonnage par famille de processus : la résistance R de "
         "la famille normalisée par sa valeur à l'étape probe de la même électrode, en fonction de log10([c])."),
        ("Comment il est calculé", "Chaque réplicat ayant un dual fit donne R (somme si deux de ses processus "
         "tombent dans la famille) ; référence = moyenne des réplicats probe de l'électrode ; grandeur "
         "log10(R/R_probe) ou (R − R_probe)/R_probe ; moyenne par concentration ; droite des moindres carrés "
         "(R² seulement avec au moins 3 concentrations). Barres = écart-type des réplicats (ddof = 1) combiné à "
         "l'incertitude propagée de la référence probe."),
        ("Comment le lire", "Une pente nette et un R² élevé : cette famille porte le signal de la cible. "
         "Comparer les familles indique quel processus physique répond."),
        ("Ce qu'il faut surveiller", "Points « spectre moyen » (dual fit des réplicats non calculé) : sans barre "
         "d'erreur. Une famille absente à certaines concentrations : points exclus, avec la raison."),
        ("Limites", "Dépend de l'attribution des familles (voir la dispersion des τ) ; les mêmes règles de "
         "regroupement que l'étalonnage EIS (par électrode ou par biomarqueur) s'appliquent."),
    ),
})

COMPARISON_SUMMARY_GLOSSARY = {
    "Étape": ("Étape de l'électrode (spectre moyen).", "—"),
    "R_pol_Ohm": ("Aire de la DRT = ∫ max(γ, 0) d ln τ.", "Ω"),
    "gamma_max_Ohm": ("Hauteur maximale de γ.", "Ω"),
    "tau_at_gamma_max_s": ("τ du maximum de γ.", "s"),
    "Pics τ (s)": ("Positions des pics de la table des pics.", "s"),
    "Dual fit τ0 (s)": ("τ0 des processus du meilleur modèle du dual fit (si calculé).", "s"),
}

FAMILY_STATS_GLOSSARY = {
    "Famille": ("Famille de processus (F1 = la plus rapide) ou nom de la famille manuelle.", "—"),
    "Canal": ("Canal de mesure.", "—"),
    "Électrode": ("Électrode du canal.", "—"),
    "Étape": ("Étape (bare, probe, conc_i).", "—"),
    "présente (moyenne)": ("La famille a-t-elle un processus dans le dual fit du spectre moyen ?", "booléen"),
    "tau0_moyenne_s": ("τ0 de la famille dans le spectre moyen.", "s"),
    "R_moyenne_Ohm": ("R de la famille dans le spectre moyen.", "Ω"),
    "n_réplicats": ("Nombre de réplicats où la famille est trouvée.", "—"),
    "tau0_réplicats_s": ("Moyenne géométrique des τ0 des réplicats.", "s"),
    "tau0_réplicats_sd_dec": ("Écart-type des log10 τ0 des réplicats (ddof = 1).", "décade"),
    "R_réplicats_Ohm": ("Moyenne des R des réplicats.", "Ω"),
    "R_réplicats_sd_Ohm": ("Écart-type des R des réplicats (ddof = 1).", "Ω"),
}
