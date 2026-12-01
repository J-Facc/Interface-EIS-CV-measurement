# Validation du moteur hybrid-drt (`drt/engine_hybdrt.py`) — comparaison à bayes_drt2

> **Conclusion.** Sur la matrice synthétique A3/A4, le moteur hybdrt est aussi exact que bayes_drt2
> pour R_pol et pour le Rct qu'utilise l'étalonnage de l'application (aire du pic principal), et
> 200 à 600 fois plus rapide que bayes_drt2 en HMC, avec une bande de crédibilité. Deux écarts
> sont à connaître (§3) : la colonne de contrôle « Rct moteur » (pic pénultième ±3 en ln τ) est
> plus biaisée, et les RC idéaux sont moins bien reconstruits. **Le moteur par défaut reste
> bayes_drt2** jusqu'à la comparaison sur les données réelles W15 (§5), qui reste à faire par
> l'utilisatrice ou l'utilisateur.

Données brutes : `drt/validation/results_hybdrt.jsonl` (une ligne par cas, environnement compris).
Reproduction (racine du dépôt, extra `requirements-drt.txt`, CmdStan inutile) :

```bash
python -m tools.run_hybdrt_study --out drt/validation/results_hybdrt.jsonl
python -m tools.run_hybdrt_study --report drt/validation/results_hybdrt.jsonl
```

Environnement de la mesure : Python 3.12.3, numpy 2.5.3, scipy 1.18.1, cvxopt 1.3.3, scikit-learn
1.9.1, scikit-image 0.26.0, hybrid-drt `e01dba1` (`drt/PROVENANCE.md` §6), Linux, 1er décembre 2026.

## 1. Protocole

* **Cas** : exactement ceux de `drt/validation/run_matrix.build_cases`, déjà utilisés pour
  `drt/VALIDATION_REGLAGES.md` :
  * **A3** : deux RC IDÉAUX, R0 = 10 Ω, R1 = 50 Ω à τ1 = 1 ms, R2 = 80 Ω à τ2 = 0,1 s,
    R_pol = 130 Ω ; 40 à 80 points, avec ou sans 0,5 % de bruit ;
  * **A4** : Randles complet de l'application (CPE α = 0,9, diffusion bornée R_D = 0,3·Rct),
    Rct = 3000 à 5200 Ω, 60 points, 0,5 % de bruit, R_pol = 20 + 1,3·Rct.
  * Les cas « -seedN » ne diffèrent que par la graine Stan : hybrid-drt est déterministe et donne
    le même résultat que « A3-60pts-bruit0.5% » (vérifié, lignes identiques).
* **hybdrt** : `drt.engine.fit_drt(engine="hybdrt")` avec les défauts du moteur
  (`nonneg`, `max_iter = 200`, grille de 2000 τ) ; puis le post-traitement de l'application :
  Rct « moteur » (pic pénultième ±3 en ln τ, MÊME règle que bayes_drt2), Rct_DRT = aire du pic
  principal dans `fit.drt.tau_window` (`core/drt_peak.py`), table des pics
  (`core/drt_peaks.py`), PFRT et dual fit (`drt.engine.run_pfrt` / `run_dual_fit`).
* **bayes_drt2** : résultats ENREGISTRÉS de la validation précédente, réglage retenu
  (nonneg + init_from_ridge), MAP (`results_engine_final_optimize.jsonl`) et HMC 4 × 2000
  (`results_engine_final_sample.jsonl`), CmdStan 2.36.0. Son Rct_DRT (pic principal) est recalculé
  avec `core/drt_peak.main_peak` sur ses γ(τ) enregistrées (`results_engine_final_*/*.npz`).

## 2. Résultats

### 2.1 R_pol et Rct

Écarts relatifs à la valeur vraie.

| Cas | Rp vrai (Ω) | Rp hybdrt | Rp bayes MAP | Rp bayes HMC | Rct cible | Rct moteur hybdrt | Rct moteur bayes MAP | Rct moteur bayes HMC | Rct_DRT pic principal hybdrt |
|---|---|---|---|---|---|---|---|---|---|
| A3-repo-71pts-1e5-1e-2 | 130 | 130.3 (+0.3 %) | 130.1 (+0.1 %) | 131.1 (+0.8 %) | 50 | 50.25 (+0.5 %) | 49.89 (−0.2 %) | 50.06 (+0.1 %) | 50.14 (+0.3 %) |
| A3-60pts-1e5-1e-1 | 130 | 130.8 (+0.6 %) | 130.2 (+0.1 %) | 131.3 (+1.0 %) | 50 | 50.32 (+0.6 %) | 50.07 (+0.1 %) | 50.08 (+0.2 %) | 50.19 (+0.4 %) |
| A3-40pts-1e5-1e-1 | 130 | 130.8 (+0.6 %) | 130.2 (+0.1 %) | 131.8 (+1.4 %) | 50 | 50.54 (+1.1 %) | 50.06 (+0.1 %) | 50.12 (+0.2 %) | 50.24 (+0.5 %) |
| A3-80pts-1e6-1e-1 | 130 | 130.6 (+0.5 %) | 130.1 (+0.1 %) | 131.1 (+0.8 %) | 50 | 50.23 (+0.5 %) | 50.05 (+0.1 %) | 50.04 (+0.1 %) | 50.12 (+0.2 %) |
| A3-60pts-bruit0.5% | 130 | 130.7 (+0.5 %) | 130.5 (+0.4 %) | 131.9 (+1.5 %) | 50 | 50.44 (+0.9 %) | 50.11 (+0.2 %) | 50.18 (+0.4 %) | 50.24 (+0.5 %) |
| A4-Randles-Rct3000 | 3920 | 3931 (+0.3 %) | 3908 (−0.3 %) | 3944 (+0.6 %) | 3000 | 3108 (+3.6 %) | 3053 (+1.8 %) | 3060 (+2.0 %) | 3029 (+1.0 %) |
| A4-Randles-Rct3500 | 4570 | 4591 (+0.5 %) | 4570 (−0.0 %) | 4599 (+0.6 %) | 3500 | 3663 (+4.7 %) | 3577 (+2.2 %) | 3574 (+2.1 %) | 3499 (−0.0 %) |
| A4-Randles-Rct4200 | 5480 | 5499 (+0.3 %) | 5475 (−0.1 %) | 5514 (+0.6 %) | 4200 | 4455 (+6.1 %) | 4301 (+2.4 %) | 4284 (+2.0 %) | 4151 (−1.2 %) |
| A4-Randles-Rct5200 | 6780 | 6809 (+0.4 %) | 6773 (−0.1 %) | 6830 (+0.7 %) | 5200 | 5641 (+8.5 %) | 5268 (+1.3 %) | 5319 (+2.3 %) | 5087 (−2.2 %) |

Rct_DRT (aire du pic principal, grandeur des étalonnages DRT) de **bayes_drt2** sur les mêmes cas
A4, recalculé sur ses γ(τ) enregistrées : MAP +2,5 / +2,5 / +1,0 / +1,3 % ; HMC +2,7 / +2,4 / +1,6 /
+0,9 % (Rct = 3000, 3500, 4200, 5200 Ω). **hybdrt : +1,0 / −0,0 / −1,2 / −2,2 %.**

### 2.2 Tous les pics, dual fit, PFRT, reconstruction, durées

| Cas | R vrais (Ω) | R des pics (aire) | R fit RC | PFRT_p | Dual fit : Q, R (β) | Reconstr. max | Convergé | Durée DRT / PFRT / dual (s) | bayes MAP / HMC (s) |
|---|---|---|---|---|---|---|---|---|---|
| A3-repo-71pts-1e5-1e-2 | 50 / 80 | 49.88 / 79.48 | 50.07 / 79.94 | 1.00 / 1.00 | Q = 2 : 50 (1.00) / 80 (1.00) | 4.04 % | oui | 0.88 / 0.7 / 0.8 | 2.0 / 268 |
| A3-60pts-1e5-1e-1 | 50 / 80 | 49.93 / 79.77 | 50.15 / 79.86 | 1.00 / 1.00 | Q = 2 : 50 (1.00) / 80 (1.00) | 3.93 % | oui | 0.35 / 0.6 / 0.6 | 0.8 / 214 |
| A3-40pts-1e5-1e-1 | 50 / 80 | 49.96 / 79.7 | 50.15 / 79.86 | 1.00 / 1.00 | Q = 2 : 50 (1.00) / 80 (1.00) | 4.92 % | oui | 0.36 / 0.7 / 0.7 | 0.6 / 200 |
| A3-80pts-1e6-1e-1 | 50 / 80 | 49.87 / 79.79 | 50.05 / 79.95 | 1.00 / 1.00 | Q = 2 : 50 (1.00) / 80 (1.00) | 3.66 % | oui | 0.44 / 0.8 / 1.2 | 1.1 / 160 |
| A3-60pts-bruit0.5% | 50 / 80 | 49.97 / 79.68 | 50.16 / 80.12 | 1.00 / 1.00 | Q = 2 : 49.95 (1.00) / 80.03 (1.00) | 4.31 % | oui | 0.39 / 0.8 / 1.6 | 0.9 / 126 |
| A4-Randles-Rct3000 | 3000 / 900 | 2999 / 893.5 | 2958 / 959.2 | 1.00 / 1.00 | Q = 3 : 1008 (0.94) / 2095 (0.87) / 796.1 (1.00) | 2.06 % | oui | 0.36 / 0.7 / 0.6 | 1.0 / 225 |
| A4-Randles-Rct3500 | 3500 / 1050 | 3469 / 1079 | 3528 / 1042 | 1.00 / 1.00 | Q = 3 : 2249 (0.91) / 1334 (0.86) / 972.7 (1.00) | 1.63 % | oui | 0.40 / 0.7 / 0.8 | 0.9 / 218 |
| A4-Randles-Rct4200 | 4200 / 1260 | 4115 / 1333 | 4290 / 1171 | 1.00 / 1.00 | Q = 2 : 4236 (0.89) / 1226 (0.99) | 1.40 % | oui | 0.45 / 0.7 / 0.6 | 1.1 / 214 |
| A4-Randles-Rct5200 | 5200 / 1560 | 5040 / 1705 | 5328 / 1424 | 1.00 / 1.00 | Q = 3 : 1577 (0.95) / 3818 (0.87) / 1368 (1.00) | 2.04 % | oui | 0.35 / 0.7 / 0.7 | 1.2 / 213 |

(Lignes « -seedN » omises : identiques à « A3-60pts-bruit0.5% ».)

## 3. Lecture et écarts

1. **R_pol** : hybdrt +0,3 à +0,8 %, entre bayes_drt2 MAP (−0,3 à +0,4 %) et HMC (+0,6 à +1,5 %).
2. **Rct_DRT (pic principal, signal d'étalonnage DRT)** : hybdrt −2,2 à +1,0 %, bayes_drt2 +0,9 à
   +2,7 % (MAP et HMC). Exactitude comparable, mais **la tendance diffère** : le biais de hybdrt
   décroît de +1,0 à −2,2 % quand Rct passe de 3000 à 5200 Ω, celui de bayes_drt2 de +2,5 à
   +1,3 %. Sur log10(Rct/Rct_probe), un biais qui varie avec Rct modifie la PENTE : de l'ordre de
   −0,014 en log10 sur cette plage pour hybdrt et −0,005 pour bayes_drt2, très en dessous des
   pentes mesurées sur les capteurs. À contrôler sur W15 (§5).
3. **Rct « moteur » (pic pénultième ±3 en ln τ, colonne de CONTRÔLE)** : hybdrt +3,6 à +8,5 % sur
   Randles, contre +1,3 à +2,4 % pour bayes_drt2. La fenêtre fixe de ±3 en ln τ (≈ 2,6 décades)
   englobe une partie de la diffusion, et la DRT de hybdrt laisse plus d'aire entre les deux arcs.
   Cette colonne n'entre dans aucun étalonnage ; le Rct par pic principal et la table des pics
   (bornes à la vallée) n'ont pas ce défaut.
4. **Table des pics** : R de chaque pic à −3,1 à 0 % (transfert de charge) et −0,7 à +9 %
   (diffusion, dont la queue basse fréquence sort en partie de la fenêtre mesurée) ; deux RC
   idéaux : −0,6 % au pire.
5. **RC idéaux (A3)** : erreur de reconstruction max 3,7 à 4,9 % (bayes_drt2 : 0,8 à 1,6 %), sous
   le seuil d'alerte de 10 % ; R_pol et R des pics restent justes. Un RC idéal est un Dirac en
   ln τ, que la régularisation élargit. Le dual fit, lui, retrouve exactement Q = 2, β = 1,00 et
   les R vrais : c'est l'outil à utiliser quand des processus quasi idéaux sont attendus.
6. **Dual fit sur Randles** : Q = 3 dans 3 cas sur 4. Le transfert de charge (CPE α = 0,9,
   arc dispersé) est coupé en deux éléments, dont la SOMME vaut Rct à ±3 % (1008 + 2095 = 3103 Ω
   pour 3000). Conséquence pour le suivi des familles : voir la recommandation de
   `docs/DRT_BAYESIENNE.md` (familles manuelles quand un arc dispersé est découpé).
7. **PFRT** : probabilité 1,00 pour tous les vrais pics. Ce jeu ne contient pas de pic parasite
   pour tester le cas inverse.
8. **Convergence** : QPHB convergée sur les 12 cas (`max_iter = 200`).
9. **Durées** (un cœur, 40 à 80 points) : DRT 0,35 à 0,9 s, PFRT 0,6 à 0,8 s, dual fit 0,6 à
   1,6 s ; bayes_drt2 MAP 0,6 à 2 s, HMC 115 à 268 s.

## 4. Limites de cette validation

* Synthétique seulement : bruit gaussien indépendant, pas de dérive, pas d'artefact
  instrumental. La structure d'erreur des vraies mesures (Orazem) n'est pas reproduite.
* Une seule famille de circuit réaliste (Randles) ; pas de spectre à deux arcs dispersés
  fortement recouvrants, ni de couche bloquante (Cb) visible.
* bayes_drt2 n'a pas été relancé : ses résultats viennent de la validation de septembre 2026
  (même code `drt/bayes_drt2`, CmdStan 2.36.0) ; ses durées ont été mesurées sur une autre machine.

## 5. Avant de changer le moteur par défaut : comparaison sur W15

Script fourni, à lancer sur la machine où se trouvent les fichiers EC-Lab (CmdStan requis pour la
colonne bayes_drt2) :

```bash
python -m tools.compare_engines --out comparaison_W15 --files "chemin/vers/W15/*.txt"
```

Les fichiers sont regroupés par étape d'après leur nom (fin EC-Lab `_NN_PEIS_Cnn` retirée :
`… W15 target 18_03_PEIS_C02.txt` → groupe `… W15 target 18`), et le spectre moyen de chaque
groupe est calculé comme dans l'application. Pour chaque fichier et chaque spectre moyen :
R_pol, Rct_DRT (pic principal), Rct moteur, τ et R de chaque pic, convergence, reconstruction,
durée — pour hybdrt, bayes_drt2 MAP et (option `--hmc`) bayes_drt2 HMC. Sorties dans `--out` :
`comparaison.csv` (une ligne par spectre × moteur), `moyennes.csv` (Rct_DRT des moyennes,
écart hybdrt / bayes MAP, log10(Rct/Rct_probe) par moteur), `figures/<groupe>.png` (DRT
superposées du spectre moyen), `erreurs.txt`. Sans CmdStan, les colonnes bayes_drt2 restent
vides et la raison est écrite dans `erreurs.txt` (`--engines hybdrt` pour ne lancer que hybdrt ;
`--means-only` pour ne traiter que les moyennes). Critères proposés
pour basculer `fit.drt.engine` à `hybdrt` :

1. Rct_DRT (pic principal) des deux moteurs à quelques % près sur les spectres moyens ;
2. même ordre des étapes et même pente d'étalonnage log10(Rct/Rct_probe), à l'incertitude près ;
3. aucune alerte de convergence hybdrt.

Une fois la bascule faite, l'étape CmdStan de `launch.bat` ne sera retirée qu'après une version de
transition (bayes_drt2 restant sélectionnable).
