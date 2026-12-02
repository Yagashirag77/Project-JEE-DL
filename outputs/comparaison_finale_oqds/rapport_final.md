# Comparaison finale OQDS — recalage géométrique et choix du modèle

Date : 2026-11-26. Script : `scripts/comparaison_finale_oqds.py` (lecture des prédictions sauvegardées) et
`scripts/experience_phase27.py evaluer` (évaluation pré-enregistrée, exécutée **une seule fois** après la fin des 20 entraînements).

> **Avertissement.** Le Test historique a déjà été consulté (Étape 1, improved_v1, expériences complémentaires).
> Aucun chiffre de ce rapport n'est une validation indépendante. Les résultats officiels de l'Étape 1 et d'improved_v1
> n'ont pas été modifiés ; ils sont recalculés depuis leurs prédictions sauvegardées (écart avec les valeurs publiées : 0,0).

## 1. Vérification des entraînements (Mission 1)

| Condition | Graines | Fin constatée | Fichiers de fin |
|---|---|---|---|
| contrôle (graine 0 historique) | 1 | oui | reproduction bit pour bit |
| C — réentraîné, 2021 recalé | 5/5 | `C : terminé` (log_chaine1) | `C_normalisation_train.npz`, `scores_val_C.npy` |
| D — réentraîné, historique | 5/5 | `D : terminé` (log_chaine2) | idem |
| C′ — recalé, blocs 1 km | 5/5 | `Cp : terminé` | idem |
| A′ — historique, blocs 1 km | 5/5 | `Ap : terminé` | idem |

Aucune erreur dans les journaux, aucun processus relancé. A et B n'impliquent pas d'entraînement (modèle historique).
Contrôle : les scores recalculés de A diffèrent des scores historiques de 1,4·10⁻⁷ au plus.

## 2. Tableaux (Missions 2 et 3)

### Tableau 1 — Résultats officiels, Test historique complet (10 205 arbres, 237 disparus)

| Modèle | PR-AUC | IC95 blocs 250 m | ROC-AUC | F1 | Précision | Rappel |
|---|---|---|---|---|---|---|
| Intensity Change | 0,033 | [0,005 ; 0,078] | 0,625 | 0,044 | 0,032 | 0,068 |
| CUSUM | 0,039 | [0,006 ; 0,090] | 0,652 | 0,071 | 0,047 | 0,144 |
| Isolation Forest | 0,026 | [0,004 ; 0,057] | 0,556 | 0,051 | 0,027 | 0,692 |
| TCN | 0,062 | [0,007 ; 0,147] | 0,764 | 0,103 | 0,055 | 0,692 |
| Siamese CNN initial | 0,221 | [0,033 ; 0,442] | 0,874 | 0,322 | 0,302 | 0,346 |
| **Siamese CNN v2 (ensemble)** | **0,486** | [0,111 ; 0,729] | **0,961** | **0,482** | 0,362 | 0,722 |

### Tableau 2 — Sous-ensemble commun : MÊMES 8 797 arbres Test éligibles (186 disparus) pour tous

Les modèles historiques gardent leur seuil d'origine ; les conditions 2.7 ont un seuil F1 fixé sur la Validation éligible
(`phase27/resultats/seuils_geles.json`, écrit avant toute lecture du Test).

| Modèle | Statut | PR-AUC | IC95 | ROC-AUC | F1 | Préc. | Rappel | VP / FP / FN |
|---|---|---|---|---|---|---|---|---|
| Intensity Change | officiel | 0,031 | [0,004 ; 0,075] | 0,630 | 0,036 | 0,026 | 0,059 | 11 / 407 / 175 |
| CUSUM | officiel | 0,037 | [0,006 ; 0,092] | 0,664 | 0,070 | 0,045 | 0,151 | 28 / 591 / 158 |
| Isolation Forest | officiel | 0,026 | [0,005 ; 0,057] | 0,579 | 0,049 | 0,025 | 0,704 | 131 / 5055 / 55 |
| TCN | officiel | 0,058 | [0,008 ; 0,145] | 0,763 | 0,092 | 0,049 | 0,688 | 128 / 2462 / 58 |
| Siamese CNN initial | officiel | 0,207 | [0,032 ; 0,464] | 0,876 | 0,302 | 0,266 | 0,350 | 65 / 179 / 121 |
| **A** v2 historique / images historiques | officiel | 0,456 | [0,120 ; 0,717] | 0,958 | **0,451** | **0,326** | 0,731 | 136 / 281 / 50 |
| B v2 historique / 2021 recalé | expérimental | 0,461 | [0,121 ; 0,644] | 0,959 | 0,348 | 0,223 | 0,796 | 148 / 516 / 38 |
| C réentraîné / 2021 recalé | expérimental | 0,486 | [0,104 ; 0,683] | 0,956 | 0,367 | 0,246 | 0,720 | 134 / 410 / 52 |
| D réentraîné / historique (témoin) | expérimental | 0,497 | [0,153 ; 0,707] | 0,963 | 0,416 | 0,288 | 0,753 | 140 / 347 / 46 |

Partition 1 km (sensibilité, **autre Test** de 9 212 arbres, 4 blocs : non classable avec les lignes ci-dessus) :
A′ PR-AUC 0,340, C′ 0,260 ; C′ − A′ = −0,079 [−0,158 ; +0,038].

### Tableau 3 — Par graine (moyenne ± écart-type, seuil F1 de chaque graine sur la Validation éligible)

| Condition | PR-AUC Val | PR-AUC Test | ROC-AUC Test | F1 Test |
|---|---|---|---|---|
| A | 0,316 ± 0,007 | 0,442 ± 0,068 | 0,953 ± 0,011 | 0,429 ± 0,018 |
| B | 0,336 ± 0,013 | 0,447 ± 0,055 | 0,952 ± 0,012 | 0,388 ± 0,040 |
| C | 0,313 ± 0,016 | 0,452 ± 0,020 | 0,950 ± 0,013 | 0,383 ± 0,034 |
| D | 0,281 ± 0,021 | 0,440 ± 0,069 | 0,958 ± 0,003 | 0,408 ± 0,023 |
| A′ (1 km) | 0,209 ± 0,019 | 0,304 ± 0,092 | 0,923 ± 0,023 | 0,320 ± 0,083 |
| C′ (1 km) | 0,259 ± 0,034 | 0,263 ± 0,109 | 0,908 ± 0,027 | 0,269 ± 0,095 |

C − D graine à graine (mêmes graines) : +0,118, −0,026, −0,039, +0,042, −0,032 → moyenne +0,012 ± 0,067, 2 graines sur 5 positives.

## 3. Séparation des effets (Mission 2)

Différences appariées sur les mêmes arbres, IC95 par bootstrap de blocs 250 m (980 tirages valides) :

| Effet | Comparaison | Δ PR-AUC | IC95 | Δ F1 | IC95 |
|---|---|---|---|---|---|
| Recalage seul, modèle figé | B − A | +0,006 | [−0,106 ; +0,145] | **−0,103** | [−0,164 ; −0,013] |
| **Réentraînement seul** | D − A | +0,041 | [−0,094 ; +0,110] | −0,035 | [−0,074 ; +0,011] |
| **Recalage à réentraînement égal** | C − D | −0,011 | [−0,166 ; +0,142] | −0,049 | [−0,094 ; +0,015] |
| Recalage + réentraînement | C − A | +0,030 | [−0,159 ; +0,197] | **−0,084** | [−0,139 ; −0,006] |

Résultats par blocs de 1 km : mêmes conclusions.

Effet selon le décalage mesuré (Test) :
- Au-delà de 14 px, le recalage aide : C − D = +0,18 [−0,02 ; +0,33].
- Entre 10 et 14 px, il dégrade nettement : C − D = −0,24 [−0,43 ; −0,10].
- Entre 0 et 6 px : 3 positifs seulement, non interprétable.

Le recalage n'a donc pas d'effet homogène. Une hypothèse plausible, non démontrée : les corrections TPS sont imparfaites dans les zones de décalage intermédiaire.

**Exclusions géographiques.**
- Les 1 408 arbres Test exclus (13,8 %) sont **plus faciles** pour le modèle historique : PR-AUC 0,735 contre 0,456 sur les éligibles.
- Leur prévalence est aussi plus élevée : 3,6 % contre 2,1 %.
- Conséquence : le sous-ensemble éligible est plus difficile que le Test complet. Les conditions 2.7 ne sont donc comparables au tableau 1 que via la ligne A du tableau 2.
- À l'entraînement, l'exclusion retire 25 % des positifs contre 12 % des négatifs. Cela pénalise C et D par rapport au v2 historique entraîné sur tout le train.

## 4. Réponses (Mission 4)

1. **Le recalage améliore-t-il les performances ?** Non, ce n'est pas démontré.
   - C − D est à −0,011 en PR-AUC, avec un IC95 de ±0,15.
   - Sur la partition 1 km, l'écart est défavorable : C′ − A′ = −0,079.
   - Le seuil de décision se dégrade de façon significative (F1 de B et C inférieur à A).
   - **Verdict pré-enregistré : option 2, effet incertain, de nouvelles données sont nécessaires.**
2. **Le Siamese v2 reste-t-il le meilleur choix ?** Oui.
   - Il domine nettement les 4 autres algorithmes historiques et le Siamese initial sur les mêmes arbres : A − Siamese initial = +0,249 [+0,084 ; +0,355], et tous les tirages sont positifs.
   - Aucune variante 2.7 ne le bat de façon significative.
   - La version historique A a le meilleur F1 (0,451) et la meilleure précision au seuil officiel.
3. **Les améliorations sont-elles statistiquement convaincantes ?**
   - Celles du v2 sur les modèles de l'Étape 1 : oui, avec des IC appariés strictement positifs.
   - Celles des conditions 2.7 sur le v2 : non. Tous les IC des Δ PR-AUC contiennent 0, et la variabilité entre graines (σ ≈ 0,02–0,07) est du même ordre que les écarts observés.
4. **Quel modèle pour la démonstration ?** L'ensemble Siamese v2 historique, déjà exporté en ONNX et intégré, avec son seuil officiel 0,7185.
   - Aucune raison de remplacer par C : PR-AUC +0,03 non significatif, F1 −0,08 significatif, et il faudrait une chaîne de recalage en production.
5. **Limites à présenter au professeur.**
   - Le Test a été consulté à plusieurs reprises : ce n'est pas une validation indépendante.
   - Seulement 186 à 237 positifs : les IC95 de la PR-AUC sont très larges, par exemple [0,12 ; 0,72].
   - La cible est une disparition apparente (`is.infect`), pas un diagnostic sanitaire.
   - Le recalage est partiel : 80 % des arbres bien appariés, et 14 % des arbres exclus avec un biais de classes (Fisher p = 1,4·10⁻⁶⁴).
   - La performance varie selon les régions : PR-AUC 0,14–0,40 en validation croisée régionale.
   - La partition 1 km ne contient que 4 blocs de test.
   - La transposition au Maroc n'a pas été validée : aucune vérité terrain marocaine.

## 5. Verdict scientifique

- Le Siamese CNN v2 est le seul modèle dont la supériorité est établie. Elle porte sur les cinq algorithmes de référence, sur le même sous-ensemble d'arbres, avec des intervalles appariés exclusivement positifs.
- La correction géométrique de 2021 ne produit pas de gain mesurable :
  - ni appliquée au modèle existant (B) ;
  - ni après réentraînement (C, comparé à son témoin D) ;
  - ni sous une partition spatiale plus stricte (C′, comparé à A′).
- L'effet dépend de l'ampleur du décalage, ce qui suggère une correction imparfaite plutôt qu'une absence de rôle de la géométrie.
- Conclusion pré-enregistrée : **effet incertain**. On conserve le v2 historique pour la démonstration et on documente le recalage comme une piste de recherche. Il faudrait davantage de positifs et une autre scène pour trancher.

## Fichiers

| Fichier | Contenu |
|---|---|
| `tableau_1_officiel_test_complet.csv` | tableau 1 |
| `tableau_2_sous_ensemble_commun.csv` | tableau 2 |
| `differences_appariees.csv` | toutes les paires et métriques |
| `resultats_par_graine.csv`, `resultats_par_graine_resume.csv` | résultats par graine |
| `effet_exclusions.csv` | effet des exclusions géographiques |
| `grille_comparabilite.csv` | jeu, partition, entrées, normalisation, budget, seuil, métriques, limites par modèle |
| `synthese.json` | synthèse |
| `figures/*.png` | ROC/PR, matrices de confusion, PR-AUC avec IC95, dispersion par graine |
| `../recalage_oqds_experimental/phase27/resultats/` | `evaluation.json`, `seuils_geles.json`, `metriques_test.csv`, prédictions |
