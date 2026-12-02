# OLV-6 — run amélioré `max_v1`

Appareil `cpu`, graine de base 20261106, durée totale 263.3 min. Partition spatiale identique au run initial. Sélection et seuils fixés sur Validation, Test calculé une fois après gel (`frozen_choices.json`).

## 1. Sélection sur Validation

| name | patch | loss | augment | val_pr_auc | best_epoch | epochs_run | train_time_s |
|---|---|---|---|---|---|---|---|
| v2_p32_bce | 32 | bce_sqrtpw | True | 0.2803 | 5 | 25 | 2704.3628 |
| v2_p32_focal | 32 | focal | True | 0.271 | 7 | 27 | 2695.6166 |
| v2_p16_bce | 16 | bce_sqrtpw | True | 0.26 | 1 | 21 | 549.8596 |
| orig_longer | 16 | bce_pw | False | 0.2312 | 9 | 29 | 212.8779 |

Retenue : **v2_p32_bce** (rappel : Siamese initial, PR-AUC Validation 0.1665 après 6 époques).

## 2. Stabilité sur 5 graines (Test, seuil F1 propre à chaque graine)

| seed | pr_auc | roc_auc | f1 | precision | recall | tp | fp |
|---|---|---|---|---|---|---|---|
| 0 | 0.4154 | 0.9537 | 0.439 | 0.3252 | 0.6751 | 160 | 332 |
| 1 | 0.4751 | 0.9496 | 0.4959 | 0.4043 | 0.6414 | 152 | 224 |
| 2 | 0.5007 | 0.9611 | 0.4335 | 0.3061 | 0.7426 | 176 | 399 |
| 3 | 0.4618 | 0.9448 | 0.4885 | 0.4488 | 0.5359 | 127 | 156 |
| 4 | 0.4915 | 0.9581 | 0.4361 | 0.3102 | 0.7342 | 174 | 387 |

Moyenne ± écart-type : PR-AUC 0.4689 ± 0.0335, ROC-AUC 0.9534 ± 0.0065, F1 0.4586 ± 0.0309.

## 3. Comparaison Test (ensemble des graines vs run initial)

| model | pr_auc | roc_auc | f1 | precision | recall | tp | fp | fn | threshold |
|---|---|---|---|---|---|---|---|---|---|
| siamese_v2_ensemble@f1_opt | 0.5064 | 0.9595 | 0.4786 | 0.356 | 0.73 | 173 | 313 | 64 | 0.7383 |
| siamese_v2_ensemble@recall_60 | 0.5064 | 0.9595 | 0.3467 | 0.2196 | 0.8228 | 195 | 693 | 42 | 0.5783 |
| original_siamese_cnn | 0.2205 | 0.8739 | 0.3222 | 0.3015 | 0.346 | 82 | 190 | 155 | 0.8815 |
| original_tcn | 0.0617 | 0.7635 | 0.1026 | 0.0554 | 0.692 | 164 | 2795 | 73 | 0.6234 |
| original_cusum | 0.039 | 0.6522 | 0.0712 | 0.0474 | 0.1435 | 34 | 684 | 203 | 104.12 |
| original_threshold | 0.0334 | 0.6254 | 0.0438 | 0.0324 | 0.0675 | 16 | 478 | 221 | 114.12 |
| original_isolation_forest | 0.0259 | 0.5558 | 0.0514 | 0.0267 | 0.692 | 164 | 5975 | 73 | -0.0951 |

`@recall_60` : seuil choisi sur Validation pour atteindre ≥ 60% de rappel (mode surveillance). `@f1_opt` : seuil F1 optimal Validation.

## 4. Intervalles de confiance (bootstrap de blocs spatiaux, 1000 tirages)

| model | pr_auc_lo | pr_auc_hi | roc_auc_lo | roc_auc_hi |
|---|---|---|---|---|
| ensemble | 0.0967 | 0.7478 | 0.9219 | 0.977 |
| original_cusum | 0.0062 | 0.0896 | 0.5742 | 0.6888 |
| original_isolation_forest | 0.0044 | 0.0567 | 0.4623 | 0.6011 |
| original_siamese_cnn | 0.0325 | 0.4416 | 0.767 | 0.9103 |
| original_tcn | 0.0072 | 0.1468 | 0.6397 | 0.8148 |
| original_threshold | 0.0051 | 0.0782 | 0.5443 | 0.6704 |

Gain PR-AUC ensemble − Siamese initial : +0.2535 [IC95 +0.0589 ; +0.3783], part des tirages en faveur de l'ensemble : 100.0%.

## Limites

- Le Test avait déjà été consulté pour le run initial ; ce run n'utilise toutefois que la Validation pour ses choix. Une confirmation sur une zone externe reste nécessaire.
- TCN non modifié : avec 3 dates seulement, la séquence est trop courte pour qu'un modèle temporel apporte davantage.
- La cible reste indirecte (disparition d'arbre) et la radiométrie non calibrée.
