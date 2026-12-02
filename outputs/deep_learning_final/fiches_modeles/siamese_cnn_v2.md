# Fiche modèle — Siamese CNN v2 (ensemble de 5 graines)

**Statut : modèle recommandé, résultats historiques officiels (`improved_v1`).** Révision du 29/11/2026 : formulations corrigées, aucun chiffre modifié.

| Rubrique | Contenu |
|---|---|
| Tâche | **Disparition apparente** d'une couronne d'olivier entre deux images satellite (2019 → 2021). Cible OQDS `is.infect` : arbre présent en 2019 et absent ensuite. **Ce n'est pas un diagnostic de santé.** |
| Données | OQDS, Pouilles (Italie), WorldView-2 RGB uint8 0,5 m. Partition spatiale par blocs de 250 m : Train 51 425 arbres (1 541 positifs), Validation 10 326 (291), Test 10 205 (237). |
| Entrées | Deux patches RGB 32×32 px (16 m), centrés sur le point de l'arbre (calé sur 2019), extraits en 2019 et en 2021. Normalisation (x/255 − moyenne)/écart-type, calculée sur le Train seulement : moyenne [0,5994 ; 0,6177 ; 0,5749], écart-type [0,2724 ; 0,2635 ; 0,2784]. |
| Architecture | Encodeur siamois partagé : 3 blocs (2 × [conv 3×3, BatchNorm, ReLU]), largeur 16 → 32 → 64. Tête sur [\|za − zb\|, za·zb, zb − za] → 64 → 1. Dropout 0,3. Configuration `v2_p32_bce`. |
| Entraînement | BCE avec pos_weight = √(négatifs/positifs). Augmentation : rot90 et flip identiques aux deux dates, gain et biais radiométriques indépendants par date. AdamW, lr 1e-3, ReduceLROnPlateau. 40 époques au plus, early stopping (patience 7) sur la PR-AUC de Validation. |
| Graines | 20261106 + k·1000, k = 0…4. Époques effectives : 14 / 15 / 12 / 10 / 11. Environ 55 min de CPU pour les 5 graines. |
| Sélection | 4 configurations comparées sur la Validation, avec la graine 0 seulement : `orig_longer`, `v2_p16_bce`, `v2_p32_bce`, `v2_p32_focal`. |
| Ensemble | Moyenne des 5 probabilités sigmoïdes. |
| Seuil de décision | **0,718514** : F1 maximal sur la Validation, ensemble. Seuil alternatif « rappel 60 % » : 0,5666. |
| Garde-fous (calibrés sur la Validation) | G1 : part de noir ≤ 0,2. G2 : écart de luminance du bloc dans [−25,0 ; 21,3]. G3 : bande d'incertitude [0,506 ; 0,931]. G4 : taux d'alerte du lot dans [0,013 ; 0,077]. Ils signalent pour vérification humaine et n'entrent pas dans les métriques. **G5 (contrôle de recalage par corrélation de phase) n'est pas fiable sur OQDS** : le masque noir l'ancre à 0 ; 0 arbre signalé sur le Test, 10,4 % « non vérifiable » (`experiments/recalage/garde_fou_G5.json`, `outputs/audit_recalage_oqds/rapport.md`). Ce n'est pas un contrôle géométrique. |
| Résultats Validation | PR-AUC 0,314 ; ROC-AUC 0,923 ; F1 0,356 |
| **Résultats Test historique** | PR-AUC **0,486** [0,110 ; 0,729] (IC95, bootstrap de blocs de 250 m) ; ROC-AUC **0,961** [0,929 ; 0,976] ; F1 **0,482** [0,121 ; 0,686] ; précision 0,362 ; rappel 0,722 ; accuracy 0,964. Matrice de confusion : VN 9 666, FP 302, FN 66, VP 171. Par graine : PR-AUC 0,468 ± 0,050. |
| Comparaisons appariées | Test complet, contre le Siamese initial : +0,241 de PR-AUC (moyenne bootstrap) [0,075 ; 0,351], 993 tirages valides, tous positifs. Sur le sous-ensemble commun de 8 797 arbres : +0,249 (différence observée) [0,084 ; 0,355]. IC95 appariés strictement positifs aussi contre TCN, CUSUM, Intensity Change et Isolation Forest, en PR-AUC, ROC-AUC et F1 (`experiments/analyses/paired_comparisons.csv`, `outputs/comparaison_finale_oqds/differences_appariees.csv`). Non corrigés pour comparaisons multiples ; Test consulté plusieurs fois. |
| Généralisation (expérimental) | CV spatiale (blocs 250 / 500 / 1000 m) : PR-AUC moyenne 0,32–0,33. CV régionale (5 régions avec tampon) : PR-AUC 0,138 / 0,196 / 0,153 / 0,400 / 0,172. |
| Fichiers | Checkpoint d'ensemble `outputs/runs/improved_v1/models/siamese_ensemble_best.pt` (sha256 `889543ba…`), qui contient les 5 state_dicts, la normalisation et les seuils. Par graine : `v2_p32_bce_seed{0..4}.pt`. ONNX : `outputs/runs/improved_v1/experiments/onnx/siamese_v2_seed{0..4}.onnx`, entrées `patch_2019` et `patch_2021` [n,3,32,32], sortie logit. Calibration : `experiments/fiche/garde_fous_resume.json`. Choix gelés : `results/frozen_choices.json`. |
| Coût d'inférence | ONNX Runtime, ensemble de 5 modèles, 8 threads : 0,91 ms par arbre (0,90 s pour 1000 arbres). |
| Versions | Python 3.12.13, torch 2.15.0 (CPU), onnxruntime 1.32.0, onnx 1.23.2, numpy 2.5.4, scikit-learn 1.9.1, rasterio 1.5.2 |

## Vérifications du 27/11/2026 (`verification/controles.csv`)

- Le seuil est identique dans le checkpoint, dans `frozen_choices.json` et dans la calibration des garde-fous. La configuration est `v2_p32_bce`, avec 5 graines. La normalisation du checkpoint est identique au fichier `.npz` calculé sur le Train.
- **Ré-inférence des 10 205 arbres du Test** à partir des patches déjà extraits :
  - PyTorch contre les scores sauvegardés : écart maximal de 1,4·10⁻⁷ ;
  - ONNX contre PyTorch : écart maximal de 1,8·10⁻⁷ ;
  - **0 décision différente** au seuil ;
  - les 6 métriques Test sont identiques au tableau officiel.
- La phase 2.7 avait déjà reproduit la graine 0 bit pour bit par réentraînement (`outputs/recalage_oqds_experimental/phase27/resultats/controle_reproductibilite.json`).

## Limites propres au modèle

- Le modèle a été appris avec un décalage géométrique réel de 3 à 11 m entre 2019 et 2021, non corrigé. Il compare un patch centré à un patch décentré.
- Le Test OQDS a été consulté plusieurs fois : le chiffre de 0,486 n'est pas une estimation indépendante.
- L'IC95 de la PR-AUC est très large (237 positifs, concentrés dans quelques blocs).
- Les performances baissent fortement hors région (CV régionale) : la généralisation géographique est inférieure au chiffre officiel.
- Aucune validation au Maroc. Domaine : WorldView-2 RGB 0,5 m seulement.
- Une part importante du signal vient de l'image 2021 seule : l'ablation `only_2021` donne une PR-AUC de 0,28.
