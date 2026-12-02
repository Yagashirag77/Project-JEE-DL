# Fiches courtes — modèles comparés, non retenus

Les modèles sont regroupés par tâche, et les métriques des deux tâches ne sont jamais comparées entre elles.

## A. Disparition apparente sur OQDS (Test historique : 10 205 arbres, 237 positifs)

| Modèle | Principe | Budget | Fichier | PR-AUC Test [IC95] | F1 Test |
|---|---|---|---|---|---|
| Intensity Change | Règle non apprise : baisse annuelle maximale de l'intensité moyenne 5×5 des rendus « NDVI ». Seuil 114,12 choisi sur la Validation. | 3 variantes | `outputs/models/threshold.joblib` | 0,033 [0,005 ; 0,078] | 0,044 |
| CUSUM | Somme cumulée des baisses d'intensité (k = 10). Seuil 104,12. | 6 variantes | `outputs/models/cusum.joblib` | 0,039 [0,006 ; 0,090] | 0,071 |
| Isolation Forest | Détecteur d'anomalies (350 arbres) entraîné sur les négatifs du Train, à partir des intensités et de leurs différences | grille de 3 configurations | `outputs/models/isolation_forest.joblib` et `numeric_scaler.joblib` | 0,026 [0,004 ; 0,057] | 0,051 |
| TCN | Convolution temporelle causale sur 4 statistiques × 3 dates | 3 configurations × 1 graine, 8 époques | `outputs/models/tcn_best.pt` et `tcn_scaler_train_only.joblib` | 0,062 [0,007 ; 0,147] | 0,103 |
| Siamese CNN initial | Siamois à 2 convolutions sur des patches RGB 16×16 | 3 configurations × 1 graine, 6 époques | `outputs/models/siamese_cnn_best.pt` | 0,220 [0,032 ; 0,442] | 0,322 |

Lecture :
- les trois méthodes non profondes et le TCN restent proches de la prévalence (0,023) ;
- avec seulement 3 dates, CUSUM et TCN n'ont presque aucune dynamique à exploiter ;
- le Siamese initial était sous-entraîné ;
- **le Siamese CNN v2 l'emporte sur chacune de ces cinq méthodes** : IC95 appariés strictement positifs en PR-AUC, ROC-AUC et F1, sur le Test complet et sur le sous-ensemble commun. Le plus faible écart est celui contre le Siamese initial : +0,241 [0,075 ; 0,351] sur le Test complet, +0,249 [0,084 ; 0,355] sur le sous-ensemble commun. Portée : ce Test OQDS, sans correction pour comparaisons multiples.

Les variantes de la phase 2.7 (B, C, D, A′, C′ : recalage et réentraînement) sont **expérimentales**. Aucune n'est significativement meilleure que le v2 historique (voir `../limites_scientifiques.md`).

## B. Détection de couronnes sur OliveTreeCrownsDb (Test : 233 tuiles, 679 couronnes)

| Modèle | Principe | Budget | Fichier | mAP50-95 Test [IC95] | F1 Test | ms/tuile |
|---|---|---|---|---|---|---|
| Référence non apprise | Indice de désaturation, seuil d'Otsu, maxima de la carte de distance | grille de 24 configurations sur la Validation | aucun poids | 0,011 [0,007 ; 0,017] | 0,144 | 219 |
| Faster R-CNN MobileNetV3-Large FPN | Détecteur en deux étapes (torchvision, BSD), affiné depuis COCO, à la taille native 912×608 | **interrompu vers l'époque 11** (mémoire insuffisante) ; meilleure époque 9 conservée ; ≈ 5,2 h | `outputs/detection_couronnes/modeles/frcnn_mnv3_best.pt` (sha256 `73905d5c…`) | 0,565 [0,525 ; 0,600] | 0,844 [0,813 ; 0,877] | 176 |

**Pourquoi YOLO11n a été retenu et pas Faster R-CNN :**
- le critère avait été fixé avant la lecture du Test : le meilleur mAP50-95 de Validation. YOLO11n obtient 0,663 contre 0,637 ;
- sur le Test, Faster R-CNN est légèrement devant (+0,02). Sans test apparié, cet écart n'est pas tranché : le chevauchement des IC95 ne prouve pas l'égalité ;
- YOLO11n est 5 fois plus rapide et 7 fois plus léger ;
- le budget de Faster R-CNN est incomplet, ce qui rend la comparaison non équitable dans un sens comme dans l'autre ;
- Faster R-CNN reste une alternative sans contrainte AGPL.
