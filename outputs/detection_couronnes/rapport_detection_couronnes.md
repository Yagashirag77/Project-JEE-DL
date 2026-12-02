# Détection des couronnes d'olivier par deep learning — rapport final

Date : 2026-11-26.

Scripts :
- `scripts/couronnes_donnees.py` : audit et partition.
- `scripts/couronnes_entrainement.py` : `preparer`, `reference`, `yolo`, `frcnn`, `frcnn_predire`, `evaluer`, `figures`, `exporter`.

> Tâche de **localisation** seulement. Aucun diagnostic de santé ou de maladie n'est produit ni revendiqué.
> Les résultats portent sur **un seul jeu de données drone marocain** : un vol, une parcelle, une date. Ce n'est **pas** une validation sur l'ensemble des vergers du Maroc.

## 1. Données (Mission 1)

**Source.** OliveTreeCrownsDb, de Hnida et al. :
- *Data in Brief* 60:111515, 2025 ;
- Mendeley DOI 10.17632/xym8rd2srf.3 ;
- licence CC BY 4.0. La page Mendeley mentionne aussi des droits réservés pour l'entraînement d'IA, ce qui reste à vérifier avant tout usage hors recherche.

**Acquisition.**
- Un seul vol DJI Phantom 4 RTK, le 27/04/2021 entre 16 h 00 et 16 h 03 ;
- 46 photos de 5472×3648 px, prises au nadir avec un GPS RTK (écart-type ≤ 1,3 cm) ;
- altitude relative EXIF ≈ 61 m, soit une résolution au sol (GSD) calculée de 1,66 cm/px. L'article indique 74,7 m et 1,78 cm/px : l'écart est documenté.

**Contenu.**
- Les tuiles 3×3, 6×6 et 9×9 sont des découpages exacts des 46 photos.
- Une seule classe.
- Les annotations YOLO et VOC concordent : aucune différence de comptage, IoU minimale de 0,746.
- 2 fichiers VOC orphelins, 0 image illisible, 0 doublon de fichier, 5 paires de boîtes quasi identiques.

**Le total de 33 479 boîtes compte plusieurs fois les mêmes couronnes.**
- Il additionne 6 373 boîtes (1×1), 7 322 (3×3), 9 056 (6×6) et 10 724 (9×9).
- Les photos se chevauchent d'environ 85 %, donc le nombre d'arbres physiques distincts est très inférieur.

Détail : `audit/`.

## 2. Partition sans fuite (Mission 2)

**Méthode.**
- Les emprises au sol de chaque tuile sont calculées par projection au nadir, à partir du GPS RTK et du lacet de la nacelle.
- Contrôle de la projection : la couronne la plus proche d'une photo à la suivante se trouve à 0,87 m en médiane.
- La zone est découpée en 3 bandes contiguës le long de l'axe principal du vol : Test à une extrémité, Validation à l'autre, Train au centre.
- Une zone tampon de 6 m sépare les bandes, et chaque photo n'alimente qu'une seule bande.

**Contrôles.**
- 0 paire de tuiles de partitions différentes à moins de 6 m.
- 0 photo partagée entre partitions.

| Partition (tuiles 6×6, 912×608) | Tuiles | dont sans couronne | Boîtes | Photos sources |
|---|---|---|---|---|
| Train | 791 | 51 | 4 849 | 27 |
| Validation | 210 | 24 | 1 004 | 8 |
| Test | 233 | 75 | 679 | 11 |
| Exclues (tampon) | 422 | 35 | 2 524 | — |

Les fichiers et leurs empreintes sha256 sont enregistrés : `partitions/partition_6x6.csv` et `partitions/manifeste_6x6_avec_empreintes.csv`.

## 3. Détecteurs et entraînement (Missions 3 et 4)

Tous les détecteurs utilisent les mêmes partitions, les mêmes annotations et la même classe. Leurs prédictions sont évaluées par **le même évaluateur** :
- mAP COCO à 101 points, IoU de 0,50 à 0,95, 100 détections au plus par tuile ;
- l'évaluateur a été vérifié sur des cas connus (parfait = 1,0 ; décalage de 10 px ; faux positifs à score bas ou haut).

| Détecteur | Famille | Résolution d'entrée | Initialisation | Budget réel | Sélection |
|---|---|---|---|---|---|
| Référence non apprise | Indice de désaturation + Otsu + maxima de la carte de distance | demi-résolution 456×304 | aucune | Grille de 24 configurations, 4 min | mAP50-95 Validation |
| **YOLO11n** | Une étape, sans ancres | 640 (letterbox) | COCO | **40 époques complètes**, ≈ 5 h CPU | Meilleure époque Validation (33) |
| Faster R-CNN MobileNetV3-Large FPN | Deux étapes, avec ancres | côté court 608, côté long 912 (taille native) | COCO | **interrompu vers l'époque 11** (mémoire système insuffisante, non relancé), ≈ 5,2 h CPU sur 10 époques journalisées | Meilleure époque Validation : **9** |

Les deux modèles neuronaux ont été entraînés en même temps sur le même CPU, ce qui a ralenti les deux.

**Les budgets d'entraînement sont donc différents** : 40 époques pour YOLO11n, contre environ 11 époques dont la meilleure est la 9e pour Faster R-CNN. Le temps de calcul est en revanche du même ordre (environ 5 h chacun).

La courbe de Faster R-CNN sur la Validation était presque plate entre les époques 4 et 10 (mAP50-95 entre 0,60 et 0,64). Un entraînement complet aurait peut-être apporté un petit gain, mais ce n'est pas démontré.

Augmentations, hyperparamètres et graines : voir `configurations/*.json`.
- YOLO : graine 0, mode déterministe.
- Faster R-CNN : graine 20261126.
- Une seule graine par modèle, à cause de la limite du CPU.

Vérification du checkpoint Faster R-CNN conservé : il reproduit exactement le mAP50-95 Validation de l'époque 9 (0,6371). Son empreinte sha256 est `73905d5c…56ba`.

## 4. Évaluation (Mission 5)

**Procédure.**
- Les seuils de score ont été fixés sur la Validation (règle : F1 maximal à IoU ≥ 0,5) et écrits dans `resultats/seuils_valides.json` à 20 h 12, avant la lecture du Test.
- Le Test n'a été évalué **qu'une seule fois**, pour les trois détecteurs ensemble.
- IC95 : bootstrap des 11 photos sources du Test, 500 tirages.

### Tableau comparatif final

| | Référence non apprise | **YOLO11n** | Faster R-CNN MNv3 |
|---|---|---|---|
| mAP50-95 Validation (critère de choix) | 0,035 | **0,663** | 0,637 |
| mAP50 Test | 0,035 [0,022 ; 0,052] | 0,839 [0,812 ; 0,867] | **0,856** [0,830 ; 0,881] |
| mAP50-95 Test | 0,011 [0,007 ; 0,017] | 0,545 [0,526 ; 0,565] | **0,565** [0,525 ; 0,600] |
| mAP75 Test | 0,005 | 0,625 | 0,649 |
| Seuil de score (fixé sur la Validation) | 0,498 | 0,395 | 0,623 |
| Précision Test | 0,094 | **0,908** | 0,885 |
| Rappel Test | 0,302 | 0,753 | **0,807** |
| F1 Test | 0,144 [0,107 ; 0,178] | 0,823 [0,797 ; 0,847] | **0,844** [0,813 ; 0,877] |
| VP / FP / FN | 205 / 1 966 / 474 | 511 / 52 / 168 | 548 / 71 / 131 |
| Temps CPU par tuile | 219 ms | **34,6 ms** | 175,8 ms |
| Paramètres | 0 | **2,6 M** | 18,9 M |
| Taille du fichier | — | **5,2 Mo** (pt) / 10,1 Mo (ONNX) | 72,5 Mo |

Lecture :
- Les deux réseaux dépassent de très loin la référence non apprise.
- Sur le Test, Faster R-CNN est légèrement devant YOLO11n : +0,02 en mAP50-95 et en F1. **Les IC95 se chevauchent largement**, donc la différence n'est pas établie.
- Sur la Validation, qui est le critère fixé à l'avance, l'ordre est inverse : YOLO11n est devant de 0,026.

### Analyse des erreurs (Test, au seuil fixé)

| | Référence | YOLO11n | Faster R-CNN |
|---|---|---|---|
| FP doublons (IoU ≥ 0,5 avec une couronne déjà détectée) | 47 | 2 | 0 |
| FP mal localisés (0,1 ≤ IoU < 0,5) | 370 | 21 | 24 |
| FP sur le fond (IoU < 0,1) | 1 549 | 29 | 47 |
| Couronnes manquées | 474 | 168 | 131 |
| dont touchant un bord de tuile | 313 | **137** | **113** |

- Près de 62 % des couronnes du Test touchent un bord de tuile (419 sur 679). Les couronnes coupées concentrent l'essentiel des oublis : 82 % pour YOLO, 86 % pour Faster R-CNN.
- Les **faux positifs sur le fond** sont surtout des **objets qui ressemblent à une couronne vue du ciel, ou artificiels** : panneaux solaires, véhicule, toitures, murets, haies. La bande Test contient une zone bâtie presque absente du Train. Voir `figures/exemples_fausses_detections.png`.
- Les doublons sont rares pour les deux réseaux.

Figures (YOLO11n, Test, seuil fixé ; vert = vérité, bleu = détection correcte, rouge = détection erronée) :
- `figures/exemples_bonnes_detections.png`
- `figures/exemples_couronnes_manquees.png`
- `figures/exemples_doubles_detections.png`
- `figures/exemples_fausses_detections.png`

## 5. Export (Mission 6)

**Modèle exporté.** Le meilleur détecteur sur la Validation, **YOLO11n**, a été choisi selon la règle fixée avant la lecture du Test. Il est exporté dans `export_onnx/couronnes_yolo11n.onnx` (opset 17, entrée fixe [1, 3, 640, 640], sortie [1, 5, 8400], NMS à faire côté client).

**Concordance avec le modèle PyTorch d'origine.**
- Même tenseur d'entrée, 30 tuiles : l'écart absolu maximal des sorties brutes est de 0,001.
- Validation complète, même évaluateur : mAP50-95 = 0,663 en PyTorch et 0,664 en ONNX ; F1 au seuil = 0,900 et 0,902.
- Un premier contrôle rapide montrait un écart, sur 1 tuile sur 20. Il venait uniquement du prétraitement : PyTorch utilise par défaut un letterbox rectangulaire 640×448, alors que l'ONNX attend une entrée fixe de 640×640. Le client devra reproduire exactement le prétraitement décrit dans la fiche modèle.
- Détail : `export_onnx/export.json`.

Le modèle n'a **pas** été intégré aux services FastAPI ou Spring Boot.

## 6. Verdict

**Détecteur retenu : YOLO11n.**
- Il était le meilleur sur la Validation, selon le critère fixé à l'avance.
- Sur le Test, il est au niveau de Faster R-CNN (différence non significative, avec moins de rappel mais plus de précision).
- Il est **5 fois plus rapide** sur CPU (35 ms contre 176 ms par tuile) et **7 fois plus léger** (2,6 M de paramètres contre 18,9 M).
- Son export ONNX est vérifié.

Faster R-CNN reste une alternative crédible si le rappel prime sur la vitesse. Son avantage sur le Test (+0,02) n'est pas démontré, et son entraînement est resté incomplet.

**Intégration réelle dans OliveSmart : techniquement faisable, sous conditions.**
- L'ONNX tourne avec onnxruntime CPU, comme l'ensemble Siamese v2 déjà servi par FastAPI.
- Il faut ajouter côté service :
  - le prétraitement (letterbox 640) ;
  - le NMS ;
  - un découpage de l'orthophoto en tuiles **qui se chevauchent**, avec fusion des détections : c'est la cause principale des oublis ;
  - le contrôle de la résolution au sol (environ 1,7 cm/px).
- **Licence** : Ultralytics et YOLO11 sont sous AGPL-3.0. Exposer le modèle dans un service accessible à des tiers impose de publier le code sous AGPL ou d'obtenir une licence commerciale. Si c'est bloquant, Faster R-CNN (torchvision, BSD) est l'alternative sans contrainte de licence, mais plus lente.
- **Portée** : les performances valent pour un vol de drone à environ 61 m d'altitude, au-dessus d'une parcelle marocaine, en avril 2021. Elles ne garantissent rien pour d'autres vergers, capteurs, saisons ou images satellite comme celles d'OQDS (0,5 m/px, soit 30 fois moins fin). Une validation sur au moins un autre vol annoté est nécessaire avant tout usage opérationnel.

## Fichiers produits

| Chemin (dans `outputs/detection_couronnes/`) | Contenu |
|---|---|
| `audit/` | Inventaire des images, boîtes, photos sources, géométrie des tuiles, résumé de l'audit |
| `partitions/` | Partitions 6×6 et 3×3, résumés, manifeste avec empreintes |
| `configurations/` | `donnees_yolo.yaml`, `reference.json`, `yolo11n.json`, `frcnn_mnv3.json`, durées |
| `modeles/` | `yolo11n/` (best.pt, last.pt, courbes Ultralytics), `frcnn_mnv3_best.pt` (époque 9) |
| `poids_coco/` | Poids pré-entraînés officiels utilisés comme point de départ |
| `resultats/` | `predictions_*_{val,test}.csv`, `seuils_valides.json`, `comparaison_test.csv`, `erreurs_test.csv`, `frcnn_historique.csv`, `reference_recherche_validation.csv`, journaux |
| `figures/` | Emprises au sol des partitions, exemples par catégorie d'erreur |
| `export_onnx/` | `couronnes_yolo11n.onnx`, `export.json` (interface, empreinte, concordance) |
| `fiche_modele.md` | Fiche modèle |
| `rapport_detection_couronnes.md` | Ce rapport |

Le jeu au format YOLO (liens physiques, aucune copie des données brutes) se trouve dans `data/processed/runs/couronnes_6x6/`.
