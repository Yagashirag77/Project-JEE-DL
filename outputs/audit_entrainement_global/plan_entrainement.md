# OLV-6 — Stratégie d'entraînement multi-dataset

Principe : on n'entraîne un modèle que si un dataset du projet contient des étiquettes adaptées à la tâche. Chaque proposition ci-dessous indique le dataset et les étiquettes réellement présents (voir `inventaire_datasets.csv`).

## Faut-il un modèle unique multi-dataset ?

**Non.** Les quatre sources ne partagent ni la tâche, ni le capteur, ni les étiquettes :
- OQDS : disparition entre deux dates, satellite à 0,5 m ;
- CrownsDb : boîtes de couronnes sur drone à environ 1–3 cm ;
- NEON : polygones de forêt, sans image dans le projet ;
- Hyperspectral : 76 arbres et 6 positifs.

Un modèle unique mélangerait des cibles incompatibles. L'architecture recommandée est **modulaire** : un modèle spécialisé par tâche, chacun branché sur une route existante du contrôle d'entrée (`IN_DOMAIN`, `SPECIALIZED_MODEL_REQUIRED`). C'est déjà la structure de `scripts/olv6_multisource.py`.

| Module | Tâche | Dataset avec étiquettes adaptées | Faisable maintenant ? |
|---|---|---|---|
| Changement temporel (satellite) | Disparition d'arbre entre T0 et T1 | OQDS (`is.infect`) | Oui, c'est le Siamese v2. Reste à le décider après la phase 2.7, puis à le valider en externe. |
| Localisation de couronnes (drone) | Boîtes d'oliviers | CrownsDb (33 479 boîtes) | **Oui**, priorité 2 |
| Localisation de couronnes (satellite 0,5 m) | Points ou boîtes d'oliviers | Aucun dataset annoté de couronnes. Les points OQDS sont des positions, utilisables seulement comme supervision faible. | Partiellement (voir priorité 4) |
| Santé / stress | Classe sanitaire | Hyperspectral (6 positifs), SPAD OLEA-PRED (99 arbres, valeurs continues) | **Non** pour un déploiement : étiquettes insuffisantes |
| Maladies foliaires sur photo | Classe de maladie | **Aucun dataset dans le projet** | **Non**. Un dataset licite devrait d'abord être obtenu (téléchargement hors du périmètre de cet audit). |

## Priorité 1 — Clore l'expérience Siamese v2 sur OQDS recalé (phase 2.7, déjà lancée)

Ce n'est pas un nouvel entraînement : il s'agit de terminer et d'évaluer l'existant.

- **Dataset et étiquettes** : OQDS, sous-ensemble éligible (63 323 arbres), `is.infect`.
- **Architecture** : Siamese v2, inchangée.
- **Prétraitement** : spline TPS figée (`phase27/gel/correction_par_arbre.csv`, SHA-256 dans `gel/verification.json`).
- **Risque de fuite** :
  - le Test a déjà été consulté ;
  - l'exclusion est biaisée : 25 % des positifs sont exclus, contre 12 % des négatifs.
- **Protocole** : pré-enregistré dans `phase27/gel/protocole_preenregistre.json` (seuils sur la Validation, Test une seule fois, C − D pour isoler l'effet du recalage).
- **Métriques** : PR-AUC, ROC-AUC, F1, rappel, IC par bootstrap de blocs, différences appariées.
- **Critère** : celui du protocole (IC95 de C − D > 0 ET C′ − A′ > 0).
- **Déploiement** : **aucun**. Même un résultat positif ne justifie qu'une expérience complémentaire.

## Priorité 2 — Détecteur de couronnes d'oliviers sur images drone (CrownsDb)

- **Dataset** : OliveTreeCrownsDb, Meknès, Maroc.
  - 46 photos DJI 5472 × 3648 et leurs découpes 3 × 3, 6 × 6 et 9 × 9 ;
  - 770 images sans couronne.
- **Étiquettes** : 33 479 boîtes, classe unique « olivier », aux formats YOLO et VOC, cohérentes (`outputs/results/crownsdb_box_quality.csv`). Aucune étiquette sanitaire, donc **pas** de classification de santé.
- **Architecture candidate** : détecteur une étape (famille YOLO ou RetinaNet) pré-entraîné sur COCO, puis affiné.
  - Les boîtes sont petites : aire relative médiane 0,015 (`complementary_experiments.json`).
  - Il faut travailler sur les découpes 3 × 3 ou 6 × 6, ou en tuilage, plutôt que sur l'image entière réduite.
- **Prétraitement** :
  - choisir une seule échelle de découpe par expérience ;
  - contrôler les 2 fichiers RGBA ;
  - vérifier que les boîtes YOLO et VOC concordent.
- **Risque de fuite majeur** : les découpes d'une même photo DJI se recouvrent et décrivent le même verger. La partition doit se faire **par photo source** (`DJI_xxxx`), voire par bande de vol contiguë, jamais par tuile.
- **Protocole** :
  - environ 70 / 15 / 15 % des photos sources, graine fixée ;
  - sélection sur la Validation ;
  - Test une seule fois ;
  - les images sans couronne sont réparties avec leur photo source.
- **Métriques** : mAP@0,5 et mAP@0,5:0,95, précision et rappel par arbre, erreur de comptage par image.
- **Critères minimaux** (à fixer avant l'entraînement) :
  - mAP@0,5 Test ≥ 0,80 ;
  - erreur de comptage médiane ≤ 10 % ;
  - aucune chute > 10 points entre la Validation et le Test.
- **Validation externe possible** : orthomosaïques drone OLEA-PRED de Settat et Fkih Ben Salah.
  - Seulement pour un contrôle qualitatif ou sur un échantillon photo-interprété, documenté avant le calcul.
  - L'échelle diffère : 2,2 cm en orthomosaïque, contre des photos DJI brutes dans CrownsDb.
- **Conditions de déploiement** :
  - route `SPECIALIZED_MODEL_REQUIRED` pour `drone_orthomosaique_rgb` remplacée par un endpoint dédié ;
  - résultats affichés comme « couronnes candidates » ;
  - limite de domaine (Meknès, une saison, un drone) indiquée dans la réponse API.

## Priorité 3 — Validation externe du changement temporel (données, pas entraînement)

- **Besoin** : une seconde date sur les vergers OLEA-PRED, ou une autre paire 0,5 m licite, avec tous les arbres et des disparitions confirmées. La fiche de demande est prête : `outputs/validation_maroc/fiche_demande_acquisition_OLEA-PRED.md`.
- **Protocole** : seuil et garde-fous figés avant l'inférence ; aucune ré-optimisation ; métriques avec IC.
- **Critère** : définir le rappel et la précision minimaux avant le calcul.

Sans ces données, aucune affirmation de performance au Maroc n'est possible.

## Priorité 4 (recherche) — Localisation d'oliviers sur satellite 0,5 m

- **Données** : rasters RGB OQDS 2019 et 77 086 points d'arbres, calés sur 2019.
- **Étiquettes** : des points, pas des couronnes. Une supervision par points est possible (détection de centres, cartes de densité).
  - Seule l'image **2019** est géométriquement cohérente avec les points.
  - 2020 et 2021 sont décalées : ne pas les utiliser comme vérité.
- **Architecture** : régression de carte de chaleur (U-Net léger) ou détecteur de points.
- **Risque de fuite** : autocorrélation spatiale. Partition par blocs de 1 km ou par région, avec zone tampon.
- **Métriques** : F1 d'appariement des points à ≤ 1,5 m, erreur de comptage par bloc.
- **Limite** : un seul site italien ; transfert vers le Maroc non démontré.

## Ce qu'il ne faut PAS entraîner

| Proposition | Raison |
|---|---|
| Modèle de santé ou de maladie sur OQDS | `is.infect` désigne une disparition, pas une maladie observée |
| Modèle de maladies foliaires | Aucun dataset de feuilles dans le projet |
| Classifieur de santé hyperspectral déployable | 6 positifs ; aucun capteur hyperspectral dans l'application |
| Changement temporel sur OLEA-PRED | Une seule date par capteur, aucun arbre disparu |
| Modèle sur NEON | Pas d'imagerie dans le projet ; arbres forestiers américains, pas d'oliviers |
| Fusion multi-dataset dans un réseau unique | Tâches et étiquettes incompatibles |
| Siamese réentraîné sur 2020 corrigée | Recalage 2020 jugé NON FIABLE (`rapport_faisabilite.md`) |
