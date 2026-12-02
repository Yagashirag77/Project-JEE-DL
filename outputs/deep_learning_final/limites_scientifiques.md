# Limites scientifiques — partie Deep Learning d'OliveSmart OLV-6

Chaque limite est constatée dans un fichier du projet, cité à chaque fois. Aucune n'est corrigée ici : elles sont documentées pour être présentées.

Révision du 29/11/2026 : ajout des limites 9 (garde-fou G5) et 10 (portée des comparaisons statistiques) ; formulations corrigées ; aucun chiffre modifié.

## 1. Décalage géographique confirmé dans OQDS

- **Constat.** Les trois rasters partagent la même grille (CRS, transformée, taille), mais leur *contenu* est décalé :
  - **2021** par rapport à 2019 : de 3,2 à 11 m selon la zone, avec une médiane de 5,6 m ;
  - **2020** par rapport à 2019 : de 0,5 à 13 m, avec une médiane de 5 m.
- **Origine probable.** Le décalage n'est pas uniforme. Il varie le long d'un axe propre à chaque date, qui porte 98,9 % de la variance pour 2021. C'est la signature d'un déplacement dû au relief lors de l'orthorectification. Faute de MNT et de métadonnées d'acquisition, cela reste une **hypothèse explicative**, pas une preuve.
- **Conséquence.**
  - Les points d'arbres sont calés sur 2019. Tous les patches 2021, en entraînement comme en test, sont décentrés d'environ 5,5 m, soit environ 11 px.
  - Le Siamese v2 a donc appris à comparer un patch centré à un patch décentré.
  - Les méthodes qui utilisent 2020 (TCN, ablation `three_dates`) sont encore plus exposées.
- **Source** : `outputs/audit_recalage_oqds/rapport.md`, `figures/carte_vecteurs_2019_2021.png`.

## 2. Effet non démontré du recalage sur la performance

- **Méthode.** Correction de 2021 par une spline TPS, puis comparaison de quatre conditions sur les mêmes 8 797 arbres Test éligibles (protocole pré-enregistré, évaluation exécutée une seule fois) :
  - A : v2 historique, images historiques ;
  - B : v2 historique, 2021 recalé ;
  - C : v2 réentraîné, 2021 recalé ;
  - D : v2 réentraîné, images historiques (témoin).
- **Effet du recalage à réentraînement égal (C − D).**
  - Δ PR-AUC = −0,011 [−0,166 ; +0,142].
  - Δ F1 = −0,049 [−0,094 ; +0,015].
  - Graine par graine : 2 graines positives sur 5.
- **Recalage seul, modèle figé (B − A).**
  - Δ PR-AUC = +0,006, non significatif.
  - Δ F1 = −0,103, significatif et **défavorable**.
- **Partition 1 km (C′ − A′).** Δ PR-AUC = −0,079 [−0,158 ; +0,038].
- **Effet selon l'ampleur du décalage.**
  - Au-delà de 14 px : C − D = +0,18 [−0,02 ; +0,33].
  - Entre 10 et 14 px : C − D = −0,24 [−0,43 ; −0,10].
- **Biais de sélection.** Le recalage exclut 13,8 % des arbres Test, qui sont plus faciles, et 25 % des positifs du Train contre 12 % des négatifs (Fisher p = 1,4·10⁻⁶⁴).
- **Verdict pré-enregistré : option 2, « effet incertain ».** On conserve le v2 historique. Le recalage reste une piste de recherche.
- **Source** : `outputs/comparaison_finale_oqds/rapport_final.md`, `differences_appariees.csv`.

## 3. Consultation répétée du Test OQDS

Le Test historique (10 205 arbres) a été lu :
- à l'Étape 1 (6 méthodes) ;
- dans `improved_v1` ;
- dans chaque expérience complémentaire : ablations, attention, sur-échantillonnage, contrastif, hybride, Optuna, MLP. Elles rapportent toutes une PR-AUC Test, d'où un risque de sélection implicite ;
- en phase 2.7.

Les choix (configuration, seuils, garde-fous) ont toujours été faits sur la **Validation**, et le seuil 0,7185 est gelé depuis `improved_v1`. Mais le Test ne peut plus servir de confirmation indépendante : **0,486 est une estimation optimiste**.

L'estimation la plus prudente de la généralisation vient de la CV régionale : PR-AUC de 0,14 à 0,40 selon la région tenue à l'écart.

Sources : `outputs/audit_entrainement_global/audit_equite.md` (§ 1), `outputs/runs/improved_v1/experiments/regions/regions_cv.csv`.

## 4. Absence de validation externe marocaine du Siamese

- Aucun jeu marocain ne contient une **paire temporelle** d'images RGB 0,5 m **avec** une vérité terrain de disparition.
- OLEA-PRED comporte une seule date, des réflectances multispectrales et des étiquettes agronomiques (SPAD, rendement).
- Les collectes publiques (Esri Wayback, OpenAerialMap, Maxar Open Data…) n'ont fourni aucune paire exploitable et licite.
- **Le Siamese v2 n'est donc validé qu'en interne sur OQDS (Italie).** Toute affirmation sur les vergers marocains serait infondée.
- Sources : `outputs/validation_maroc/`, `donnees_maroc/INVENTAIRE.md`, `inventaire_datasets.csv`.

## 5. Détecteur de couronnes entraîné sur un seul vol

- **Données.** OliveTreeCrownsDb ne contient qu'un vol : une parcelle à Meknès, une date (27/04/2021, 16 h), un capteur DJI, GSD ≈ 1,66 cm/px. Train, Validation et Test sont trois bandes au sol de ce même vol.
- **Indépendance limitée.** La partition est sans fuite (tampon de 6 m, aucune photo partagée). Mais les conditions d'éclairage, la phénologie, la variété et la densité de plantation sont identiques partout. De plus, les photos se recouvrent d'environ 85 %, donc l'effectif indépendant du Test est inférieur à 679 couronnes, et les IC sur 11 photos restent optimistes.
- **Non mesuré :**
  - autres vergers, saisons, altitudes ou capteurs ;
  - orthomosaïques (artefacts d'orthorectification, raccords) ;
  - images satellite. Avec OQDS à 0,5 m, une couronne ne fait que quelques pixels.
- Source : `outputs/detection_couronnes/rapport_detection_couronnes.md`.

## 6. Budget d'entraînement incomplet de Faster R-CNN

- **Prévu** : 24 époques avec patience 6.
- **Réalisé** : l'entraînement a été **interrompu vers l'époque 11** par manque de mémoire système, alors qu'il tournait en même temps que YOLO sur le même CPU. Il n'a pas été relancé. Le checkpoint conservé est celui de la meilleure époque de Validation, l'époque 9 (mAP50-95 Val 0,637).
- **Comparaison des budgets** : YOLO11n a reçu 40 époques complètes. Le temps de calcul est du même ordre (≈ 5 h chacun), mais le nombre d'époques diffère.
- **Effet probable.** La courbe de Validation de Faster R-CNN était presque plate entre les époques 4 et 10 (0,60–0,64). Un gain avec un budget complet est possible mais **non démontré**.
- **Conséquence sur la comparaison.** Sur le Test, Faster R-CNN est légèrement devant (+0,02 en mAP50-95 et en F1). Les IC95 ont été calculés séparément pour chaque détecteur et aucune différence appariée n'a été estimée : leur chevauchement ne prouve **pas** l'égalité, et l'écart reste **non tranché**. Le choix de YOLO11n repose sur un critère fixé à l'avance : la Validation, la vitesse et la taille. Il ne repose pas sur une supériorité démontrée.
- **Ce qu'il faudrait pour trancher** : surtout un **nouvel entraînement** (budget complet, plusieurs graines) sur les données existantes, et un test apparié. Pas de nouvelles données, mais une seconde lecture du Test, à annoncer comme telle.
- Une seule graine par détecteur : la variance d'entraînement n'est pas estimée.
- Source : `outputs/detection_couronnes/configurations/frcnn_mnv3_duree.json`, `resultats/frcnn_historique.csv`.

## 7. Absence de modèle de maladie et de santé foliaire

- **Ce que le projet ne contient pas :**
  - aucun modèle de diagnostic sanitaire : Xylella, œil de paon, verticilliose, stress hydrique… ;
  - aucun jeu de photos de feuilles ou d'arbres étiquetées par maladie.
- **Les deux modèles retenus :**
  - le **Siamese v2** détecte une *disparition apparente* (`is.infect` d'OQDS signifie qu'un arbre présent en 2019 est absent ensuite, quelle qu'en soit la cause) ;
  - **YOLO11n** *localise* des couronnes.
- **Seule piste « santé » explorée** : Olive Hyperspectral, avec 76 arbres dont 6 positifs. Une régression logistique en CV 3 plis a donné une PR-AUC de 0,262, sans test indépendant ni modèle conservé.
- **Toute présentation doit éviter les mots « diagnostic » et « maladie détectée ».**

## 8. Autres limites à mentionner

- **Effectifs.** Seulement 237 positifs au Test OQDS : l'IC95 de la PR-AUC du v2 est très large (0,11 à 0,73).
- **Rendus « NDVI » d'OQDS.** Ce sont des RGBA 8 bits non calibrés, pas des indices physiques. Cela pénalise Intensity Change, CUSUM, Isolation Forest et TCN.
- **Comparabilité des budgets OQDS.** Ils sont inégaux :
  - méthodes non apprises : calibration d'un seuil ;
  - TCN et Siamese initial : 6 à 8 époques et 1 graine ;
  - Siamese v2 : ≤ 40 époques et 5 graines.

  La supériorité du v2 vient en partie de ce budget plus important. Le contrôle `orig_longer` (architecture initiale entraînée plus longtemps) l'atténue sans l'annuler : voir `outputs/runs/improved_v1/results/validation_selection.csv`.
- **Matériel.** Tout a été entraîné sur CPU, sans GPU. Cela explique les budgets limités et la graine unique des détecteurs.
- **Licences.**
  - Poids YOLO11n : AGPL-3.0.
  - OliveTreeCrownsDb : CC BY 4.0. La page Mendeley mentionne aussi des droits réservés sur l'entraînement d'IA, à vérifier hors recherche.

## 9. Garde-fou G5 non fiable sur OQDS

- **Ce qu'il devait faire.** Vérifier, par corrélation de phase sur 512 px, que les deux dates sont bien recalées, et signaler les zones décalées.
- **Ce qu'il fait réellement sur OQDS.** Les bords du masque noir, identiques aux deux dates, dominent la corrélation et l'**ancrent à 0** : décalage estimé de 0,01 px, alors que le décalage réel est de 3,2 à 11 m. Fond neutralisé, le pic (0,04) passe sous son propre seuil de fiabilité (0,08).
- **Sur le Test** : 0 arbre signalé, 0 correction appliquée, 1 064 arbres (10,4 %) « recalage non vérifiable ».
- **Conséquence.** G5 ne doit pas être présenté comme un contrôle géométrique. Seuls G1 à G4 (part de noir, radiométrie du bloc, bande d'incertitude, taux d'alerte du lot) sont opérationnels, et ils ne contrôlent pas la géométrie. Aucun garde-fou n'entre dans les métriques officielles.
- **Sources** : `outputs/audit_recalage_oqds/rapport.md` (§ 4.3, § 5), `outputs/runs/improved_v1/experiments/recalage/garde_fou_G5.json`.

## 10. Portée des comparaisons statistiques

- **Siamese v2 contre les cinq méthodes (OQDS).** Les IC95 appariés (bootstrap de blocs de 250 m) sont strictement positifs contre chacune des cinq méthodes, en PR-AUC, ROC-AUC et F1, sur le Test complet (`outputs/runs/improved_v1/experiments/analyses/paired_comparisons.csv`) comme sur le sous-ensemble commun de 8 797 arbres (`outputs/comparaison_finale_oqds/differences_appariees.csv`). Limites : pas de correction pour comparaisons multiples, Test consulté plusieurs fois, budgets inégaux. La supériorité est établie **sur ce Test OQDS**, pas au-delà.
- **YOLO11n contre Faster R-CNN (couronnes).** Aucune différence appariée n'a été estimée. Le chevauchement des IC séparés ne prouve ni l'égalité ni la différence : l'écart est **non tranché** (voir § 6).
- **Effet du recalage (expérimental).** C − D contient 0 : effet non démontré, ce qui ne prouve pas non plus l'absence d'effet.
