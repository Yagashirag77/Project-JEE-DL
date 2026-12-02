# OliveSmart OLV-6 — Rapport final de la partie Deep Learning

Date : 27/11/2026. Révision finale : 29/11/2026 (corrections de formulation scientifique et de cohérence ; **aucun chiffre modifié**, voir `VALIDATION_FINALE.md`).

Périmètre : la partie scientifique seulement. Les services JEE (Spring Boot, FastAPI, interface) ne sont ni modifiés ni démarrés.

Ce rapport **consolide des résultats existants**. Aucune nouvelle expérience et aucun entraînement n'ont été lancés. La seule exécution nouvelle est une vérification de reproductibilité, en lecture seule, sur des exemples déjà utilisés : `scripts/verification_dl_finale.py`.

> **Ce que font les modèles, et ce qu'ils ne font pas.**
> - Le **Siamese CNN v2** détecte la **disparition apparente** d'une couronne entre deux images satellite.
> - **YOLO11n** **localise** des couronnes sur des images drone.
> - Aucun des deux ne pose de **diagnostic de santé ou de maladie**.

> **Statut des résultats.**
> - **Historique (officiel)** : résultats produits avant gel, qui fondent le choix des modèles : Étape 1 (5 méthodes), `improved_v1` (Siamese v2, Tableau 1), étape couronnes (3 détecteurs, Test lu une fois). Ce sont les seuls chiffres de performance revendiqués.
> - **Expérimental** : analyses complémentaires menées ensuite sur les mêmes données : CV spatiale et régionale, ablations, phase 2.7 de recalage (conditions B, C, D, A′, C′), audit géométrique. Elles éclairent les limites ; elles **ne remplacent pas** les chiffres officiels et aucun modèle expérimental n'est recommandé.
> - **Contrôle** : vérifications de reproductibilité (ré-inférence, concordance ONNX). Elles ne constituent pas de nouvelles performances.
> - Les métriques des deux tâches (OQDS : PR-AUC, F1 par arbre ; couronnes : mAP, F1 par boîte) ne sont **jamais** comparées entre elles.

## 1. Les deux modèles retenus

| | Siamese CNN v2 (ensemble de 5 graines) | YOLO11n |
|---|---|---|
| Tâche | Disparition apparente 2019 → 2021 (OQDS `is.infect`) | Localisation de couronnes, une seule classe |
| Données | OQDS, Pouilles, WorldView-2 RGB 0,5 m | OliveTreeCrownsDb, Meknès, drone ≈ 1,66 cm/px |
| Checkpoint | `outputs/runs/improved_v1/models/siamese_ensemble_best.pt` (`889543ba…`) | `outputs/detection_couronnes/modeles/yolo11n/weights/best.pt` (`fe735580…`) |
| Export ONNX | `outputs/runs/improved_v1/experiments/onnx/siamese_v2_seed{0..4}.onnx` | `outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx` (`78c19475…`) |
| Normalisation | (x/255 − m)/s, avec m et s calculés sur le Train et stockés dans le checkpoint | RGB/255, letterbox 640 avec remplissage 114 |
| Seuil (fixé sur la Validation) | 0,718514 (F1 maximal) | 0,39451 (F1 maximal à IoU 0,5) |
| Performance de référence (Test) | PR-AUC 0,486 [0,110 ; 0,729] ; F1 0,482 | mAP50 0,839 ; mAP50-95 0,545 ; F1 0,823 |
| Fiche | `fiches_modeles/siamese_cnn_v2.md` | `fiches_modeles/yolo11n_couronnes.md` |

### Garde-fous du Siamese v2 (G1 à G5)

Les garde-fous servent à **signaler** des alertes pour une vérification humaine. Ils ne modifient ni les scores ni le seuil, et **n'entrent dans aucune métrique officielle** : les chiffres du Test sont calculés au seuil seul.

| | Contrôle | Réglage | Statut sur OQDS |
|---|---|---|---|
| G1 | Qualité d'entrée : part de pixels noirs (masque) | ≤ 0,2 | opérationnel, réglage dans `garde_fous_resume.json` |
| G2 | Radiométrie : écart de luminance du bloc entre les dates | [−25,0 ; 21,3], calibré sur la Validation | opérationnel |
| G3 | Incertitude : score dans la bande autour du seuil | [0,506 ; 0,931], calibrée sur la Validation | opérationnel (signale, ne décide pas) |
| G4 | Taux d'alerte du lot | [0,013 ; 0,077], calibré sur la Validation | opérationnel |
| **G5** | Contrôle de recalage par corrélation de phase (512 px) | pic ≥ 0,08 et décalage > 1 px | **non fiable sur OQDS : ce n'est pas un contrôle géométrique valable** |

**Pourquoi G5 ne vaut pas contrôle géométrique sur OQDS** (`outputs/audit_recalage_oqds/rapport.md`, § 4.3 et § 5) :
- les bords du masque noir, identiques aux deux dates, **ancrent la corrélation de phase à 0** : décalage estimé 0,01 px alors que le décalage réel est de 3,2 à 11 m (≈ 6 à 22 px) ;
- fond neutralisé, le pic tombe à 0,04, sous le seuil de fiabilité de G5 lui-même ;
- sur le Test : **0 arbre signalé**, 0 correction, et 1 064 arbres (10,4 %) « recalage non vérifiable » (`outputs/runs/improved_v1/experiments/recalage/garde_fou_G5.json`).

G5 est donc documenté comme une **limite**, pas comme une garantie. L'affirmation antérieure « décalage négligeable dans OQDS (médiane 0,01 px) » du rapport v3 est invalidée ; le rapport v3, historique, n'est pas modifié.

### Vérification de reproductibilité (27/11/2026, réexécutée le 29/11/2026)

Le script a passé **48 contrôles, tous OK**, aux deux exécutions (`verification/controles.csv`) :

- **Artefacts** : les 27 artefacts sont présents. Leurs empreintes sha256 sont enregistrées dans `verification/empreintes_artefacts.csv`, et celle de l'ONNX YOLO correspond à `export.json`.
- **Siamese v2, cohérence** : le seuil est identique dans le checkpoint, dans `frozen_choices.json` et dans la calibration des garde-fous. La normalisation du checkpoint est identique au fichier `.npz` du Train.
- **Siamese v2, ré-inférence des 10 205 arbres du Test** :
  - PyTorch contre les scores sauvegardés : écart maximal de 1,4·10⁻⁷ ;
  - ONNX contre PyTorch : écart maximal de 1,8·10⁻⁷ ;
  - **0 décision modifiée** ;
  - les 6 métriques sont identiques au tableau officiel.
- **Les 5 méthodes de référence OQDS** : les 6 métriques, recalculées à partir des prédictions sauvegardées, sont identiques.
- **Les 3 détecteurs de couronnes** : mAP, précision, rappel et F1 de Validation et de Test, recalculés avec le même évaluateur, sont identiques.
- **ONNX YOLO11n**, avec le prétraitement du service : mAP50-95 de 0,664 contre 0,663 sur la Validation, et de 0,5446 contre 0,5449 sur le Test. Il s'agit d'un contrôle de concordance, pas d'une nouvelle performance.
- **Contrôle antérieur** : le réentraînement de la graine 0 du v2 a été reproduit bit pour bit (phase 2.7).
- **Versions** : `verification/versions_environnement.json`. Environnement complet figé : `requirements_verrouille.txt`.

## 2. Comparaisons scientifiques, par tâche

Les deux tâches sont présentées séparément : leurs métriques ne sont pas comparables entre elles.

### 2.A Disparition apparente sur OQDS

**Tableau 1** : Test historique complet, 10 205 arbres dont 237 disparus (prévalence 0,023). Partition spatiale par blocs de 250 m. IC95 obtenus par bootstrap de blocs. Source : `tableau_comparatif_oqds.csv`, lignes T1.

| Modèle | Accuracy | Précision | Rappel | F1 [IC95] | PR-AUC [IC95] | ROC-AUC [IC95] | Budget d'entraînement |
|---|---|---|---|---|---|---|---|
| Intensity Change | 0,932 | 0,032 | 0,068 | 0,044 [0,007 ; 0,082] | 0,033 [0,005 ; 0,078] | 0,625 [0,544 ; 0,670] | règle : 3 variantes, seuil calibré |
| CUSUM | 0,913 | 0,047 | 0,143 | 0,071 [0,008 ; 0,131] | 0,039 [0,006 ; 0,090] | 0,652 [0,574 ; 0,689] | règle : 6 variantes |
| Isolation Forest | 0,407 | 0,027 | 0,692 | 0,051 [0,008 ; 0,105] | 0,026 [0,004 ; 0,057] | 0,556 [0,462 ; 0,601] | grille de 3 configurations, négatifs seulement |
| TCN | 0,719 | 0,055 | 0,692 | 0,103 [0,014 ; 0,205] | 0,062 [0,007 ; 0,147] | 0,763 [0,640 ; 0,815] | 3 configurations × 1 graine, 8 époques, 21 s |
| Siamese CNN initial | 0,966 | 0,301 | 0,346 | 0,322 [0,059 ; 0,481] | 0,220 [0,032 ; 0,442] | 0,874 [0,767 ; 0,910] | 3 configurations × 1 graine, 6 époques, 71 s |
| **Siamese CNN v2** | 0,964 | **0,362** | **0,722** | **0,482** [0,121 ; 0,686] | **0,486** [0,110 ; 0,729] | **0,961** [0,929 ; 0,976] | 4 configurations, puis 5 graines (≤ 40 époques, patience 7 ; effectives 10–15) ≈ 55 min pour les 5 graines, 66 min avec la sélection |

L'accuracy est donnée pour mémoire. Avec 2,3 % de positifs, un modèle qui ne prédit jamais de disparition atteint 0,977 : la PR-AUC et le F1 sont les métriques pertinentes.

**Tableau 2** : mêmes 8 797 arbres Test éligibles pour tous les modèles, dont 186 disparus. Il sert à isoler l'effet du recalage géométrique (phase 2.7). Lignes T2 du CSV.

| | PR-AUC [IC95] | F1 | Statut |
|---|---|---|---|
| Siamese initial | 0,207 [0,032 ; 0,464] | 0,302 | officiel |
| A : v2 historique | 0,456 [0,120 ; 0,717] | **0,451** | officiel |
| B : v2 historique, 2021 recalé | 0,461 | 0,348 | expérimental |
| C : v2 réentraîné, 2021 recalé | 0,486 | 0,367 | expérimental |
| D : v2 réentraîné, images historiques (témoin) | 0,497 | 0,416 | expérimental |

**Écarts appariés du Siamese v2 contre chacune des cinq méthodes** (mêmes arbres, bootstrap de blocs de 250 m) :

| Δ PR-AUC (v2 − méthode) | Test complet, 10 205 arbres ¹ | Sous-ensemble commun, 8 797 arbres ² |
|---|---|---|
| Siamese CNN initial | +0,241 [+0,075 ; +0,351] | +0,249 [+0,084 ; +0,355] |
| TCN | +0,395 [+0,097 ; +0,612] | +0,398 [+0,109 ; +0,607] |
| CUSUM | +0,418 [+0,101 ; +0,656] | +0,418 [+0,112 ; +0,641] |
| Intensity Change | +0,424 [+0,102 ; +0,666] | +0,425 [+0,113 ; +0,655] |
| Isolation Forest | +0,431 [+0,103 ; +0,678] | +0,430 [+0,113 ; +0,668] |

¹ `outputs/runs/improved_v1/experiments/analyses/paired_comparisons.csv` (`scripts/analyses_remarques.py`) : prédictions officielles, 1 000 tirages dont 993 valides ; la valeur centrale est la **moyenne bootstrap** des différences, pas la différence observée (0,486 − 0,220 = 0,265 pour le Siamese initial).
² `outputs/comparaison_finale_oqds/differences_appariees.csv` : modèle A = v2 historique, 980 tirages valides ; la valeur centrale est la **différence observée**.

Lecture rigoureuse :
- Les IC95 appariés sont **strictement positifs pour les cinq comparaisons**, dans les deux ensembles, en PR-AUC, en ROC-AUC et en F1. En PR-AUC et en ROC-AUC, aucun tirage sur 993 n'est défavorable au v2 ; en F1 contre le Siamese initial, 9 tirages sur 993 le sont.
- **Ce que cela établit** : sur ce Test OQDS, le v2 est supérieur à chacune des cinq méthodes, et ce n'est pas un effet du hasard d'échantillonnage des blocs.
- **Ce que cela n'établit pas** : une supériorité hors OQDS. Les IC ne sont pas corrigés pour cinq comparaisons, le Test a été consulté plusieurs fois (§ 4), et les budgets d'entraînement sont inégaux (ci-dessous).
- Seul le chiffre contre le Siamese initial était cité jusqu'ici ; les quatre autres comparaisons appariées existaient mais n'étaient pas reportées.

Effet du recalage (expérimental, phase 2.7) : C − D = −0,011 [−0,166 ; +0,142] : aucun effet démontré.

**Budgets.** Les budgets sont inégaux :
- règles calibrées pour les méthodes non profondes ;
- 6 à 8 époques et 1 graine pour TCN et le Siamese initial ;
- jusqu'à 40 époques, early stopping et 5 graines pour le v2.

Le contrôle `orig_longer` (architecture initiale avec un budget plus long) monte de 0,166 à 0,228 en PR-AUC de Validation, contre 0,293 pour le v2 (graine 0, même protocole de sélection). Le budget explique donc une partie du gain, mais pas tout. Le reste vient des patches 32×32, de la BatchNorm et de l'augmentation.

**Généralisation.**
- CV spatiale par blocs de 250 m à 1 km : PR-AUC moyenne de 0,32 à 0,33.
- CV régionale : PR-AUC de 0,14 à 0,40.
- Ces chiffres sont nettement inférieurs au 0,486 du Test historique.

Figures : `figures/oqds_test_pr_auc_f1_ic95.png`, `oqds_roc_pr_sous_ensemble_commun.png`, `oqds_pr_initial_vs_v2.png`, `oqds_matrices_confusion_sous_ensemble_commun.png`, `oqds_recalage_pr_auc_par_graine.png`.

### 2.B Détection de couronnes sur OliveTreeCrownsDb

Le Test compte 233 tuiles de 912×608 px et 679 couronnes, provenant de 11 photos. Il n'a été **lu qu'une seule fois**, pour les trois détecteurs ensemble, après que les seuils ont été figés sur la Validation. Les IC95 sont obtenus par bootstrap des 11 photos. Le même évaluateur est utilisé pour tous : mAP COCO à 101 points. Source : `tableau_comparatif_couronnes.csv`.

| Détecteur | mAP50-95 Val (critère de choix) | mAP50 Test [IC95] | mAP50-95 Test [IC95] | Précision | Rappel | F1 [IC95] | ms/tuile CPU | Budget |
|---|---|---|---|---|---|---|---|---|
| Référence non apprise | 0,035 | 0,035 [0,022 ; 0,052] | 0,011 [0,007 ; 0,017] | 0,094 | 0,302 | 0,144 [0,107 ; 0,178] | 219 | grille de 24 configurations |
| **YOLO11n** | **0,663** | 0,839 [0,812 ; 0,867] | 0,545 [0,526 ; 0,565] | **0,908** | 0,753 | 0,823 [0,797 ; 0,847] | **34,6** | **40 époques complètes**, ≈ 5,0 h |
| Faster R-CNN MNv3 | 0,637 | **0,856** [0,830 ; 0,881] | **0,565** [0,525 ; 0,600] | 0,885 | **0,807** | **0,844** [0,813 ; 0,877] | 175,8 | **interrompu vers l'époque 11**, époque 9 conservée, ≈ 5,2 h |

Lecture :
- Les deux réseaux dépassent très largement la référence non apprise.
- Sur le Test, Faster R-CNN est devant d'environ 0,02 (mAP50-95 et F1). Sur la Validation, qui était le critère fixé à l'avance, YOLO11n est devant d'environ 0,026.
- **Cette différence de Test n'est pas tranchée.** Les IC95 ont été calculés séparément pour chaque détecteur, sans test apparié de la différence. Le chevauchement de deux IC séparés ne prouve **pas** l'égalité des modèles, et ne permet pas non plus de conclure à une différence. On ne peut affirmer ni la supériorité de Faster R-CNN, ni l'équivalence des deux.
- **YOLO11n a été retenu** sur la base du critère fixé avant la lecture du Test, de sa vitesse (5 fois plus rapide) et de sa taille (2,6 M de paramètres contre 18,9 M). Ce n'est pas une supériorité démontrée.
- Les budgets sont différents : temps de calcul comparable, mais nombre d'époques très différent.

Figures : `figures/couronnes_test_map_f1_ic95.png`, `couronnes_exemples_*.png`, `couronnes_partition_emprises.png`.

## 3. Audit des datasets

Détail par jeu de données : `inventaire_datasets.csv`.

| Jeu | Entraînement | Évaluation | Exploration seule | Rôle réel |
|---|---|---|---|---|
| **OQDS** | **oui** | **oui** | — | Seul jeu de la tâche temporelle |
| **OliveTreeCrownsDb** | **oui** | **oui** | — | Seul jeu de la détection de couronnes. L'audit global antérieur, qui le disait « non utilisé », est dépassé. |
| NEON Tree Crowns | non | non | oui | Métadonnées de couronnes forestières américaines, **sans aucune image** dans le projet |
| Olive Hyperspectral | non | CV 3 plis exploratoire | oui | 76 arbres dont 6 « possible infection ». Aucun modèle conservé. |
| OLEA-PRED | non | non | oui | Réflectances multispectrales 2023 et étiquettes SPAD/rendement. Sert de cas de **refus** dans les tests. Aucune performance revendiquée. |

**Pourquoi ces jeux ne peuvent pas être fusionnés aveuglément :**

1. **Tâches et étiquettes incompatibles.**
   - OQDS : une disparition par arbre, entre deux dates.
   - CrownsDb : des boîtes, sur une seule date.
   - Hyperspectral : un stress spectral.
   - OLEA-PRED : SPAD et rendement.
   - NEON : des polygones forestiers.

   Aucune étiquette n'a le même sens d'un jeu à l'autre.
2. **Échelles incompatibles.**
   - OQDS est à 0,5 m/px : une couronne y fait 8 à 16 px.
   - CrownsDb et OLEA-PRED drone sont entre 1,7 et 2,2 cm/px : une couronne y fait 100 à 560 px. Le rapport d'échelle est d'environ 30.

   Un modèle appris à une échelle n'a jamais vu l'autre.
3. **Radiométrie et capteurs.**
   - RGB uint8 pour WorldView-2 et le DJI.
   - Réflectance float32 multispectrale pour OLEA-PRED drone et Mohammed VI.
   - 138 bandes hyperspectrales.

   Aucune conversion validée n'existe entre ces formats.
4. **Temporalité.** Seul OQDS fournit des paires datées. Les autres jeux ne permettent pas d'apprendre ni d'évaluer une disparition.
5. **Domaine géographique et biologique.** Italie (OQDS, Xylella), Maroc (Meknès, FBS, Settat), forêts des États-Unis (NEON, sans oliviers). Mélanger ces jeux introduirait des biais de domaine non contrôlés.
6. **Risque de fuite.** Dans CrownsDb, les découpes 3×3, 6×6 et 9×9 proviennent des mêmes 46 photos. Fusionner des niveaux de découpe sans partition par photo source ferait fuir le Test.

## 4. Limites scientifiques

Résumé ; le détail et les sources sont dans `limites_scientifiques.md`.

1. **Décalage géographique dans OQDS** : 3,2 à 11 m entre 2021 et 2019, non uniforme, confirmé. Le v2 a été appris avec ce décalage.
2. **Le recalage n'a pas d'effet démontré** : C − D = −0,011 [−0,166 ; +0,142]. Verdict pré-enregistré : « effet incertain ».
3. **Le Test OQDS a été consulté plusieurs fois** : 0,486 est optimiste. La CV régionale donne 0,14 à 0,40.
4. **Aucune validation externe marocaine du Siamese** : aucune paire temporelle annotée n'est disponible.
5. **Le détecteur de couronnes repose sur un seul vol** : une parcelle, une date, un capteur.
6. **Le budget de Faster R-CNN est incomplet** : interrompu vers l'époque 11, époque 9 conservée, une seule graine.
7. **Aucun modèle de maladie ni de santé foliaire** : seule une exploration hyperspectrale sur 6 positifs a été faite.
8. **Garde-fou G5 aveugle sur OQDS** : il n'apporte aucune garantie géométrique (voir § 1).
9. **Écart Test YOLO11n / Faster R-CNN non tranché** : pas de test apparié, une graine par détecteur.

## 5. Cohérence vérifiée

| Contrôle | Résultat |
|---|---|
| Valeurs du tableau OQDS T1 contre `comparaison_finale_oqds/tableau_1` | identiques : copie directe, puis recalcul depuis les prédictions |
| Valeurs du tableau couronnes contre `detection_couronnes/resultats/comparaison_test.csv` | identiques : copie directe, puis recalcul |
| Chiffres des fiches et du présent rapport contre les CSV | relus ligne à ligne |
| Figures | 2 tracées depuis les CSV ci-dessus, 15 copiées sans modification (`figures/index_figures.csv`) |
| Chemins cités dans les documents de ce dossier | tous existants (contrôle automatique, voir la section 7) |
| Rapports antérieurs | non modifiés : `rapport_v3`, `comparaison_finale_oqds`, `detection_couronnes`, PDF |
| Checkpoints et datasets | non modifiés : empreintes relevées, aucun script d'écriture lancé |
| Révision du 29/11/2026 | empreintes des 27 artefacts identiques au 27/11 ; contrôle automatique de cohérence documentaire (`verification/coherence_documentaire.csv`) |

**Incohérence documentaire repérée, sans correction des fichiers d'origine** : `outputs/audit_entrainement_global/inventaire_*.csv`, daté d'avant l'étape couronnes, indique « OliveTreeCrownsDb non utilisé » et « détecteur de couronnes absent (M16) ». Ces deux mentions sont dépassées. Le présent dossier fait foi.

## 6. Verdict

### **PARTIE DEEP LEARNING PRÊTE AVEC RÉSERVES**

**Ce qui est prêt et défendable :**
- Deux modèles finaux, chacun avec checkpoint, export ONNX vérifié, normalisation, seuil gelé sur la Validation et fiche.
- La reproductibilité est vérifiée : 48 contrôles OK, graine 0 du v2 réentraînée bit pour bit.
- Deux comparaisons propres :
  - partitions spatiales sans fuite ;
  - mêmes Tests pour tous les modèles ;
  - IC95 ;
  - budgets documentés.
- Des conclusions honnêtes :
  - la supériorité du v2 sur chacune des 5 autres méthodes est appuyée par des IC95 appariés strictement positifs, sur le Test complet et sur le sous-ensemble commun ; elle vaut pour OQDS, sur un Test consulté plusieurs fois ;
  - l'effet du recalage est incertain (expérimental) ;
  - l'écart de Test entre YOLO11n et Faster R-CNN n'est pas tranché : ni supériorité ni équivalence démontrée. YOLO11n est retenu sur le critère de Validation fixé à l'avance, sa vitesse et sa taille ;
  - G1 à G4 sont des garde-fous opérationnels ; G5 n'est pas un contrôle géométrique fiable sur OQDS.

**Réserves, qui ne sont pas des erreurs mais des limites à annoncer** : Test OQDS réutilisé, décalage géométrique non corrigé, G5 aveugle sur OQDS, un seul site par tâche, budgets inégaux.

### Éléments réellement manquants

Ils ne relèvent pas tous du même remède :

**a) Exigent de nouvelles données** (aucun réglage ni réentraînement ne peut les remplacer) :
1. **Validation externe du Siamese v2.** Il faudrait une paire temporelle RGB 0,5 m, avec une vérité terrain de disparition, sur un autre site, idéalement marocain. Aucune donnée de ce type n'est disponible.
2. **Test OQDS indépendant.** Le Test historique ne peut plus servir de confirmation. Il faudrait une scène ou une zone jamais consultée.
3. **Second vol annoté pour YOLO11n.** Autre verger, autre date, ou orthomosaïque annotée : sans cela, aucune mesure de généralisation.
4. **Modèle de santé ou de maladie** : absent. Il faudrait d'abord un jeu étiqueté adapté (photos de feuilles ou d'arbres, ou hyperspectral suffisant), puis un entraînement.

**b) Exige surtout un nouvel entraînement, sur les données existantes :**

5. **Comparaison équitable des détecteurs.** Les données (OliveTreeCrownsDb, même partition) suffisent. Il manque un entraînement complet de Faster R-CNN (24 époques prévues, non relancé après l'interruption), plusieurs graines par détecteur, et un test apparié des différences. Réserve : une nouvelle évaluation sur ce Test en serait la **deuxième lecture** ; il faudrait l'annoncer comme telle.

**c) Exige une décision non technique :**

6. **Licence** avant tout usage externe : poids YOLO11n sous AGPL-3.0, droits d'entraînement IA d'OliveTreeCrownsDb à vérifier.

Aucun de ces éléments n'est produit ici : l'étape exclut tout nouvel entraînement et toute nouvelle collecte.

## 7. Contenu du dossier

| Fichier | Contenu |
|---|---|
| `VALIDATION_FINALE.md` | Validation finale : modèles retenus, métriques, contrôles, verdict de soutenance |
| `rapport_final_dl.md` | Ce rapport |
| `tableau_comparatif_oqds.csv` | T1 (officiel, Test complet) et T2 (sous-ensemble commun), avec métriques, IC95, budgets et sources. Séparateur `;` |
| `tableau_comparatif_couronnes.csv` | 3 détecteurs (Validation et Test, IC95, temps, budgets), plus la ligne de concordance ONNX, signalée comme telle |
| `inventaire_datasets.csv` | Rôle réel des 5 jeux, raisons de la non-fusion, preuves |
| `fiches_modeles/` | `siamese_cnn_v2.md`, `yolo11n_couronnes.md`, `modeles_compares.md` |
| `figures/` | 17 figures, `index_figures.csv` (origine de chacune) et `LEGENDES.md` (légende et statut de chacune) |
| `guide_reproduction.md` | Environnement, données, vérification en 1 minute, réentraînement complet |
| `limites_scientifiques.md` | 10 limites (dont G5 et la portée des comparaisons statistiques), avec sources |
| `synthese_presentation.md` | Trame orale pour le professeur |
| `requirements_verrouille.txt` | 160 paquets de `.venv`, versions exactes |
| `verification/` | `controles.csv` (48 contrôles), `verification.json`, `empreintes_artefacts.csv`, `versions_environnement.json`, `siamese_v2_reinference_test.csv.gz` ; `coherence_documentaire.csv` et `controle_coherence_documentaire.py` (cohérence chiffres ↔ CSV, chemins, figures) ; `archive_2026-11-27/` (sorties et documents avant la révision du 29/11) |

Scripts ajoutés, en lecture seule sur les résultats existants :
- `scripts/verification_dl_finale.py` ;
- `scripts/dossier_dl_finale.py`.
