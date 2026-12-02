# OliveSmart OLV-6 — Validation finale de la partie Deep Learning

Date : 29/11/2026. Périmètre : partie scientifique uniquement.

Pendant cette étape : aucun entraînement, aucun nouveau modèle, aucune modification des checkpoints, des données originales ni des rapports historiques ; aucun fichier JEE, Spring Boot ou FastAPI touché ; aucun service démarré ; aucun commit. Seuls les documents de `outputs/deep_learning_final/` ont été corrigés. Leurs versions antérieures sont conservées dans `verification/archive_2026-11-27/documents/`.

## 1. Les deux modèles retenus

| | A. Siamese CNN v2 historique (ensemble de 5 graines) | B. YOLO11n OliveTreeCrownsDb |
|---|---|---|
| Tâche | Disparition apparente d'une couronne entre 2019 et 2021 (OQDS `is.infect`) | Localisation de couronnes d'olivier, une classe |
| Ce que le modèle ne fait pas | Aucun diagnostic de santé ou de maladie | Aucun diagnostic, aucune détection de disparition |
| Checkpoint | `outputs/runs/improved_v1/models/siamese_ensemble_best.pt` (sha256 `889543ba…`) + `v2_p32_bce_seed{0..4}.pt` | `outputs/detection_couronnes/modeles/yolo11n/weights/best.pt` (sha256 `fe735580…`) |
| Export ONNX | `outputs/runs/improved_v1/experiments/onnx/siamese_v2_seed{0..4}.onnx` ; entrées `patch_2019`, `patch_2021` [n,3,32,32] ; sortie logit | `outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx` (sha256 `78c19475…`, identique à `export.json`) ; entrée [1,3,640,640] ; sortie [1,5,8400] |
| Prétraitement | Deux patches RGB 32×32 px centrés sur le point de l'arbre (calé sur 2019) | Letterbox carré 640×640, remplissage gris 114 ; NMS côté client (IoU 0,6, 100 détections) ; `scripts/couronnes_inference.py` |
| Normalisation | (x/255 − m)/s ; m = [0,5994 ; 0,6177 ; 0,5749], s = [0,2724 ; 0,2635 ; 0,2784], calculés sur le Train, stockés dans le checkpoint et identiques à `rgb_normalization_train_only.npz` | RGB/255 |
| Seuil (fixé sur la Validation) | **0,718514** (F1 maximal de l'ensemble) ; identique dans le checkpoint, `frozen_choices.json` et `garde_fous_resume.json` | **0,39451** (F1 maximal à IoU 0,5) ; identique dans `export.json` et `seuils_valides.json` |
| Entraînement | `v2_p32_bce`, ≤ 40 époques, patience 7 ; époques effectives 14 / 15 / 12 / 10 / 11 ; ≈ 55 min pour les 5 graines | 40 époques complètes, meilleure époque 33, ≈ 5,0 h, graine 0 |
| Dépendances | Python 3.12.13, torch 2.15.0 (CPU), onnxruntime 1.32.0, onnx 1.23.2, numpy 2.5.4, scikit-learn 1.9.1 | idem + ultralytics 8.4.219, Pillow 13.0.0 |
| Environnement complet | `requirements_verrouille.txt` (versions exactes de `.venv`) | idem |
| Reproduction | `scripts/train_improved.py <run_id>` (nouveau `run_id`), `scripts/export_onnx_memoire.py` | `scripts/couronnes_entrainement.py` (`yolo`, `evaluer`, `exporter`) sur une copie du projet |
| Fiche | `fiches_modeles/siamese_cnn_v2.md` | `fiches_modeles/yolo11n_couronnes.md` |

Les autres modèles (5 méthodes de l'Étape 1, Faster R-CNN, référence non apprise, variantes expérimentales de la phase 2.7) sont **conservés sans modification** et documentés dans `fiches_modeles/modeles_compares.md`. Ils ne sont pas recommandés.

## 2. Métriques finales (résultats historiques officiels)

Les deux tâches ont des métriques différentes ; elles ne sont **jamais** comparées entre elles.

**A. Siamese CNN v2, Test historique complet OQDS** (10 205 arbres, 237 disparitions, prévalence 0,023 ; IC95 par bootstrap de blocs de 250 m) :

| PR-AUC | ROC-AUC | F1 | Précision | Rappel | Accuracy | VN / FP / FN / VP |
|---|---|---|---|---|---|---|
| **0,486** [0,110 ; 0,729] | **0,961** [0,929 ; 0,976] | **0,482** [0,121 ; 0,686] | 0,362 | 0,722 | 0,964 (pour mémoire) | 9 666 / 302 / 66 / 171 |

Validation : PR-AUC 0,314, ROC-AUC 0,923, F1 0,356. Par graine (Test) : PR-AUC 0,468 ± 0,050.

**B. YOLO11n, Test OliveTreeCrownsDb** (233 tuiles, 679 couronnes, 11 photos ; lu une seule fois ; IC95 par bootstrap des photos) :

| mAP50 | mAP50-95 | mAP75 | Précision | Rappel | F1 | VP / FP / FN | ms/tuile CPU |
|---|---|---|---|---|---|---|---|
| **0,839** [0,812 ; 0,867] | **0,545** [0,526 ; 0,565] | 0,625 | 0,908 | 0,753 | **0,823** [0,797 ; 0,847] | 511 / 52 / 168 | 34,6 |

Validation : mAP50 0,904, mAP50-95 0,663, P 0,955, R 0,851, F1 0,900.

Sources : `tableau_comparatif_oqds.csv` (T1), `tableau_comparatif_couronnes.csv`, recopiés de `outputs/comparaison_finale_oqds/tableau_1_officiel_test_complet.csv` et `outputs/detection_couronnes/resultats/comparaison_test.csv`.

**Résultats expérimentaux (non revendiqués comme performance)** : CV spatiale (PR-AUC 0,32–0,33), CV régionale (0,14–0,40), ablations, phase 2.7 de recalage (B, C, D, A′, C′), audit géométrique. Ils servent à mesurer les limites.

## 3. Datasets réellement utilisés

| Jeu | Entraînement | Évaluation | Rôle |
|---|---|---|---|
| **OQDS** (Pouilles, WorldView-2 RGB 0,5 m) | oui : Train 51 425 arbres (1 541 positifs) | oui : Validation 10 326 (291), Test 10 205 (237) | seul jeu de la tâche A |
| **OliveTreeCrownsDb** (Meknès, drone ≈ 1,66 cm/px, un vol) | oui : 791 tuiles, 4 849 boîtes, 27 photos | oui : Validation 210 tuiles / 1 004 boîtes / 8 photos ; Test 233 / 679 / 11 | seul jeu de la tâche B |
| NEON Tree Crowns | non | non | exploration (métadonnées, aucune image) |
| Olive Hyperspectral | non | CV 3 plis exploratoire | exploration, aucun modèle conservé |
| OLEA-PRED | non | non | exploration, cas de refus dans les tests |

Détail et raisons de non-fusion : `inventaire_datasets.csv`, `rapport_final_dl.md` § 3.

## 4. Comparaisons réalisées

**Tâche A — six méthodes, même Test, même partition spatiale.** Écarts appariés de PR-AUC (bootstrap de blocs de 250 m) du Siamese v2 contre chacune des cinq autres méthodes :

| v2 − méthode | Test complet (10 205) ¹ | Sous-ensemble commun (8 797) ² |
|---|---|---|
| Siamese CNN initial | +0,241 [+0,075 ; +0,351] | +0,249 [+0,084 ; +0,355] |
| TCN | +0,395 [+0,097 ; +0,612] | +0,398 [+0,109 ; +0,607] |
| CUSUM | +0,418 [+0,101 ; +0,656] | +0,418 [+0,112 ; +0,641] |
| Intensity Change | +0,424 [+0,102 ; +0,666] | +0,425 [+0,113 ; +0,655] |
| Isolation Forest | +0,431 [+0,103 ; +0,678] | +0,430 [+0,113 ; +0,668] |

¹ moyenne bootstrap, `outputs/runs/improved_v1/experiments/analyses/paired_comparisons.csv` ; ² différence observée, `outputs/comparaison_finale_oqds/differences_appariees.csv`.

Conclusion : supériorité du v2 sur chacune des cinq méthodes **établie sur ce Test OQDS** (IC95 appariés strictement positifs en PR-AUC, ROC-AUC et F1), sans correction pour comparaisons multiples, sur un Test consulté plusieurs fois, avec des budgets inégaux. Aucune conclusion hors OQDS.

**Recalage géométrique (expérimental, phase 2.7)** : C − D = −0,011 [−0,166 ; +0,142] en PR-AUC : effet non démontré ; le v2 historique est conservé.

**Tâche B — trois détecteurs, même Test lu une fois, même évaluateur.** Les deux réseaux dépassent très largement la référence non apprise (mAP50-95 0,011). Faster R-CNN est devant d'environ 0,02 sur le Test (mAP50-95 0,565 contre 0,545 ; F1 0,844 contre 0,823) ; YOLO11n est devant de 0,026 sur la Validation (0,663 contre 0,637), critère fixé à l'avance. Les IC95 ont été calculés séparément, sans test apparié : **l'écart de Test n'est pas tranché**, ni supériorité ni équivalence démontrée. YOLO11n est retenu pour le critère de Validation, sa vitesse (5 fois plus rapide) et sa taille (2,6 M de paramètres contre 18,9 M). Le budget de Faster R-CNN est incomplet (interrompu vers l'époque 11, époque 9 conservée).

## 5. Vérifications réussies

**`python scripts/verification_dl_finale.py`, exécuté le 29/11/2026 à 16 h 14 : 48 contrôles sur 48 OK, 0 écart (61,8 s).** Fichiers : `verification/controles.csv`, `verification/verification.json`.

| Famille | Contrôles | Résultat |
|---|---|---|
| Artefacts | 27 fichiers présents ; sha256 ONNX YOLO = `export.json` | OK |
| Siamese v2, cohérence | seuil checkpoint = `frozen_choices` = garde-fous ; configuration `v2_p32_bce` ; normalisation = `.npz` Train ; 5 graines ; ordre des arbres | OK |
| Siamese v2, ré-inférence des 10 205 arbres | PyTorch vs scores sauvegardés : écart max 1,4·10⁻⁷ ; ONNX vs PyTorch : 1,8·10⁻⁷ ; **0 décision modifiée** ; 6 métriques identiques au tableau officiel | OK |
| 5 méthodes de référence OQDS | 6 métriques recalculées depuis les prédictions = tableau 1 | OK |
| 3 détecteurs de couronnes | mAP Val/Test, P, R, F1 recalculés = `comparaison_test.csv` | OK |
| ONNX YOLO11n (prétraitement du service) | mAP50-95 0,664 vs 0,663 (Val), 0,5446 vs 0,5449 (Test) : concordance, pas une nouvelle performance | OK |

**Comparaison avec l'exécution du 27/11/2026** (`verification/archive_2026-11-27/`) :
- empreintes sha256 des 27 artefacts : **27/27 identiques** → aucun checkpoint, export, seuil ni normalisation modifié ;
- valeurs obtenues des 48 contrôles : **48/48 identiques** ;
- scores ONNX ré-inférés des 10 205 arbres : écart maximal **0,0** ; **0 décision changée**.

**Contrôle de cohérence documentaire** (`verification/controle_coherence_documentaire.py` → `verification/coherence_documentaire.csv`) : voir le bilan ci-dessous.

**53 contrôles sur 53 OK, 0 écart** (exécution du 29/11/2026, après corrections) :

| Famille | Ce qui est contrôlé | Résultat |
|---|---|---|
| Tableaux | `tableau_comparatif_oqds.csv` (T1 : 6 modèles ; T2 : 9 lignes) et `tableau_comparatif_couronnes.csv` (3 détecteurs) identiques, valeur par valeur, à leurs tableaux sources | 3/3 OK |
| Chiffres | métriques Test et Validation, IC95, seuils et matrice des deux modèles retenus, de Faster R-CNN et des 5 méthodes OQDS, présents à l'identique dans le rapport, les fiches et ce document | 19/19 OK |
| Seuils, époques | 0,718514 = `frozen_choices.json` ; 0,39451 = `seuils_valides.json` ; époques v2 14/15/12/10/11 ; YOLO11n 40 (meilleure 33) ; Faster R-CNN époque 9 | 5/5 OK |
| Écarts appariés | les 10 intervalles cités (5 méthodes × 2 ensembles) = CSV sources ; IC PR-AUC, ROC-AUC et F1 tous > 0 | 5/5 OK |
| Empreintes, dépendances | préfixes sha256 cités = relevés ; versions citées = `requirements_verrouille.txt` = environnement | 6/6 OK |
| Chemins | 250 chemins cités dans les 10 documents (dont `CONTRATS_INTEGRATION.md`, ajouté le 29/11/2026) : tous existants | 1/1 OK |
| Figures | 17 PNG = 17 indexées = 17 légendées ; 15 copies identiques octet pour octet à leur source | 3/3 OK |
| Formulations | absence des 6 affirmations retirées ; G5 qualifié de non fiable dans les 5 documents qui en parlent | 11/11 OK |

Première exécution, avant harmonisation : 5 écarts, dont 4 dus au contrôle lui-même (arrondi en double d'un IC, citations entre « », tournure « n'est pas fiable », noms de fichiers courts) et 1 réel mais typographique (format de l'IC dans la fiche Siamese, corrigé : valeur inchangée).

**Contrôles antérieurs conservés** : réentraînement de la graine 0 du v2 reproduit bit pour bit (`outputs/recalage_oqds_experimental/phase27/resultats/controle_reproductibilite.json`).

**Corrections documentaires du 29/11/2026** (formulations uniquement ; aucun chiffre modifié) :
1. Supériorité du v2 : la phrase « établie par un IC apparié positif » ne citait que la comparaison avec le Siamese initial. Les IC95 appariés existent contre **chacune** des cinq méthodes, sur le Test complet et sur le sous-ensemble commun ; ils sont désormais tous cités, avec leur portée (Test OQDS consulté plusieurs fois, pas de correction pour comparaisons multiples, moyenne bootstrap vs différence observée).
2. YOLO11n / Faster R-CNN : « égalité statistique » et « non significatif car les IC se chevauchent » sont remplacés par « écart non tranché » : des IC séparés qui se chevauchent ne prouvent pas l'égalité.
3. Garde-fous : G1 à G4 sont décrits comme opérationnels (signalement, hors métriques) ; **G5 est présenté comme non fiable sur OQDS** (corrélation ancrée à 0 par le masque noir, 0 arbre signalé, 10,4 % non vérifiable). « 5 garde-fous calibrés » est supprimé.
4. Travaux manquants : séparés entre **nouvelles données** (validation externe, Test indépendant, second vol, santé), **nouvel entraînement sur les données existantes** (Faster R-CNN complet, plusieurs graines, test apparié) et **décision de licence**.
5. Cohérence : distinction explicite résultats historiques / expérimentaux / contrôles ; durée du v2 précisée (55 min pour les 5 graines, 66 min avec la sélection) ; légendes de toutes les figures (`figures/LEGENDES.md`).

## 6. Limites scientifiques

Détail et sources : `limites_scientifiques.md`.

1. Décalage géographique confirmé dans OQDS (3,2 à 11 m entre 2021 et 2019), non corrigé dans le modèle retenu.
2. Effet du recalage non démontré (C − D = −0,011 [−0,166 ; +0,142]).
3. Test OQDS consulté plusieurs fois : 0,486 est optimiste ; la CV régionale donne 0,14 à 0,40.
4. Aucune validation externe marocaine du Siamese : aucune paire temporelle annotée disponible.
5. Détecteur de couronnes appris et évalué sur un seul vol (une parcelle, une date, un capteur).
6. Budget de Faster R-CNN incomplet, une graine par détecteur ; écart de Test non tranché.
7. Aucun modèle de maladie ni de santé foliaire.
8. Effectifs faibles (237 positifs), rendus « NDVI » non calibrés, budgets OQDS inégaux, CPU seul, licences (AGPL-3.0, droits IA du jeu de couronnes).
9. Garde-fou G5 aveugle sur OQDS : aucune garantie géométrique.
10. Portée statistique : supériorité du v2 limitée à ce Test OQDS ; pas de test apparié entre détecteurs.

## 7. Fichiers finaux

| Fichier | Contenu |
|---|---|
| `VALIDATION_FINALE.md` | Ce document |
| `CONTRATS_INTEGRATION.md` | Contrats d'entrée et de sortie des deux modèles pour l'équipe JEE, compatibilité architecturale, responsabilités |
| `rapport_final_dl.md` | Rapport scientifique final |
| `synthese_presentation.md` | Trame de la présentation et réponses aux questions probables |
| `tableau_comparatif_oqds.csv` | Tâche A : T1 officiel (Test complet) et T2 (sous-ensemble commun, conditions expérimentales signalées) |
| `tableau_comparatif_couronnes.csv` | Tâche B : 3 détecteurs + ligne de concordance ONNX signalée comme telle |
| `inventaire_datasets.csv` | Rôle réel des 5 jeux de données, raisons de non-fusion, preuves |
| `fiches_modeles/siamese_cnn_v2.md`, `fiches_modeles/yolo11n_couronnes.md` | Fiches des deux modèles retenus |
| `fiches_modeles/modeles_compares.md` | Fiches courtes des modèles comparés non retenus |
| `figures/` (17 PNG), `figures/index_figures.csv`, `figures/LEGENDES.md` | Figures, origine, légendes et statut |
| `limites_scientifiques.md` | 10 limites avec sources |
| `guide_reproduction.md` | Environnement, données, vérification en 1 min, réentraînement |
| `requirements_verrouille.txt` | Environnement figé (versions exactes) |
| `verification/controles.csv`, `verification.json`, `empreintes_artefacts.csv`, `versions_environnement.json`, `siamese_v2_reinference_test.csv.gz` | Preuves de l'exécution du 29/11/2026 |
| `verification/coherence_documentaire.csv`, `verification/controle_coherence_documentaire.py` | Contrôle de cohérence documentaire |
| `verification/archive_2026-11-27/` | Sorties de vérification et documents avant révision |

Scripts de vérification (lecture seule) : `scripts/verification_dl_finale.py`, `scripts/dossier_dl_finale.py`.

## 8. Verdict sur la préparation de la soutenance

| Point | Statut |
|---|---|
| Corrections scientifiques (supériorité du v2, YOLO11n / Faster R-CNN, G1 à G5, travaux manquants) | **TERMINÉ** |
| Cohérence des livrables (tableaux, fiches, rapport, synthèse, seuils, époques, chemins, figures) | **TERMINÉ** : 53/53 |
| Version finale des deux modèles (checkpoints, ONNX, sha256, prétraitements, normalisations, seuils, dépendances, scripts) | **TERMINÉ** |
| Dossier final consolidé | **TERMINÉ** |
| Contrôle final `verification_dl_finale.py` | **TERMINÉ** : 48/48, aucune prédiction modifiée, empreintes identiques |
| À corriger | aucun |
| Bloquant | aucun |

Les limites listées en section 6 ne sont pas des défauts à corriger avant la soutenance : ce sont des limites de données et de budget, documentées et sourcées, à annoncer.

### **PARTIE DEEP LEARNING FINALISÉE — PRÊTE POUR SOUTENANCE AVEC LIMITES SCIENTIFIQUES DOCUMENTÉES**
