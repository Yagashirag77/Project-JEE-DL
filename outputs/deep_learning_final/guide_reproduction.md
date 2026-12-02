# Guide de reproduction — partie Deep Learning

Toutes les commandes se lancent depuis la racine du projet (`Project-JEE_DL`) avec l'environnement `.venv`. Sous Windows, écrire `.venv\Scripts\python.exe` au lieu de `python`.

Ce guide comporte deux niveaux :
1. **vérifier** les résultats existants : environ 1 min, aucun entraînement ;
2. **réentraîner** depuis zéro : plusieurs heures sur CPU, et cela doit se faire dans des dossiers neufs.

## 0. Environnement

Versions utilisées, relevées le 27/11/2026 et enregistrées dans `verification/versions_environnement.json` :

| Composant | Version |
|---|---|
| Python | 3.12.13 (Windows 11, CPU Intel i9-13980HX, sans GPU) |
| torch / torchvision | 2.15.0 (CPU) / 0.29.2 |
| ultralytics | 8.4.219 |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| numpy / pandas / scikit-learn / scipy | 2.5.4 / 3.1.1 / 1.9.1 / 1.18.1 |
| rasterio / geopandas / pyproj | 1.5.2 / 1.2.0 / 3.8.0 |
| opencv-python / Pillow / matplotlib / optuna | 5.1.0.95 / 13.0.0 / 3.11.2 / 5.1.0 |

`requirements.txt` ne fixe pas les versions et n'inclut ni `ultralytics` ni `opencv-python`. Pour reproduire à l'identique :

```bash
pip install -r requirements.txt
pip install ultralytics==8.4.219 opencv-python
# puis aligner les versions du tableau ci-dessus si nécessaire
```

## 1. Données attendues (non modifiées par les scripts)

| Jeu | Emplacement | Utilisé par |
|---|---|---|
| OQDS | `data/raw/repository/raster_data/{2019,2020,2021}_WV2_RGB.tif` et `vector_data/pts_OQDS.shp` | tâche temporelle |
| OliveTreeCrownsDb | `data/crownsdb/<dossier Mendeley>/OliveTreeCrownsDb/` | détection de couronnes |
| NEON, Olive Hyperspectral | `data/neon/`, `data/hyperspectral/` | exploration seulement |
| OLEA-PRED | `donnees_maroc/brut/olea_pred/` | exploration et tests de refus |

Fichiers dérivés réutilisés par les vérifications :
- `data/processed/oqds_features_splits.csv` : partition et cibles ;
- `data/processed/runs/improved_v1/oqds_rgb32_{2019,2021}.npy` : patches 32×32 ;
- `outputs/detection_couronnes/partitions/partition_6x6.csv` : partition des couronnes, avec son manifeste d'empreintes.

## 2. Niveau 1 — vérifier sans réentraîner (recommandé pour la soutenance)

```bash
python scripts/verification_dl_finale.py   # 48 contrôles, ≈ 1 min : outputs/deep_learning_final/verification/
python scripts/dossier_dl_finale.py        # tableaux et figures de ce dossier, à partir des résultats existants
```

Ce que vérifie `verification_dl_finale.py` (résultats du 27/11/2026 et du 29/11/2026 : **48 contrôles sur 48 OK**, empreintes et scores identiques entre les deux exécutions) :

> Le script réécrit les fichiers de `outputs/deep_learning_final/verification/`. La sortie du 27/11/2026 est conservée dans `verification/archive_2026-11-27/`. `python scripts/dossier_dl_finale.py` régénère les tableaux et figures de ce dossier : il n'est pas nécessaire pour vérifier, ne pas le relancer sans copie préalable.

Contrôle complémentaire de cohérence documentaire (lecture seule) :

```bash
python outputs/deep_learning_final/verification/controle_coherence_documentaire.py
```

1. Les empreintes sha256 des 27 artefacts : checkpoints, ONNX, normalisations, seuils.
2. **Siamese v2 :**
   - cohérence des seuils, de la configuration et de la normalisation ;
   - ré-inférence PyTorch et ONNX sur les 10 205 arbres du Test ;
   - les 6 métriques Test sont identiques au tableau officiel.
3. **Les 5 modèles de référence OQDS** : métriques recalculées à partir de leurs prédictions sauvegardées.
4. **Les 3 détecteurs de couronnes :**
   - métriques Validation et Test recalculées avec le même évaluateur ;
   - concordance de l'ONNX YOLO11n, avec le prétraitement du service, avec PyTorch.
5. Les versions des bibliothèques.

Contrôles déjà disponibles :
- `scripts/check_reproducibility.py` : contrôle non destructif de l'Étape 1 ;
- `outputs/recalage_oqds_experimental/phase27/resultats/controle_reproductibilite.json` : réentraînement de la graine 0 du v2, **reproduit bit pour bit**.

## 3. Niveau 2 — réentraîner (non exécuté dans cette étape)

> **Attention.** Plusieurs scripts écrivent dans leur dossier de résultats historique. Pour ne rien écraser :
> - ne réentraîner qu'avec un `run_id` neuf (par exemple `python scripts/train_improved.py repro_v2`) ;
> - ou travailler sur une copie du projet.
>
> `couronnes_entrainement.py` écrit dans `outputs/detection_couronnes/` : il faut copier le projet avant de le relancer.

### Tâche A — disparition apparente (OQDS)

| Étape | Commande | Durée indicative (CPU) | Sorties |
|---|---|---|---|
| Préparation, contrôle qualité, partition spatiale par blocs de 250 m | `python scripts/prepare_oqds.py` | minutes | `data/processed/` |
| Étape 1 : 5 méthodes, sélection sur Validation, Test une fois | `python scripts/train_evaluate.py` | ≈ 2 min d'apprentissage | `outputs/models/`, `outputs/results/` |
| Siamese v2 : 4 configurations, puis 5 graines | `python scripts/train_improved.py <run_id>` | ≈ 66 min | `outputs/runs/<run_id>/` |
| Export ONNX et coût | `python scripts/export_onnx_memoire.py` | minutes | `experiments/onnx/` |
| Expériences (ablation, spatial, régions, fiche) | `scripts/experiments_*.py` | heures | `experiments/` |
| Audit du décalage géométrique | `python scripts/audit_recalage_oqds.py` | minutes | `outputs/audit_recalage_oqds/` |
| Phase 2.7 : recalage (`verifier`, `protocole`, `controle`, `entrainer C/D/Ap/Cp`, `evaluer`) | `python scripts/experience_phase27.py <étape>` | ≈ 20 entraînements | `outputs/recalage_oqds_experimental/phase27/` |
| Comparaison finale (lecture des prédictions) | `python scripts/comparaison_finale_oqds.py` | minutes | `outputs/comparaison_finale_oqds/` |

Graines :
- Étape 1 : graines fixées dans les scripts ;
- v2 : 20261106 + k·1000 ;
- phase 2.7 : mêmes graines que le v2.

Le seuil du v2 (0,7185) est recalculé sur la Validation par `train_improved.py`. Il ne doit jamais être choisi sur le Test.

### Tâche B — détection de couronnes (OliveTreeCrownsDb)

| Étape | Commande | Durée indicative (CPU) |
|---|---|---|
| Audit et partition par bandes au sol (tampon de 6 m) | `python scripts/couronnes_donnees.py audit` puis `partition` | minutes |
| Jeu YOLO (liens physiques, aucune copie) | `python scripts/couronnes_entrainement.py preparer` | secondes |
| Référence non apprise | `python scripts/couronnes_entrainement.py reference` | ≈ 4 min |
| YOLO11n, 40 époques | `python scripts/couronnes_entrainement.py yolo` | ≈ 5 h |
| Faster R-CNN MobileNetV3 | `python scripts/couronnes_entrainement.py frcnn` | ≈ 5 h ou plus |
| Seuils figés sur la Validation, puis Test une seule fois | `python scripts/couronnes_entrainement.py evaluer` | minutes |
| Figures, export ONNX et concordance | `python scripts/couronnes_entrainement.py figures` puis `exporter` | minutes |

Pour Faster R-CNN :
- prévoir au moins 16 Go de RAM libre ;
- ne pas l'entraîner en même temps que YOLO, cause de l'interruption vers l'époque 11 ;
- un entraînement complet de 24 époques donnera un résultat *différent* de celui rapporté, qui porte sur l'époque 9.

## 4. Points d'attention pour une reproduction exacte

- **YOLO11n, prétraitement.** L'ONNX attend un letterbox **carré** 640×640, alors que `model.predict` d'Ultralytics utilise un rectangle 640×448. Les deux donnent des mAP très proches (0,5446 contre 0,5449 sur le Test), mais pas identiques. Le prétraitement exact est implémenté dans `scripts/couronnes_inference.py` (`pretraiter`, `postraiter`).
- **Siamese v2, prétraitement.** Le calcul est (x/255 − moyenne)/écart-type, avec la normalisation du **checkpoint** (calculée sur le Train) et non celle de l'Étape 1. Les points d'arbres sont calés sur 2019.
- **CPU et déterminisme.** La graine 0 du v2 a été reproduite bit pour bit sur la même machine. Sur un autre CPU ou avec une autre version de torch, des écarts de l'ordre de 10⁻⁶ sont possibles.
