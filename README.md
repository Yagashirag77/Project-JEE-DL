# Project-JEE-DL — OliveSmart OLV-6

**Objectif principal : détecter dans le temps les oliviers dépérissants ou morts** sur des images satellitaires
WorldView-2 de 2019, 2020 et 2021 (jeu OQDS, 0,5 m par pixel).

| Tâche | Entrée | Sortie | Modèle retenu |
|---|---|---|---|
| **Objectif principal** | 3 dates par arbre | sain / dépérissant / mort, à chaque date | CNN + GRU (3 graines) |
| Tâche A | 2 dates par arbre | disparition de la couronne (oui / non) | Siamese CNN v2 (5 graines) |
| Tâche B | photo de drone | boîte autour de chaque couronne | YOLO11n |

Les états viennent des images : « dépérissant » signifie « encore debout, mais disparu à la date suivante ». Ce n'est **pas un
diagnostic de maladie**.

## Résultats principaux (Test, zones séparées de l'entraînement)

| Objectif principal (10 142 arbres) | AP « mort 2021 » [IC 95 %] | AP « dépérissant 2020 » |
|---|---|---|
| **CNN + GRU, entraînement prolongé** | **0,657** [0,15 ; 0,82] | **0,070** |
| CNN + LSTM, entraînement prolongé | 0,624 [0,08 ; 0,81] | 0,050 |
| CNN seul (sans mémoire) | 0,409 [0,04 ; 0,61] | 0,052 |
| Régression logistique | 0,067 | 0,027 |
| Hasard | 0,023 | 0,023 |

| Tâche A (10 205 arbres) | ROC-AUC | PR-AUC | F1 | Rappel |
|---|---|---|---|---|
| **Siamese v2 (5 graines)** | 0,961 | 0,486 | 0,482 | 72,2 % |
| Siamese CNN initial | 0,874 | 0,220 | 0,322 | 34,6 % |
| TCN | 0,763 | 0,062 | 0,103 | 69,2 % |

| Tâche B (679 couronnes) | mAP50 | F1 | Temps par tuile (CPU) |
|---|---|---|---|
| **YOLO11n** | 0,839 | 0,823 | 35 ms |
| Faster R-CNN | 0,856 | 0,844 | 176 ms |

**Limites** : les morts du Test sont regroupés dans 5 blocs, d'où des intervalles larges. L'alerte un an à l'avance reste faible. Le
modèle n'est pas validé au Maroc.

## Arborescence

```
Project-JEE_DL/
├── README.md                          ce fichier
├── README_DEMARRAGE.md                installation et téléchargement des données
├── requirements.txt                   bibliothèques Python
├── OLV6_Notebook_Cours.ipynb          ★ notebook principal, à lire en premier
├── OLV6_Comparaison_Complete.ipynb    premier notebook (5 méthodes, tâche A)
├── scripts/                           code : données, entraînement, évaluation, inférence
├── services/                          application web (Spring Boot + FastAPI)
├── outputs/                           résultats, figures et modèles entraînés
├── data/                              (local) données brutes et préparées, environ 5,8 Go
├── donnees_maroc/                     (local) images marocaines de test
└── *.docx, *.pdf                      (local) rapports et explications
```

« (local) » : non envoyé sur GitHub (voir `.gitignore`).

### Notebooks

| Fichier | À quoi il sert |
|---|---|
| `OLV6_Notebook_Cours.ipynb` | Tout le projet selon les étapes du cours, déjà exécuté. La **partie 6** traite l'objectif principal ; le §6.12, l'entraînement poussé au maximum. |
| `OLV6_Comparaison_Complete.ipynb` | Première version : audit des données et comparaison de 5 méthodes (seuil, CUSUM, Isolation Forest, TCN, Siamese). |

### `scripts/`

**Objectif principal**

| Fichier | À quoi il sert |
|---|---|
| `deperissement_temporel.py` | Étiquettes sain / dépérissant / mort, entraînement LSTM / GRU / TCN / CNN, évaluation, Grad-CAM. |

**Tâche A : disparition d'arbres**

| Fichier | À quoi il sert |
|---|---|
| `audit_datasets.py` | Audit des quatre sources de données brutes. |
| `prepare_oqds.py` | Prépare OQDS : contrôle qualité, patches, découpage spatial. |
| `train_evaluate.py` | Entraîne et évalue les 5 méthodes de départ. |
| `train_improved.py` | Entraîne le Siamese v2. |
| `experiments_ablation.py` | Ablation : 1, 2 ou 3 dates, couleur, partage des poids. |
| `experiments_spatial.py` | Fuite spatiale, validation croisée, robustesse. |
| `experiments_regions.py` | Test sur des régions entières jamais vues. |
| `experiments_fiche.py` | Expériences demandées par la fiche du projet. |
| `analyses_remarques.py`, `analyses_complementaires.py` | Analyses faites en réponse aux remarques du jury. |
| `analyze_black_pixels.py` | Effet des pixels noirs sur les résultats. |
| `complementary_report.py` | Expériences complémentaires et leur synthèse. |
| `benchmark_compute.py` | Temps de calcul comparés. |
| `comparaison_finale_oqds.py` | Comparaison finale de tous les modèles de la tâche A. |

**Tâche B : détection de couronnes**

| Fichier | À quoi il sert |
|---|---|
| `couronnes_donnees.py` | Audit des annotations et découpage sans fuite. |
| `couronnes_entrainement.py` | Entraîne et compare YOLO11n et Faster R-CNN. |
| `couronnes_inference.py` | Détecte les couronnes sur une image (utilisé par l'API). |

**Décalage entre les images et prétraitement**

| Fichier | À quoi il sert |
|---|---|
| `audit_recalage_oqds.py` | Mesure le décalage entre 2019, 2020 et 2021 (3 à 11 m pour 2021). |
| `recalage.py` | Fonctions de recalage entre deux dates. |
| `recalage_oqds_experimental.py` | Étudie si une correction du décalage est possible. |
| `experience_phase27.py` | Compare le Siamese avec et sans correction. |
| `experiences_phase2.py` | Expériences de prétraitement. |
| `olv6_pretraitement.py` | Prétraitement des images satellite et drone. |
| `olv6_coordonnees.py` | Précision des coordonnées des arbres. |
| `olv6_multisource.py` | Reconnaît le type d'image et refuse celles qui ne conviennent pas. |

**Utilisation sur une nouvelle zone**

| Fichier | À quoi il sert |
|---|---|
| `olv6_inference.py` | Cœur de l'inférence du Siamese v2 (partagé avec l'API). |
| `inferer_nouvelle_zone.py` | Produit les alertes à partir de deux images et d'une liste d'arbres. |
| `carte_et_garde_fous.py` | Carte des alertes et seuils de sécurité. |
| `export_onnx_memoire.py` | Exporte le Siamese v2 en ONNX et mesure la mémoire. |
| `protocole_terrain.py` | Prépare les visites de terrain et calcule les indicateurs. |
| `collecte_images_maroc.py`, `audit_images_maroc.py` | Recherche et audit d'images marocaines. |

**Génération de documents et contrôles**

| Fichier | À quoi il sert |
|---|---|
| `build_notebook_cours.py` | Construit `OLV6_Notebook_Cours.ipynb`. |
| `build_notebook.py` | Construit `OLV6_Comparaison_Complete.ipynb`. |
| `build_pdf_report.py`, `build_report_remarques.py` | Génèrent d'anciens rapports PDF. |
| `dossier_dl_finale.py` | Rassemble les résultats dans `outputs/deep_learning_final/`. |
| `verification_dl_finale.py`, `validate_outputs.py`, `check_reproducibility.py` | Vérifient les résultats et la reproductibilité. |

### `outputs/`

| Dossier | Contenu |
|---|---|
| `deperissement/` | **Objectif principal** : scores, prédictions, Grad-CAM. `modeles/` = entraînement initial, `modeles_max/` = entraînement prolongé (contient le CNN + GRU retenu). |
| `runs/improved_v1/` | **Siamese v2 retenu** : modèles, scores, ablation, ONNX. |
| `runs/max_v1/` | Siamese v2 avec entraînement prolongé (non retenu). |
| `detection_couronnes/` | YOLO11n et Faster R-CNN : partitions, modèles, résultats. |
| `entrainement_max/` | Script qui lance tous les entraînements prolongés. |
| `models/`, `results/`, `figures/` | Modèles, scores et figures des 5 méthodes de départ. |
| `comparaison_finale_oqds/` | Comparaison finale des modèles de la tâche A. |
| `audit_recalage_oqds/`, `recalage_oqds_experimental/` | Mesure du décalage entre images et essais de correction. |
| `architecture_multisource/` | Contrôle du type d'image en entrée. |
| `deep_learning_final/` | Fiches des modèles, limites et guide de reproduction. |
| `audit_entrainement_global/` | Inventaire des données, des modèles et des entraînements. |
| `integration_yolo/`, `olivesmart_demo/` | Essais de l'application de bout en bout. |

### `services/`

| Élément | À quoi il sert |
|---|---|
| `backend-springboot/` | Application Java : exploitations, parcelles, oliviers, analyses, interface web. |
| `inference_api/` | API Python (FastAPI) qui exécute les modèles ONNX, avec ses tests. |
| `demo/` | Scripts de démonstration. |
| `docker-compose.yml` | Base PostgreSQL pour le développement (mot de passe d'exemple, à changer en production). |
| `README.md` | Démarrage et fonctionnement détaillés. |

L'application utilise le Siamese v2 et YOLO11n. Le modèle à trois états n'y est pas encore intégré.

### Documents PDF et Word (gardés en local, non envoyés sur GitHub)

| Fichier | À quoi il sert | État |
|---|---|---|
| `outputs/rapport_v3/OLV6_Rapport_6p.pdf` | **Rapport final à rendre** (6 pages), avec l'objectif principal et l'entraînement prolongé. Source : `OLV6_Rapport_6p.tex`. | ✅ à jour |
| `OLV6_Explication_Notebook_v4.docx` | Explique le notebook cellule par cellule et prépare les questions du professeur. | dernière version |
| `outputs/rapport_v3/OLV6_Rapport_v3.pdf` | Rapport long (10 pages) sur la tâche A. | ancien, sans l'objectif principal |
| `outputs/rapport_v3/ancien/OLV6_Rapport_6p_23nov.pdf` | Version du 23 novembre du rapport de 6 pages. | archive |
| `outputs/OLV6_Rapport_Actualise_Siamese_v2.pdf` | Rapport de 23 pages après l'arrivée du Siamese v2. | archive |
| `outputs/OLV6_Rapport_Final_8_Pages.pdf` | Premier rapport (8 pages, 5 méthodes). | archive |
| `outputs/OLV6_Reponses_Remarques.pdf` | Réponses aux remarques du jury, point par point. | archive |
| `outputs/Revue_scientifique_OliveSmart.pdf` | Relecture scientifique du manuscrit et corrections proposées. | archive |
| `OLV6_Explication_Notebook.docx`, `_v2`, `_v3` | Anciennes versions de l'explication du notebook. | archive |

### Fichiers non versionnés

- **Données** (`data/`, `donnees_maroc/`) : à télécharger, voir `README_DEMARRAGE.md`.
- **Poids de Faster R-CNN** (74 à 148 Mo) : à recréer avec `couronnes_entrainement.py`.
- **Images et inventaires marocains** (`outputs/validation_maroc/`) : droits d'usage à vérifier.

## Installation
Voir `README_DEMARRAGE.md`, puis `pip install -r requirements.txt`.

## Reproduire l'objectif principal
Prérequis, dans l'ordre : `prepare_oqds.py` (données OQDS), `train_improved.py` (patches 32×32 de 2019 et 2021, normalisation), puis
`experiments_ablation.py` (patches de 2020).
```
python scripts/deperissement_temporel.py audit
python scripts/deperissement_temporel.py baselines
python scripts/deperissement_temporel.py train --arch gru --seed 0 --epochs 40 --patience 12 --sched cosine --dossier modeles_max
python scripts/deperissement_temporel.py evaluer --dossier modeles_max
```
Répéter `train` pour `lstm`, `gru`, `tcn`, `cnn` et les graines 0, 1, 2 avant `evaluer`.

## Utiliser le Siamese v2 sur une nouvelle zone (par exemple au Maroc)
Prérequis : les 5 modèles ONNX (`scripts/export_onnx_memoire.py`) et les seuils des garde-fous
(`scripts/carte_et_garde_fous.py`), déjà présents dans `outputs/runs/improved_v1/experiments/`.

1. **Alertes** : deux images RGB (GeoTIFF, n'importe quel CRS projeté et résolution, rééchantillonnées à 0,5 m)
   et les arbres (GeoJSON, GPKG, SHP ou CSV x, y).
   ```
   python scripts/inferer_nouvelle_zone.py --avant 2023.tif --apres 2025.tif --arbres arbres.geojson --sortie sorties/zone1
   ```
   Sorties : `alertes.geojson` (WGS84), `alertes.csv`, `resume.json`. Décisions : `alerte_forte`, `alerte_a_verifier`,
   `pas_d_alerte`, `image_non_exploitable` (G1), `bloc_atypique` (G2), `recalage_douteux` (G5), `lot_suspendu` (G4 ;
   la décision du modèle reste dans `decision_hors_G4`). `--corriger-recalage` recale les patches au lieu de les signaler.
2. **Liste d'inspection** : toutes les alertes dans un budget de 2 % des arbres, plus un contrôle de 5 % tiré parmi
   les non-alertes (davantage près du seuil), chacun avec son poids d'échantillonnage.
   ```
   python scripts/protocole_terrain.py preparer --alertes sorties/zone1/alertes.csv --sortie sorties/zone1/terrain
   ```
   Sur le terrain, remplir `statut` (codes dans `codes_statut.json` : `present_sain`, `present_stresse`, `deperissant`,
   `mort_sur_pied`, `arrache`, `absent_autre`, `non_vu`), `cause_probable`, `photo`, `commentaire`.
3. **Indicateurs** : précision des alertes, rappel et PR-AUC estimés (pondérés), IC95 par bootstrap des blocs,
   part de chaque statut signalée par une alerte, visites par vrai positif.
   ```
   python scripts/protocole_terrain.py evaluer --liste liste_remplie.csv --sortie sorties/zone1/terrain
   python scripts/protocole_terrain.py evaluer --liste liste_remplie.csv --sortie ... --positif deperissant,mort_sur_pied
   ```
   Prévoir au moins une vingtaine de blocs de 250 m pour des intervalles de confiance exploitables.

## Auteurs
NAZIH Salma, GARTITE Yassine, TECHA Abderrahmane — 5IIR, 2026–2027.
