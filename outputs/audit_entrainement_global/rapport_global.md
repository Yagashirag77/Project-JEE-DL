# OLV-6 — Audit global de l'entraînement et de la préparation à l'intégration

- **Date du constat** : 2026-11-26, 06:57.
- **Nature** : audit en lecture seule.
  - Aucun entraînement, aucune évaluation, aucun téléchargement n'a été lancé.
  - Aucun checkpoint, dataset, service ni rapport antérieur n'a été modifié.
  - Les processus en cours n'ont pas été interrompus.
- **Livrables** :

| Fichier | Contenu |
|---|---|
| `inventaire_datasets.csv` | Datasets |
| `inventaire_modeles.csv` | 17 entrées (M01–M17) |
| `suivi_entrainements.csv` | État constaté des entraînements |
| `matrice_integration.csv` | Fonctionnalité × dataset × modèle × statut |
| `audit_equite.md` | Équité de la comparaison des cinq modèles |
| `plan_entrainement.md` | Stratégie d'entraînement |
| `resume_executif.md` | Résumé pour un lecteur non spécialiste |

**Note d'indépendance.** Les entraînements de la phase 2.7 ont été lancés lors de la session de travail précédente. Cet audit se borne à constater leur état. Il n'en tire aucun résultat, puisqu'aucun n'existe encore.

## 1. Datasets (détail : `inventaire_datasets.csv`)

| Dataset | Tâche réelle | Étiquettes disponibles | A servi à entraîner ? | Preuve |
|---|---|---|---|---|
| **OQDS** (Pouilles, WorldView-2 0,5 m, 2019–2021) | Disparition apparente d'olivier entre deux dates | `is.infect` binaire (2 069 positifs sur 71 956 arbres retenus) | **Oui** : seul dataset d'entraînement de tous les modèles de détection | `outputs/results/PHASE_B_C_PROTOCOL.md` |
| **NEON Tree Crowns** | Couronnes d'arbres forestiers (États-Unis) | Polygones, taxon, `plantStatus` (~7 900 arbres) ; **aucune image dans le projet** | **Non** | `outputs/results/neon_metadata.json` |
| **Olive Hyperspectral** | Stress spectral | `possible_inf` : 76 arbres, 6 positifs ; les 8 cubes ne sont reliables à aucune ligne | **Expérience exploratoire seulement** (CV 3 plis, modèle non sauvegardé) | `outputs/results/complementary_experiments.json` |
| **OliveTreeCrownsDb** (drone, Meknès) | Détection de couronnes | 33 479 boîtes d'olivier (classe unique), 46 photos sources | **Non** (contrôle qualité des boîtes seulement) | `outputs/results/crownsdb_metadata.json` |
| **OLEA-PRED** (Settat, Fkih Ben Salah) | Rendement / SPAD | 99 arbres : SPAD, rendement, sol ; une seule date ; aucune disparition | **Non** | `donnees_maroc/INVENTAIRE.md` |

Deux constats importants :
- **Le décalage géométrique d'OQDS est confirmé** (`outputs/audit_recalage_oqds/rapport.md`). L'image 2021 est décalée de 3 à 11 m par rapport à 2019 et aux points d'arbres ; l'image 2020, de 0,5 à 13 m.
- **CrownsDb est le seul dataset d'oliviers marocains annoté**, et il n'a jamais servi.

## 2. Modèles et checkpoints (détail : `inventaire_modeles.csv`)

| Classe | Modèles |
|---|---|
| **ENTRAÎNÉ ET ÉVALUÉ** | M01 seuil d'intensité, M02 CUSUM (deux règles calibrées), M03 Isolation Forest, M04 Siamese CNN initial, M05 TCN, M06 **Siamese CNN v2** (ensemble de 5 graines) |
| **EXPÉRIMENTAL** (évalué, non destiné au déploiement) | M07 ablations, M08 variantes, M09 CV spatiale, M10 CV régionale, M11 contrastif/hybride/Optuna, M12 MLP temporel, M13 régression logistique hyperspectrale (sans checkpoint) |
| **ENTRAÎNÉ, contrôle technique** | M14 graine 0 reproduite (phase 2.7) |
| **EN COURS** | M15 conditions C, D, A′, C′ (phase 2.7) |
| **ABSENT** | M16 détecteur de couronnes, M17 modèle photo/feuilles |

**Dénombrement des checkpoints** :

| Emplacement | Contenu |
|---|---|
| `outputs/models/` | 8 `.pt` et 5 `.joblib` (Étape 1) |
| `outputs/runs/improved_v1/models/` | 8 `.pt` et l'ensemble |
| `experiments/onnx/` | 5 `.onnx` |
| `experiments/*/models/` | 71 `.pt` |
| `phase27/modeles/` | 5 `.pt` au constat, dont 2 provisoires |

**Un checkpoint n'est pas un modèle fiable.** Le seul modèle chargé par l'application est M06 : `scripts/olv6_inference.py`, fonction `charger_modele`, lit `siamese_ensemble_best.pt`, les 5 ONNX et `garde_fous_resume.json`. Sa fiabilité est établie uniquement en interne sur OQDS :
- PR-AUC Test 0,486, IC95 [0,110 ; 0,729] ;
- PR-AUC Test de 0,138 à 0,400 en validation croisée régionale (`experiments/regions/regions.csv`) ;
- entraîné sur des paires décalées.

## 3. Entraînements en cours, phase 2.7 (détail : `suivi_entrainements.csv`)

État constaté à 06:57, sans rien supposer au-delà :

| Condition | Prévu | Terminé | En cours | Checkpoints présents |
|---|---|---|---|---|
| Contrôle (graine 0 historique) | 1 | **1** : reproduit bit pour bit | – | `controle_seed0_historique.pt` |
| A, B (modèle historique, évaluation seule) | 0 entraînement | – | – | Non commencé (évaluation non lancée) |
| C (2021 corrigé) | 5 graines | 1 | graine 20262106, époque 2 | `C_seed0.pt`, `C_seed1.pt` (provisoire) |
| D (contrôle historique) | 5 graines | 1 | graine 20262106, époque 14 | `D_seed0.pt`, `D_seed1.pt` (provisoire) |
| C′, A′ (partition 1 km) | 5 + 5 | 0 | en file d'attente | aucun |
| Évaluation | – | – | – | Non lancée |

- **Processus** : 2 entraînements actifs (`entrainer D` depuis 06:30, `entrainer C` depuis 06:45). Chacun apparaît comme 2 processus (lanceur `.venv` et interpréteur `uv`) : ce n'est **pas** un doublon.
- **Intégrité** :
  - Les journaux sont cohérents.
  - Les fichiers `historique_entrainement_*.csv`, `scores_val_*.npy` et `*_normalisation_train.npz` ne seront écrits qu'à la fin de chaque condition.
  - **Un fichier `X_seedk.pt` présent ne prouve pas que la graine k soit terminée** : il est écrit dès la première époque.
  - L'évaluation (`evaluer`) vérifie seulement l'existence des 20 checkpoints. Elle échouerait toutefois sur la normalisation absente d'une condition inachevée. Il faut attendre les lignes « X : terminé » des deux journaux avant de la lancer.
- **Risque d'écrasement** : relancer `entrainer C` (ou D, A′, C′) réécrirait les `*_seed*.pt` de la condition.

## 4. Équité (détail : `audit_equite.md`)

| Comparaison | Verdict |
|---|---|
| Les 5 modèles de l'Étape 1 entre eux | **Imparfaite mais défendable** |
| Siamese v2 face aux 5 | **Imparfaite** ; défendable seulement face au Siamese initial |
| Supériorité générale ou au Maroc | **Invalide** |

Pour les 5 modèles de l'Étape 1, les étiquettes, la partition et la règle de seuil sont identiques. En revanche, les entrées diffèrent : rendu NDVI non calibré sur 2,5 m et 3 dates pour quatre modèles, RGB sur 8 m et 2 dates pour le Siamese. Les réseaux sont sous-entraînés (6 à 8 époques, 1 graine). Le décalage OQDS pénalise davantage les modèles à petite fenêtre.

Pour le Siamese v2, le budget de recherche est très supérieur à celui des autres modèles. Face au Siamese initial, le gain est de +0,241 [0,075 ; 0,351].

## 5. Intégration (détail : `matrice_integration.csv`)

| Statut | Fonctionnalités |
|---|---|
| **Opérationnel** | Gestion exploitations / parcelles / oliviers ; import et profil multi-source des images ; analyse de paire IN_DOMAIN par le Siamese v2 avec les garde-fous G1–G4 ; historique ; export GeoJSON ; carte |
| **Opérationnel techniquement, fiabilité non établie hors OQDS** | La détection de disparition elle-même |
| **Prototype** | G5 et l'option « corriger le recalage » (aveugles sur OQDS) ; mode exploratoire (désactivé) ; prétraitement multi-capteurs (non branché) ; recalage TPS et Siamese réentraîné (phase 2.6/2.7) |
| **Absent, refus explicite par le routage** | Analyse drone ; localisation de couronnes ; santé / stress ; photos d'arbres ou de feuilles |
| **Bloqué par les données** | Validation au Maroc (pas de seconde date, pas de disparitions) |

Point positif : l'interface affiche déjà que le résultat est une « disparition apparente », pas un diagnostic, et que le modèle n'a pas été validé au Maroc (`services/backend-springboot/src/main/resources/static/index.html:16-20`).

En revanche, la case « corriger le recalage (G5) » (ligne 79) laisse croire à une correction vérifiée, alors que l'audit montre que G5 ne mesure pas le décalage réel sur OQDS.

## 6. Réponses aux dix questions

1. **Combien de modèles sont réellement entraînés ?**
   - **6 modèles officiels** (Étape 1 et v2). Parmi eux, 2 sont des règles calibrées (seuil, CUSUM) et 4 sont appris (Isolation Forest, Siamese initial, TCN, Siamese v2).
   - S'y ajoutent **une quinzaine de variantes expérimentales** (71 checkpoints : ablations ×5, variantes ×3, CV spatiale ×3 schémas, CV régionale, contrastif, hybride, Optuna, MLP temporel) et une régression logistique hyperspectrale non sauvegardée.
   - Tous les modèles de détection ont été entraînés sur OQDS seulement.
2. **Combien sont réellement évalués ?**
   - Les 6 modèles officiels, sur le Test OQDS historique, avec IC par blocs (`model_comparison_test.csv`, `bootstrap_ci_test.csv`).
   - Les variantes expérimentales l'ont aussi été sur Validation et Test.
   - Aucun modèle n'a d'évaluation externe.
3. **Combien sont intégrés et activés ?**
   - **Un seul** : le Siamese v2 (5 ONNX), pour les paires IN_DOMAIN.
   - Les baselines ne sont pas exposées par l'API.
4. **Quels datasets n'ont pas encore servi à un entraînement ?**
   - **NEON, OliveTreeCrownsDb, OLEA-PRED** et les autres collectes marocaines.
   - L'hyperspectral n'a servi qu'à une validation croisée exploratoire.
5. **Notre comparaison des cinq modèles est-elle équitable ?**
   - Elle est **imparfaite mais défendable**, pour conclure que, sur OQDS, le Siamese classe mieux les disparitions apparentes que les méthodes d'intensité.
   - Elle ne l'est pas pour conclure à une supériorité à budget égal ou transférable (voir § 4).
6. **Que devient le Siamese CNN v2 après la découverte du décalage ?**
   - Il **reste le modèle intégré**, à titre de démonstration validée en interne sur OQDS. Il n'est pas remplacé tant que la phase 2.7 n'est pas évaluée.
   - Son interprétation change : il compare un patch centré à un patch décentré. L'ablation `only_2021` atteint déjà 0,283 de PR-AUC, ce qui montre qu'une grande part du signal vient de l'image 2021 seule.
   - La phase 2.7 dira si le recalage aide (C − D). Même dans ce cas, aucun déploiement n'est prévu sans validation indépendante.
7. **Quelles fonctionnalités fonctionnent aujourd'hui ?**
   - Gestion des exploitations ; import et profil des images ; analyse de disparition sur paire WorldView-2 0,5 m avec les garde-fous G1–G4 ; historique ; export.
   - Démonstration bout en bout réussie sur OQDS : écart de 1,5e-7 avec l'Étape 1 (`outputs/olivesmart_demo/demo_bout_en_bout.json`).
8. **Quelles fonctionnalités ne sont que des prototypes ?**
   - G5 / corriger le recalage ; mode exploratoire ; prétraitement multi-capteurs ; recalage TPS ; modèles de la phase 2.7 ; candidats couronnes NDVI (heuristique).
   - Les routes drone, photo et feuilles ne font que refuser proprement.
9. **Que faut-il entraîner ensuite ?**
   - D'abord, terminer et évaluer la phase 2.7 : aucun nouvel entraînement à lancer.
   - Puis un **détecteur de couronnes drone sur CrownsDb**, avec une partition par photo source.
   - Pas de modèle de santé ni de feuilles : les étiquettes manquent (`plan_entrainement.md`).
10. **Qu'est-ce qui est indispensable avant de finaliser l'application ?** Voir le plan ci-dessous, catégorie « Indispensable ».

## 7. Plan d'action

### INDISPENSABLE AVANT LIVRAISON

1. **Laisser finir la phase 2.7**, puis lancer `python scripts/experience_phase27.py evaluer` une seule fois. Appliquer le verdict pré-enregistré. Ne rien déployer, quel que soit le résultat.
2. **Corriger la présentation de G5** dans l'interface et la documentation. La case « corriger le recalage (G5) » doit être retirée ou marquée « expérimental, non vérifié », puisque G5 est aveugle sur OQDS. C'est une modification de service : elle est à décider par vous, pas faite ici.
3. **Fiche modèle du Siamese v2** jointe à `/model/info` et au rapport. Elle doit indiquer :
   - les données (OQDS seulement) et la cible (disparition apparente) ;
   - le Test 0,486 [0,110 ; 0,729] et la CV régionale 0,14–0,40 ;
   - l'entraînement sur paires décalées ;
   - le Test déjà consulté et l'absence de validation externe.
4. **Matrice « fonctionnalité → preuve »** dans le README de l'application, reprenant `matrice_integration.csv`, pour qu'aucun écran ne laisse croire à un modèle qui n'existe pas (drone, santé, photos).
5. **Rejouer les suites de tests**, sans modification : FastAPI 60 tests et Spring 12 tests, verts au 2026-11-25. Conserver le journal comme preuve de non-régression.

### RECOMMANDÉ SI LE TEMPS LE PERMET

1. **Entraîner le détecteur de couronnes CrownsDb** (priorité 2 du plan). C'est le seul nouveau modèle justifié par des étiquettes présentes. Il couvrirait les routes drone, aujourd'hui de simples refus.
2. **Rééquilibrer la comparaison des 5 modèles** : même budget, plusieurs graines, CV régionale pour toutes les familles. Cela renforcerait la défense scientifique.
3. **Envoyer la demande de seconde acquisition** à OLEA-PRED (fiche prête), pour rendre possible une première mesure de fausses alertes au Maroc.

### RECHERCHE FUTURE

1. Ré-orthorectification rigoureuse d'OQDS, à partir des rasters non masqués et des RPC WorldView-2, puis réentraînement sur des paires recalées.
2. Localisation d'oliviers sur satellite par supervision ponctuelle (points OQDS 2019).
3. Module santé ou stress, si un dataset suffisamment grand et étiqueté est obtenu.
4. Modèle de maladies foliaires sur photo, si un dataset licite est obtenu (aucun aujourd'hui).
5. Validation externe complète au Maroc : deux dates, inventaire complet des arbres, disparitions confirmées sur le terrain.
