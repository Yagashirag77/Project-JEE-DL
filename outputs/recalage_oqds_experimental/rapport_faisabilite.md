# OLV-6 — Phase 2.6 : faisabilité d'une correction géométrique des rasters OQDS

Date : 2026-11-25. Script : `scripts/recalage_oqds_experimental.py` (sous-commandes `mesurer`, `comparer`, `zones`).
Point de départ : `outputs/audit_recalage_oqds/` (décalage confirmé, variable selon la zone, contenu 2020 / 2021 décalé par rapport à 2019 et aux points d'arbres).

## Verdict : **PARTIELLEMENT FIABLE**

| Paire | Verdict | Résumé |
|---|---|---|
| **2021 → 2019** | **Partiellement fiable** | Un champ de déplacement estimé **uniquement à partir des images** (spline plaque mince exacte sur 1324 mesures) ramène les houppiers de 2021 sous les points d'arbres. Résidu arbre par arbre : 1,0 px en médiane (0,5 m) ; 67 % à 1 px ou moins ; 86,5 % à 2 px ou moins. Le critère a priori sur l'erreur d'interpolation n'est **pas** atteint (90e centile 2,8 px > 2 px), et aucune zone ne garantit un 90e centile de 1 m. Avec une tolérance de 1,5 m, 86 % des arbres sont couverts. |
| **2020 → 2019** | **Non fiable** | Seules 35 % des tuiles sont mesurables. Erreur d'interpolation : 1,9 px en médiane, 7 px au 90e centile. 44 % des arbres seulement sont à 1 px ou moins. Aucune zone ne satisfait même une tolérance de 2 m. |

**Conséquence.** Un **nouvel entraînement expérimental est justifié, mais seulement pour la paire 2019 / 2021 et seulement sous les conditions du § 7**. C'est le scénario B : sous-ensemble corrigé avec exclusion de zones définie sans étiquette, partition historique conservée, et résultat présenté comme exploratoire. Aucune amélioration des performances n'est annoncée : rien n'a été entraîné ni évalué côté modèle.

Rien n'a été modifié : ni les rasters, ni les checkpoints, ni les métriques et rapports de l'Étape 1, ni les services. Les images corrigées n'existent qu'en mémoire, échantillonnées autour des points de validation. Aucune étiquette (`is.infect`, `year`, `target`) n'est lue par le script.

## 1. Méthodes envisageables (mission 1)

| Méthode | Principe | Données requises | Applicable maintenant ? |
|---|---|---|---|
| M0 aucune correction | référence | – | – |
| M1 translation globale | médiane des décalages | appariements d'images | oui, mais inadaptée (décalage non uniforme) |
| M2 affine globale | 6 paramètres, ajustement robuste | idem | oui, inadaptée (l'audit montre un champ non affine) |
| M3 recalage par blocs | médiane des mesures par bloc de 250 m, 500 m ou 1 km | idem | oui |
| M4 affines locales | affine pondérée par un noyau gaussien de largeur h | idem | oui |
| M5 champ régulier (TPS) | spline plaque mince par composante, lissage s ; pas d'extrapolation à plus de 300 m | idem | oui |
| M6 champ à axe fixe | M5 contrainte à l'axe principal observé par l'audit, plus une composante perpendiculaire constante | idem | oui |
| M7 points de contrôle | TPS ajustée **uniquement** sur les tuiles « repères » (contours non végétaux : pistes, sol nu, constructions) | repères stables | oui, mais les repères sont rares (293 tuiles) |
| Ré-orthorectification rigoureuse | modèle de capteur et MNT, à partir des produits non orthorectifiés | **RPC WorldView-2, produits bruts ou Ortho Ready, MNT** | **non** : absent des fichiers |
| Modèle physique de parallaxe | déplacement = f(altitude, angles de visée) | **MNT, angles d'acquisition** | **non** |
| Points d'appui sur routes et bâtiments | repères urbains stables | **rasters non masqués** | **non** : masqués dans OQDS |
| Points d'appui GNSS | vérité terrain absolue | **campagne terrain** | **non** |

## 2. Expériences (mission 2)

**Mesures** (`mesurer`, images seules) :
- **Tuiles** : 160 px (80 m) tous les 128 px (64 m), retenues si elles contiennent au moins 50 % de parcelle aux trois dates ; 1597 tuiles.
- **Estimateur** : corrélation normalisée **masquée** de l'audit, exhaustive sur ±32 px. Le fond noir et le nodata n'entrent jamais dans le calcul.
- **Filtres de fiabilité** (anti-périodicité) : pic ≥ 0,5 ; pic ≥ 1,2 × second pic hors ±3 px ; maximum non situé au bord de la recherche ; auto-similarité du gradient < 0,6 (trame de rangées dominante exclue).
- **Tuiles fiables** : 1324 pour 2019 → 2021 (83 %, dont 293 repères) ; 557 pour 2019 → 2020 (35 %).
- **Bruit de mesure** : la transitivité d(19→20) + d(20→21) − d(19→21) vaut 0,40 px en médiane sur 539 tuiles, soit environ 0,28 px par mesure.

**Évaluation**, en deux temps séparés :
1. **Validation croisée sur les tuiles** (images seules), selon trois schémas :
   - interpolation : 10 plis aléatoires ; distance testée 64 m ;
   - groupes spatiaux de 250 m : distance médiane 90 m ;
   - groupes spatiaux de 500 m : distance médiane 128 m, jusqu'à 264 m au 90e centile.

   Les arbres réels sont à **33 m** en médiane de la tuile fiable la plus proche (85 m au 90e centile). La validation d'interpolation est donc la plus proche de l'usage, et elle reste pessimiste.
2. **Validation indépendante sur 30 000 points d'arbres**, jamais utilisés pour ajuster quoi que ce soit, sans étiquette :
   - **(a) tache du houppier** dans l'image moyenne de 2021 corrigée, comparée à 2019, globalement et par cellule de 1 km ;
   - **(b) contrôle arbre par arbre** : autour de la position corrigée, meilleur décalage résiduel δ (|δ| ≤ 4 px, en deçà de l'espacement des arbres d'environ 10 px, donc sans repliement sur la trame) maximisant la NCC 32 × 32 avec 2019. On rapporte |δ| pour les arbres bien appariés (NCC ≥ 0,6).

### 2.1 Résultats 2021 → 2019 (paramètre retenu par la validation d'interpolation)

| Méthode (paramètre) | CV interp. médiane / p90 (px) | CV 500 m médiane / p90 (px) | Résidu tache, global / médiane des cellules (px) | Cellules < 1,5 px | Arbres bien appariés | Résidu arbre médian | Arbres ≤ 1 px / ≤ 2 px |
|---|---|---|---|---|---|---|---|
| M0 aucune | 11,8 / 23,0 | 11,8 / 23,0 | 12,0 / 11,6 | 0 % | 14 % | 4,5 | 0 % / 0 % |
| M1 translation | 7,2 / 18,9 | 7,3 / 19,1 | 1,9 / 3,5 | 17 % | 46 % | 3,6 | 15 % / 26 % |
| M2 affine globale | 7,4 / 18,0 | 7,6 / 18,7 | 1,3 / 4,4 | 11 % | 46 % | 3,6 | 13 % / 25 % |
| M3 blocs (500 m) | 3,5 / 11,4 | – (non évaluable) | 0,8 / 0,7 | 78 % | 69 % | 2,2 | 21 % / 37 % |
| M4 affine locale (h 0,2 km) | 2,8 / 7,3 | 4,7 / 12,7 | 0,9 / 0,9 | 77 % | 79 % | 2,2 | 23 % / 41 % |
| **M5 TPS (s = 0)** | **0,86 / 2,82** | 2,65 / 8,51 | **0,47 / 0,39** | **100 %** | **86 %** | **1,0** | **67 % / 86,5 %** |
| M6 axe fixe (s = 0) | 0,91 / 2,83 | 2,66 / 8,51 | 0,48 / 0,43 | 100 % | 86 % | 1,0 | 64 % / 86 % |
| M7 repères seuls (s = 0) | 2,1 / 7,1 | 3,6 / 11,4 | 0,36 / 0,55 | 86 % | 80 % | 1,4 | 39 % / 59 % |

Pour M5, le résidu de la tache est de 0,39 px sur les points du **test**, et la NCC arbre par arbre médiane passe de 0,02 (brute) à 0,69 ; elle est de 0,67 sur le test. Le contraste au point, en luminance, passe de −2 (brute) à −39, contre −55 en 2019 : la superposition est largement rétablie, sans être parfaite. Le reste de l'écart vient du résidu géométrique et des changements réels (élagage, éclairage).

Lecture :
- **Toute contrainte de régularité dégrade la correction** : le lissage de la TPS, les blocs, les affines, et même l'axe fixe (M6 ≈ M5, sans gain). Le champ varie à moins de 100 m. C'est cohérent avec un déplacement lié au relief local et incompatible avec un modèle simple.
- **Les repères seuls (M7) ne suffisent pas** : trop peu nombreux, ils imposent des interpolations sur de grandes distances. Les tuiles de vergers filtrées contre la trame sont indispensables. Plusieurs contrôles montrent qu'elles ne sont pas biaisées par la périodicité : transitivité de 0,4 px, résidus arbre par arbre centrés (biais moyen (−0,13 ; +0,11) px), 1,8 % seulement en butée à 4 px, et accord avec les repères dans l'audit.
- **Validation par points** : M5 satisfait tous les critères fixés a priori (résidu global ≤ 1 px, ≥ 80 % des cellules < 1,5 px, couverture ≥ 90 %).
- **Validation par tuiles** : M5 échoue au critère a priori, 90e centile ≤ 2 px (2,82 px en interpolation à 64 m, 8,5 px à 500 m).

### 2.2 Résultats 2020 → 2019

| Méthode | CV interp. médiane / p90 | Cellules < 1,5 px | Arbres bien appariés | Résidu arbre médian | ≤ 1 px / ≤ 2 px |
|---|---|---|---|---|---|
| M0 aucune | 13,5 / 25,9 | 0 % | 17 % | 3,6 | 7 % / 17 % |
| **M5 TPS (s = 0)** | 1,89 / 6,97 | 89 % | 59 % | 1,4 | 44 % / 64 % |
| M6 axe fixe | 3,0 / 7,2 | 72 % | 59 % | 2,2 | 17 % / 37 % |

2020 n'est utilisée que par les variables d'intensité des modèles de référence, pas par le Siamese v2. Elle est **non corrigeable de façon fiable** avec les données actuelles : 65 % des tuiles ne sont pas mesurables, à cause du contraste et des changements, et 15 % des arbres sont en butée de la recherche résiduelle.

## 3. Incertitude et zones (§ 6 du script)

**Courbe erreur–distance de M5** (2021 → 2019), mesurée uniquement sur les tuiles : erreur hors pli en fonction de la distance à la mesure la plus proche.

| Distance à la tuile fiable la plus proche | Médiane (px) | p90 (px) |
|---|---|---|
| 40–70 m | 0,96 | 2,93 |
| 70–100 m | 1,69 | 5,49 |
| 100–150 m | 2,68 | 6,60 |
| 150–250 m | 4,44 | 10,15 |
| 250–400 m | 4,56 | 13,51 |

Sous 40 m (la moitié des arbres), la validation croisée ne peut rien mesurer : le pas de grille est de 64 m. On applique la classe 40–70 m, ce qui est **conservateur** puisque l'erreur croît avec la distance. Les résidus arbre par arbre (1,0 px en médiane) confirment que l'erreur réelle aux arbres est plus faible que cette borne.

| Règle de zone (définie sur les tuiles, sans point ni étiquette) | Arbres couverts | dont test | Validation dans la zone (arbre par arbre) |
|---|---|---|---|
| **p90 prédit ≤ 2 px (1 m), seuil fixé a priori** | **0 %** | 0 % | – |
| p90 prédit ≤ 3 px (1,5 m) : arbres à moins de 70 m d'une mesure fiable | **85,9 %** | 86,4 % | 88 % bien appariés ; résidu médian 1,0 px ; 68 % ≤ 1 px ; 88 % ≤ 2 px ; 0,9 % en butée |
| 2020, p90 ≤ 3 px ou ≤ 4 px | 0 % | 0 % | – |

Sur l'ensemble des 77 086 arbres, et non plus l'échantillon de 30 000, la zone B couvre **86,1 %**. Les zones exclues (≈ 14 % des arbres) sont les parcelles isolées ou peu contrastées, à plus de 70 m d'une tuile mesurable : carte `figures/champ_et_incertitude_2019_2021.png`. La liste par arbre est dans `zones_exclusion_2021.csv` (identifiant, coordonnées, distance, p90 prédit ; aucune étiquette).

## 4. Protocole sans fuite de données (mission 3)

1. **Les données historiques restent figées** : rasters, patches `.npy`, `oqds_splits.csv`, checkpoints, métriques et rapports de l'Étape 1. Tout jeu corrigé vit dans un dossier distinct, avec le champ de déplacement versionné (cache des mesures, méthode, paramètre, empreinte du script).
2. **Estimation de la transformation** : uniquement des appariements image contre image (2019 ↔ 2021). Ni points d'arbres, ni étiquettes, ni partition. Ce recalage n'est pas supervisé : il utilise aussi les images des zones de test, comme le ferait n'importe quelle inférence sur une nouvelle zone. Aucune information d'étiquette ne peut transiter par cette étape.
3. **Hyperparamètres de la correction et règle d'exclusion** : choisis sur les tuiles seulement (validation croisée et courbe erreur–distance), jamais sur les points ni sur les performances du modèle.
4. **Qualité du recalage** : évaluée sur la géométrie des points, sans étiquette, et rapportée séparément pour l'apprentissage, la validation et le test. Elle est **découplée** de l'évaluation du modèle : aucune décision de recalage ne doit dépendre d'une métrique du Siamese.
5. **Partition** :
   - on conserve la partition historique (blocs de 250 m, `oqds_splits.csv`), seule condition de comparabilité avec l'Étape 1 ;
   - le champ varie à moins de 100 m, mais n'est pas dérivé des étiquettes : il ne crée pas de fuite entre blocs ;
   - **analyse de sensibilité recommandée** : une partition par blocs de 1 km (graine figée, stratifiée), pour vérifier que les conclusions ne dépendent pas de la proximité entre blocs d'apprentissage et de test ;
   - le test historique a déjà été consulté à l'Étape 1 : toute conclusion forte exigera une zone ou une acquisition indépendante.
6. **Évaluation du modèle** :
   - mêmes architecture, hyperparamètres, graines et sélection sur la validation que pour le Siamese v2 ; un seul passage sur le test, avec des critères enregistrés avant ;
   - comparaison appariée avec l'Étape 1 **sur exactement le même sous-ensemble d'arbres** (bootstrap par blocs).

## 5. Scénarios (mission 4)

### A. Correction suffisamment fiable : nouveau jeu complet

- **Statut** : **non retenu**. Les critères a priori ne sont pas atteints sur les tuiles, 14 % des arbres sont trop loin d'une mesure, et 2020 n'est pas corrigeable.
- **Avantages s'il l'était** : comparaison directe sur tout le test ; jeu unique.
- **Risques** : appliquer une correction dont l'erreur dépasse 1,5 m au 90e centile sur 14 % des arbres, ce qui réintroduit du bruit géométrique de façon non contrôlée ; donner une fausse impression de données « propres ».
- **Conséquences pour le Siamese v2** : réentraînement obligatoire (le checkpoint actuel a appris des paires décalées) ; métriques non comparables à l'Étape 1 sans précaution.

### B. Correction partielle : sous-ensemble fiable (**recommandé pour 2019 / 2021**)

- **Contenu** : patches 2021 lus en p + d_TPS(p) (interpolation bilinéaire) pour les 86 % d'arbres situés à moins de 70 m d'une mesure fiable ; le reste est exclu et listé. 2019 reste intact, et les points restent ceux du shapefile, non transformés.
- **Avantages** :
  - résidu géométrique d'environ 0,5 m en médiane, 16 fois plus petit que le patch de 16 m, au lieu de 3 à 11 m ;
  - règle d'exclusion définie sans étiquette ;
  - partition historique conservée.
- **Risques** :
  - **biais de sélection** : les zones exclues (parcelles isolées, peu contrastées) peuvent différer en prévalence de disparitions. À contrôler sur l'apprentissage et la validation seulement, puis à rapporter sur le test sans rien ajuster ;
  - **résidus non nuls** : environ 12 % des arbres de la zone ont un résidu supérieur à 2 px ;
  - **changement de taille des ensembles** : test réduit d'environ 14 %, donc intervalles de confiance plus larges (déjà ± 0,3 à l'Étape 1).
- **Conséquences pour le Siamese v2** :
  - réentraînement expérimental sur le sous-ensemble, puis comparaison appariée à l'Étape 1 *restreinte au même sous-ensemble* ; les prédictions historiques peuvent être filtrées sans être recalculées ;
  - l'application du checkpoint actuel aux patches corrigés n'est qu'un **diagnostic** : changement de distribution, pas une métrique officielle ;
  - les modèles de référence utilisant 2020 doivent être exclus ou marqués comme non corrigés.

### C. Correction impossible : nouvelles données

- **Statut** : **s'applique à 2020**, et à la partie exclue de 2021.
- **Recommandation** : demander aux auteurs du jeu de données ou au fournisseur Maxar :
  - les rasters **non masqués**, pour des points d'appui sur routes et bâtiments ;
  - les produits **WorldView-2 bruts ou Ortho Ready** avec **RPC**, angles de visée, dates, et le MNT d'orthorectification, pour une ré-orthorectification rigoureuse ;
  - à défaut, une campagne de **points GNSS** sur des repères stables.
- **Avantages** : correction physiquement fondée, valable partout, y compris pour 2020.
- **Risques** : délais, coûts et licence ; aucune garantie d'obtention.
- **Conséquences pour le Siamese v2** : jusque-là, les résultats de l'Étape 1 restent valides seulement dans leur portée actuelle (pipeline appliqué à des rasters non recalés ; cf. audit, § 5).

## 6. Écarts au protocole initial, déclarés

1. **Sélection des hyperparamètres** : la validation croisée par groupes de 500 m, prévue au départ, ne peut pas évaluer des blocs de 500 m ou moins. Elle mesure en outre une extrapolation (128 à 264 m) éloignée de l'usage (33 m). La sélection a été faite sur la validation d'**interpolation** ; les trois schémas sont rapportés. M5 avec s = 0 est le meilleur dans **tous** les schémas, donc ce choix ne change pas la méthode retenue.
2. **Grilles d'hyperparamètres** : elles ont été élargies après un premier passage (s ∈ {0,01 ; 0,1} pour M5 ; s = 0 pour M6 et M7 ; h = 0,07 km pour M4) pour que la comparaison soit équitable. Les résultats de M5 avec s = 0 sont identiques d'un passage à l'autre.
3. **Zone a priori** : elle était d'abord calculée par demi-échantillonnage des groupes de 500 m (incertitude d'extrapolation : 2 px en médiane, zone vide). Elle a été remplacée par la courbe erreur–distance, et les arbres à moins de 40 m reçoivent la classe 40–70 m. Le seuil de décision fixé a priori (1 m) est **conservé** et donne une zone vide ; la tolérance de 1,5 m est une **proposition**, présentée comme telle.
4. **Critère de validation croisée non atteint** : il n'a pas été assoupli après coup. C'est la raison du verdict « partiellement fiable » et non « fiable ».

## 7. Un nouvel entraînement expérimental est-il justifié ?

**Oui, de façon limitée** : un entraînement **exploratoire** du Siamese v2 sur 2019 / 2021 corrigé (scénario B), à toutes les conditions suivantes :

1. **Jeu de données** : nouveau dossier, non écrasant ; champ M5 avec s = 0 figé (mesures en cache, version du script) ; règle d'exclusion « distance à une mesure fiable > 70 m » appliquée à toutes les partitions ; 2020 non utilisée.
2. **Comparabilité** : partition historique, architecture, hyperparamètres et graines du v2 inchangés ; sélection et seuil choisis sur la validation uniquement.
3. **Critères enregistrés avant l'entraînement** : PR-AUC et rappel au seuil de validation, avec IC95 par bootstrap de blocs ; comparaison appariée avec l'Étape 1 sur le même sous-ensemble. On ne conclut à une amélioration que si l'IC de la différence exclut 0.
4. **Contrôles** :
   - même évaluation sur la partition par blocs de 1 km (sensibilité) ;
   - performance selon la distance à la mesure et selon le résidu local prédit ;
   - part de positifs exclus, comparée entre apprentissage, validation et test.
5. **Communication** : résultat qualifié d'« exploratoire ». Le test a déjà été consulté et la correction n'est que partiellement fiable ; une validation sur une zone ou une acquisition indépendante reste nécessaire avant tout usage opérationnel.
6. **Aucun déploiement** : le chemin historique OQDS, les services FastAPI et Spring et les checkpoints actuels restent inchangés. La correction n'est pas appliquée au système en production.

Un entraînement **non** justifié : sur 2020 corrigée, sur l'ensemble de la scène sans exclusion, ou avec une correction ajustée sur les points d'arbres ou les étiquettes.

## 8. Limites

- **Référence de validation** : c'est le shapefile (calé sur 2019), pas une vérité terrain absolue. La correction recale 2021 sur 2019, sans garantir l'exactitude absolue d'aucune des deux.
- **Contrôle arbre par arbre** : il ne porte que sur les arbres bien appariés (NCC ≥ 0,6). Les autres (12 à 14 % pour 2021 corrigée) mêlent arbres réellement changés et éventuels échecs de correction, qu'on ne peut pas séparer sans étiquette.
- **Échantillon** : 30 000 points sur 77 086 (graine figée).
- **Cause physique non établie** (cf. audit) : pas de MNT ni de métadonnées d'acquisition.

## 9. Fichiers et reproduction

```
python scripts/recalage_oqds_experimental.py mesurer    # ≈ 4 min : cache_mesures_denses.csv (images seules)
python scripts/recalage_oqds_experimental.py comparer   # ≈ 40 min : comparaison_methodes.csv, resultats.json, figures
python scripts/recalage_oqds_experimental.py zones      # ≈ 10 min : incertitude, zones, cartes, exemples
```

Contenu de `outputs/recalage_oqds_experimental/` :

| Fichier | Contenu |
|---|---|
| `rapport_faisabilite.md` | ce rapport |
| `comparaison_methodes.csv` | une ligne par méthode × paramètre × paire : trois schémas de validation croisée ; pour le paramètre retenu, validation par points, arbre par arbre, et critères |
| `resultats.json` | détail par paire : bruit de mesure, distances, validation par cellule, courbes erreur–distance, zones |
| `cache_mesures_denses.csv` | les 1597 mesures de décalage (trois paires) |
| `incertitude_points_*.npz` | correction, distance et p90 prédit aux 30 000 points |
| `zones_exclusion_2021.csv` | les 77 086 arbres : distance à une mesure fiable, p90 prédit, zone B (sans étiquette) |
| `figures/cv_erreurs_methodes.png` | erreurs cumulées, interpolation et 500 m |
| `figures/points_image_moyenne_avant_apres.png` | houppier moyen : 2019, 2021 brute, translation, TPS |
| `figures/champ_et_incertitude_2019_2021.png`, `figures/champ_et_incertitude_2019_2020.png` | amplitude du champ, p90 prédit, zones exclues |
| `figures/exemple_correction_*.png` | tuiles repères corrigées par une prédiction **hors pli** (la tuile montrée est exclue de l'ajustement) |
