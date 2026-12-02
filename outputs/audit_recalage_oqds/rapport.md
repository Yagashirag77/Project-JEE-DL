# OLV-6 — Phase 2.5 : audit scientifique du recalage OQDS 2019 / 2020 / 2021

Date : 2026-11-25. Script : `scripts/audit_recalage_oqds.py` (lecture seule, déterministe, graine 20261125).
Sorties : `mesures.csv` (tuiles), `mesures_cellules_points_arbres.csv`, `resultats.json`, `figures/`.

## Verdict : **CONFIRMÉ**, mais pas sous la forme d'une translation globale de (14, −6) px

Il existe un **décalage géométrique réel** entre le contenu des rasters :
- **2021** est décalé par rapport à 2019 de **3,2 à 11 m** selon la zone (médiane 5,6 m) ;
- **2020** est décalé par rapport à 2019 de **0,5 à 13 m** selon la zone (médiane 5 m).

Les **points d'arbres du shapefile**, et donc toutes les extractions de patches, sont calés sur **2019**. En 2021, ils tombent en moyenne à environ 5,5 m de l'arbre qu'ils désignent.

Le décalage **n'est pas uniforme** :
- **2021** : par cellule de 1 km, il varie le long d'un axe unique (azimut ≈ 38°, nord-est / sud-ouest), qui porte 98,9 % de la variance ; l'écart perpendiculaire n'est que de 0,34 m ;
- **2020** : même structure, avec un axe différent (azimut ≈ 72°).

Cette signature est celle d'un **déplacement dû au relief lors de l'orthorectification** : il est proportionnel à l'erreur d'altitude et dirigé selon l'azimut de visée, propre à chaque acquisition. Faute de modèle numérique de terrain et de métadonnées d'acquisition, cela reste une hypothèse explicative et non une preuve.

Conséquence : une correction par translation globale serait **fausse**. **Aucune correction n'est introduite** (§ 6).

Le constat de la phase 2, « (14, −6) px », était exprimé dans la convention inverse (déplacement à appliquer à 2021 pour retrouver 2019). Dans la convention de cet audit, cela donne d ≈ (−14, +6) px : c'est la valeur locale des extraits examinés, qui se trouve dans la plage mesurée ici.

**Convention**, dans tout le rapport : d = (Δligne, Δcolonne) = position d'un objet dans l'image tardive moins sa position dans l'image ancienne, en pixels de 0,5 m. Δnord = −0,5·Δligne et Δest = +0,5·Δcolonne. Le signe des estimateurs a été vérifié sur un décalage synthétique connu (5, −3).

## 1. Audit des métadonnées (mission 1)

| | 2019 | 2020 | 2021 |
|---|---|---|---|
| CRS | EPSG:32633 | idem | idem |
| Transformée | (0,5 ; 0 ; 706165 ; 0 ; −0,5 ; 4513574) | idem | idem |
| Dimensions | 9727 × 14462, 3 bandes uint8 | idem | idem |
| Emprise | 706165–713396 E, 4508710,5–4513574 N | idem | idem |
| nodata, RPC, GCP, date, capteur | absents | absents | absents |
| Part de fond noir (hors parcelles) | 78,7 % | 78,7 % | 79,4 % |
| Masque noir différent de 2019 | – | 0,004 % des pixels | 0,63 % des pixels |
| Netteté (gradient / écart-type, médiane des tuiles) | 2,74 | 3,14 | 3,06 |

Lecture :
- **Grilles** : les trois rasters partagent exactement la même grille. Le contrôle d'alignement de l'Étape 1 (`prepare_oqds.py`, comparaison CRS / transformée / taille) est donc exact, mais il ne porte que sur la **grille**, pas sur le **contenu**.
- **Métadonnées** : elles ne contiennent aucune information propre à chaque acquisition. Elles ne peuvent ni confirmer ni exclure un décalage, et ne peuvent pas l'expliquer.
- **Masque noir** : il est pratiquement identique aux trois dates, et il est calé sur 2019. En 2021, il coupe des houppiers et laisse du fond de parcelle d'un côté (figures `repere_*.png`). C'est un masque vectoriel appliqué *après coup* sur une grille commune, pas une propriété des images.
- **Résolution** : les netteté sont comparables (2019 légèrement plus douce). Une différence de résolution n'explique pas des déplacements de plusieurs mètres.

## 2. Méthodes

Trois estimations indépendantes, toutes **sans fond noir** :

**B. Image contre image, par tuiles de 96 m (192 px).**
- **Tuiles retenues** : 2128 tuiles sur une grille de pas 128 m ; 370 retenues (≥ 50 % de parcelle aux trois dates).
- **Estimateur** : corrélation normalisée **masquée** (Padfield), exhaustive sur ±24 px, sous-pixel. Le fond noir dilaté n'entre jamais dans le calcul. Deux signaux : luminance et gradients.
- **Fiabilité** : pic ≥ 0,5, pic ≥ 1,2 × second pic hors ±3 px, maximum non situé au bord de la recherche.
- **Tuiles « repères »** (73) : riches en contours **non végétaux** (pistes, chemins, limites de sol nu, constructions) et peu auto-similaires, c'est-à-dire sans trame de rangées.

**D. Points d'arbres** (référence indépendante de toute corrélation d'images).
- **Principe** : le shapefile donne une position par arbre, commune aux trois dates. Pour les 74 850 arbres sains, on calcule l'image moyenne de luminance autour du point, pour chaque année. Le houppier y forme une tache sombre, dont la position donne l'écart point → arbre visible.
- **Incertitude** : 20 sous-groupes disjoints.
- **Variation spatiale** : 24 à 25 cellules de 1 km (≥ 400 arbres chacune).

**E. Garde-fou G5** : estimateur historique (corrélation de phase sur 512 px), avec et sans le fond noir, sur 40 fenêtres centrées sur des arbres.

## 3. Repères stables (mission 2)

Les vrais repères urbains (routes revêtues, bâtiments, carrefours) sont **presque tous dans le fond noir** : la zone exploitable ne contient que des parcelles d'oliviers. Les repères disponibles sont les pistes et chemins internes, les limites de sol nu, quelques constructions et arbres isolés.

**Résultats en luminance** (les gradients sont trop affectés par les changements de végétation : 12 % de tuiles fiables seulement) :

| 2019 → 2021 | Tuiles fiables | Médiane d (px) | IC95 % de la médiane | Dispersion (MAD, px) | Tuiles où d = 0 est le meilleur |
|---|---|---|---|---|---|
| Tuiles repères | 57 | (−10,0 ; +2,1) | ligne [−12,3 ; −6,7], col. [−0,2 ; 4,2] | (7,3 ; 6,3) | 0 % |
| Tuiles vergers | 222 | (−9,8 ; +1,9) | ligne [−11,8 ; −8,4], col. [1,0 ; 3,7] | (8,5 ; 6,4) | 0 % |
| Toutes | 279 / 370 | (−9,9 ; +1,9) | ligne [−11,4 ; −8,4], col. [1,1 ; 3,2] | (8,1 ; 6,5) | 0 % |

Lecture :
- **Aucune tuile n'a d = 0 pour meilleur appariement** : normes de 4,7 px (5e centile) à 23,5 px (95e centile), médiane 12,3 px. Pic médian 0,62, contre 0,13 à décalage nul.
- **Repères et vergers concordent**. Le décalage n'est donc pas un artefact de la trame des rangées ni de l'évolution des oliviers.
- **Figures avant / après** (`figures/repere_1…8_*.png`) : en niveaux de gris, avec les contours de 2019 en rouge et les points d'arbres en cyan. Sur la fenêtre 2021 non décalée (AVANT), contours et points tombent entre les houppiers et à côté des pistes ; une fois la fenêtre décalée de l'estimation (APRÈS), ils se superposent. Exemple `repere_2_l6680_c8984.png` : d = (−16, 7), pic 0,68, second 0,37, décalage nul 0,02.

Les repères sont **suffisants pour conclure à l'existence du décalage**. Ils ne le sont **pas** pour construire une correction géométrique fiable (§ 6).

## 4. Incertitude, structure spatiale et robustesse (mission 3)

### 4.1 Points d'arbres : référence indépendante

| | 2019 | 2020 | 2021 |
|---|---|---|---|
| Arbres sains utilisés | 33 594 | 34 319 | 33 081 |
| Tache du houppier, position globale (px) | (−0,05 ; +1,11) | (−1,1 ; −1,1) | (−11,43 ; +2,95) |
| Erreur type (20 sous-groupes) | (0,015 ; 0,027) | (0,26 ; 0,80) | (0,10 ; 0,08) |
| Contraste au point lui-même | **−55,5** | −6,7 | **−2,0** |
| Contraste de la tache | −57,4 | −7,3 | −14,6 |

Lecture :
- **2019** : les points sont sur les houppiers, avec moins de 0,6 m d'écart dans **chacune** des 25 cellules.
- **2021** : le point lui-même n'est plus sombre. La tache est déplacée et **étirée** (figure `points_arbres_image_moyenne.png`), parce que le décalage varie selon la zone.
- **2020** : la tache est encore plus étalée (axe est-ouest), d'où sa position globale peu informative ; la structure apparaît par cellule.

### 4.2 Structure par cellule de 1 km (décalage relatif à 2019)

| | 2021 | 2020 |
|---|---|---|
| Cellules | 24 | 24 |
| Norme min / médiane / max | 6,4 / 11,1 / 22,0 px (3,2 / 5,6 / 11 m) | 1,1 / 9,9 / 26,9 px |
| Moyenne d | (−10,6 ; +1,4) px | (−0,3 ; −3,6) px |
| Axe principal, azimut | 38° (NE–SO) | 72° (ENE–OSO) |
| Variance portée par cet axe | 98,9 % | 97,9 % |
| Écart-type perpendiculaire | 0,67 px | 1,73 px |
| Écart-type le long de l'axe | 6,4 px | 11,9 px |
| Ajustement affine (x, y) : écart-type résiduel | (4,9 ; 3,9) px | (3,9 ; 11,0) px |
| Cellules à plus de 10 px (≈ 1 espacement d'arbres) | 58 % | 50 % |
| Cellules à plus de 16 px (demi-patch de 32 px) | 17 % | 17 % |

Lecture :
- **Rotation ou échelle exclues** : l'ajustement affine n'explique pas la variation (résidus de 4 à 5 px).
- **Un seul axe** : la variation suit un axe fixe dont l'amplitude change d'une cellule à l'autre, sans gradient régulier. C'est le comportement d'un déplacement lié au relief.
- **Paire 2020 → 2021** : la composante ligne est remarquablement constante (−11,35 px, MAD 0,8), et toute la variabilité est en colonnes (MAD 10,9). C'est cohérent avec deux axes de visée différents.

### 4.3 Accord entre méthodes

| Contrôle | Résultat |
|---|---|
| Tuiles (B) vs points d'arbres (D), même cellule de 1 km | 24 cellules ; écart médian **2,3 px** ; 67 % à moins de 3 px (alors que le décalage varie de 6 à 22 px d'une cellule à l'autre) |
| Luminance vs gradients, même tuile (fiable des deux côtés) | 42 tuiles, **100 %** à moins de 1 px |
| Transitivité d(19→20) + d(20→21) = d(19→21), luminance | 90 tuiles, écart médian **0,36 px**, 95,6 % à moins de 1 px (repères : 22 tuiles, 0,37 px) |
| Garde-fou G5, fond noir inclus | 0,01 px (pic 0,15) : **ancré à zéro par le masque** |
| G5, fond neutralisé | (−12,9 ; +4,4) px en médiane, mais pic 0,04 < 0,08 : non fiable selon sa propre règle |

### 4.4 Risque de décalage d'une rangée entière

L'espacement entre arbres voisins est de 5,1 m en médiane (2,9 à 8,2 m), soit environ 10 px : du même ordre que le décalage mesuré. Le risque est donc réel. Il est écarté par quatre arguments indépendants :
1. **Le point n'est plus sur un arbre** : avec un saut d'exactement une rangée, le point 2021 tomberait sur l'arbre voisin et resterait sombre. Or son contraste passe de −55,5 à −2,0.
2. **La méthode D ne dépend d'aucune périodicité** : elle moyenne des parcelles d'orientations et d'espacements différents. Un repliement sur la trame s'y annulerait au lieu de produire une tache cohérente.
3. **Les décalages varient continûment** de 6 à 22 px selon un axe, sans regroupement sur des multiples de l'espacement.
4. **Côté tuiles** : le second pic est en médiane à 3,8 px du pic principal (épaulement, pas une rangée voisine), avec un rapport pic / second de 1,42. Les repères non périodiques donnent le même résultat que les vergers.

## 5. Conséquences sur le protocole (mission 4 ; rien n'a été modifié)

| Élément | Affecté ? | Nature |
|---|---|---|
| **Extraction des patches** (`train_improved.py`, `prepare_oqds.py`) | **Oui** | Les patches 2019 et 2021 sont extraits à la même position, calée sur 2019. Le patch 2021 de 32 px (16 m) est décentré de 3 à 11 m selon la zone : dans 58 % des cellules de plus d'un espacement d'arbres, dans 17 % de plus d'un demi-patch, auquel cas l'arbre visé peut sortir du patch. Les variables d'intensité 5 × 5 px (2,5 m) des modèles de référence en 2020 et 2021 mesurent un autre endroit que l'arbre. |
| **Étiquettes temporelles** | Pas directement | `is.infect` et `year` viennent des auteurs du jeu de données (« arbre 2019 absent en 2020/2021 »), pas de nos extractions. Nous ignorons si leur photo-interprétation a tenu compte du décalage : la qualité de ces étiquettes ne peut être ni confirmée ni infirmée ici. |
| **Entraînement du Siamese CNN v2** | **Oui, dans son interprétation** | Le modèle a appris à comparer un patch centré sur l'arbre (2019) à un patch décentré (2021), avec un décentrement qui dépend de la zone. Il n'a pas appris une comparaison « même arbre, deux dates ». Il a pu apprendre des indices de contexte robustes à ce décalage, ce qui est compatible avec sa faible sensibilité aux décalages simulés de 0,5 à 2 m, *ajoutés* au décalage existant. |
| **Test indépendant** | **Validité interne conservée, portée réduite** | Le test subit la même distorsion que l'entraînement : les métriques publiées restent une mesure exacte de *ce pipeline sur ces rasters*. Elles ne mesurent pas la performance sur des images correctement recalées, et la transposition à d'autres images, au recalage différent, n'est pas garantie. |
| **Garde-fou G5** | **Oui : aveugle sur OQDS** | Les bords du masque noir, identiques aux deux dates, ancrent la corrélation de phase à 0. L'affirmation « décalage négligeable dans OQDS (médiane 0,01 px) » du rapport v3 (§ outils) est **invalidée** par cet audit ; le rapport n'a pas été modifié. |

**Diagnostic exploratoire, pas une métrique officielle.** Il croise les scores **déjà produits** du test (`test_predictions.csv`, lu sans modification) avec l'amplitude du décalage de chaque cellule (16 cellules avec au moins 50 arbres sains) :
- score moyen des arbres sains : ρ de Spearman = 0,29 (p = 0,28) ;
- part d'arbres sains au-dessus du seuil : ρ = 0,33 (p = 0,21).

Une tendance positive est possible, mais **non significative** avec 16 cellules. Rien n'est conclu ; aucune métrique n'a été recalculée.

Affirmations existantes à réinterpréter, sans modification des documents :
- rapport v3, § outils : « décalage négligeable dans OQDS (médiane 0,01 px) » ;
- rapport v3, § outils : « le modèle y est peu sensible (PR-AUC 0,48–0,49 pour un décalage simulé de 0,5 à 2 m) », qui mesure la sensibilité à un décalage **supplémentaire** ;
- `experiments/recalage/garde_fou_G5.json` : 0 arbre signalé, conséquence de l'ancrage ;
- rapport v3, introduction : « identités d'arbres alignées », vrai pour 2019 seulement.

## 6. Pourquoi aucune correction n'est proposée

Une translation globale, par exemple de (−10,6 ; +1,4) px, laisserait des erreurs de −5 à +11 px selon la zone, et en créerait là où le décalage est faible. Une correction locale (champ de déplacement par cellule ou par parcelle) est techniquement possible à partir des mesures B et D. Elle ne remplit pas pour autant la condition posée, « confirmation par des repères stables », car :
1. **Les repères manquent** : les repères véritablement stables (routes, bâtiments) sont masqués. Les repères disponibles (pistes, sol nu) donnent 57 tuiles fiables, insuffisantes pour un champ dense.
2. **Le champ varie à courte distance** : l'écart entre tuiles d'une même cellule atteint plusieurs pixels. La précision locale d'une correction serait de l'ordre de 2 à 5 px, soit 1 à 2,5 m, encore comparable à un houppier.
3. **Une correction changerait les patches**, donc les entrées du modèle et ses métriques. Ce choix relève d'une décision explicite (nouvelle préparation, nouvel entraînement, nouveau test), hors du périmètre de cet audit.

## 7. Recommandations

1. **Documenter** la limite dans toute communication des résultats de l'Étape 1 : « contenu 2021 décalé de 3 à 11 m par rapport aux positions des arbres (calées sur 2019), variable selon la zone ; G5 aveugle sur OQDS ». Les rapports existants restent inchangés.
2. **Rendre G5 fiable**, sans toucher au chemin historique : pour les futures entrées, exclure le fond (corrélation masquée, comme dans cet audit) et signaler « non vérifiable » plutôt que 0 quand le pic est faible.
3. **Avant toute adaptation multi-source ou nouvel entraînement** :
   - obtenir les métadonnées d'acquisition WorldView-2 (angles de visée, MNT d'orthorectification) ou les produits bruts ;
   - à défaut, re-orthorectifier, ou recaler localement 2020 et 2021 sur 2019 avec un champ de déplacement validé par des repères **hors masque** (rasters non masqués, si les auteurs peuvent les fournir) ;
   - puis préparer, entraîner et évaluer à nouveau, en comparant explicitement à l'Étape 1.
4. **Contacter les auteurs du jeu de données**, pour savoir sur quelle date les points ont été saisis (2019 d'après cet audit) et comment les disparitions ont été établies malgré le décalage.

## 8. Reproductibilité et contrôles

Commande :
```
python scripts/audit_recalage_oqds.py            # complet (≈ 1 à 3 min de calcul)
python scripts/audit_recalage_oqds.py --rapide   # une tuile sur quatre
```

Lecture seule :
- aucun raster, checkpoint, modèle, métrique ni rapport de l'Étape 1 n'a été modifié ;
- le chemin historique OQDS n'est pas touché ;
- aucune correction géométrique n'est appliquée.

Tests après l'audit : FastAPI **60 / 60** (dont la non-régression OQDS bit pour bit), Spring Boot **12 / 12**. Aucune régression. Ni le code des services ni le cœur d'inférence n'ont été modifiés.

Limites de l'audit :
- **Cause non établie** : pas de MNT ni d'angles de visée, donc l'explication par le relief reste une hypothèse.
- **Pas de vérité terrain externe** : pas de points GNSS. La référence absolue est le shapefile, cohérent avec 2019.
- **Cellules de 1 km** : elles lissent les variations plus fines.
