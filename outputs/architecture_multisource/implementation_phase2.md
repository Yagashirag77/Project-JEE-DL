# OLV-6 — Phase 2 : prétraitement multi-capteurs (implémentation)

Date : 2026-11-25. Suite de `implementation_phase1.md`.

## 1. Résumé

La phase 2 livre trois choses :
- des composants de prétraitement testables pour images satellites et orthomosaïques drone ;
- une règle capteur durcie, avec un mode de compatibilité historique explicite ;
- une correction isolée de la précision des coordonnées des arbres.

Aucun de ces composants ne produit de score, et aucun n'est branché sur le chemin Siamese v2.

Sur les données marocaines, le prétraitement fonctionne : masquage, agrégation exacte à 0,5 m, grilles communes. En revanche, il **ne permet pas de vérifier** deux points : la superposition drone / Mohammed VI et l'ordre des bandes drone. Ces deux incertitudes sont documentées, pas masquées.

Deux constats inattendus, détaillés au § 6 :
- un **indice fort de décalage géométrique systématique d'environ 7 m entre les rasters OQDS 2019 et 2021**, que le garde-fou G5 ne peut pas voir ;
- l'**insuffisance de la corrélation de phase par tuiles dans des vergers réguliers**, qui a conduit à ajouter des filtres d'ambiguïté.

| Exigence | État |
|---|---|
| Prédictions OQDS historiques identiques bit pour bit | oui : référence d'avant la phase 1 (test inchangé) ; 1,5e-7 contre l'Étape 1 sur les 10 199 arbres de test évaluables |
| Fichiers incompatibles toujours refusés | oui : les 22 tests de la phase 1 passent ; la paire drone → MN6 reste REJECTED |
| Capteur inconnu ≠ IN_DOMAIN pour les nouveaux imports | oui : EXPLORATORY `CAPTEUR_INCONNU` (désactivé par défaut, donc 422) |
| Anciens appels OQDS sans capteur conservés | oui : mode `COMPATIBILITE_HISTORIQUE_OQDS`, identifié dans la réponse ; aucune valeur de capteur attribuée |
| Aucun entraînement, aucun checkpoint, métrique ou rapport modifié | respecté (dates de fichiers vérifiées : rien depuis le 23/11) |
| Aucun score sur les images marocaines ; aucune validation annoncée | respecté (`modele_charge: false` consigné par les expériences) |

## 2. Composants implémentés

### 2.1 Compatibilité et capteurs (`scripts/olv6_multisource.py`)

- **`sur_grille_oqds()`** : vérifie qu'un raster est un extrait exact de la grille des rasters d'entraînement. Les critères sont : EPSG:32633, pas de 0,5 m, origine alignée sur (706165, 4513574), emprise incluse. Les constantes sont figées dans le code, pour ne pas dépendre de la présence des fichiers. Le résultat est stocké dans `Profil.grille_oqds_historique`.
- **Règle de routage**, quand le capteur n'est ni lu ni déclaré :
  - toutes les images concernées sur la grille OQDS → IN_DOMAIN, `mode_entree = COMPATIBILITE_HISTORIQUE_OQDS`, `capteur_verifie = false`, avertissement explicite ;
  - sinon → EXPLORATORY, code `CAPTEUR_INCONNU`.
- **Ce qui n'est pas fait** : aucune valeur de capteur n'est écrite. La signature est géométrique et ne prouve pas le capteur ; le rapport le dit.
- **Exposition** : `mode_entree` figure dans les réponses de `/compatibilite`, `/analyses` et des résultats. La CLI l'affiche.

### 2.2 Prétraitement (`scripts/olv6_pretraitement.py`, nouveau)

| Composant | Rôle | Garde-fous |
|---|---|---|
| `selection_bandes(profil, roles)` | indices GDAL des rôles demandés | refus si les rôles sont inconnus, absents ou ambigus ; certitude « metadonnees » ou « declaration » ; remarques si anomalies spectrales |
| `verifier_ordre_bandes(cible, ref)` | corrélation de chaque bande avec une image de référence de la même zone, toutes permutations | statuts `confirme`, `douteux`, `indecis`, `non_concluant` (meilleure corrélation moyenne < 0,5) ; option de blocs de 10 m |
| `decrire_radiometrie`, `vers_reflectance` | nature des valeurs, conversions admises | 8 bits : jamais converti en réflectance ; 16 bits : gain et offset explicites exigés (ni 1/10000, ni 1/65535 supposés) ; profondeur effective estimée (11 bits pour WV2) ; aucune conversion vers l'espace 8 bits du Siamese |
| `masque_validite`, `detecter_remplissage` | masque et décompte par cause | NaN, nodata déclaré, remplissage non déclaré (valeur identique sur toutes les bandes et fréquente), saturation, réflectance < −0,01 ; les négatifs infimes (−5,7e-10 à Settat) sont conservés |
| `plan_reechantillonnage(res)` | choix de la méthode | identité (≤ 2 %), agrégation exacte (≥ ×2), moyenne surfacique (×1,02 à ×2), bilinéaire (jusqu'à 1,2 × la cible), **refus du sur-échantillonnage** au-delà |
| `grille_alignee`, `grille_commune` | grilles à 0,5 m alignées sur une origine, intersection d'emprises | deux images préparées partagent exactement les mêmes mailles |
| `reechantillonner(path, profil, grille, roles)` | bandes choisies par rôle, ramenées sur la grille | agrégation exacte avec **reprojection des centres** si les CRS diffèrent ; GDAL après mise à NaN des invalides ; identité = copie exacte si les grilles sont alignées, réalignement bilinéaire sinon ; journal de chaque décision |
| `verifier_recalage(a, b)` | décalage par corrélation de phase sur tuiles (estimateur de G5, importé et non modifié) | une tuile n'est fiable que si (1) son pic ≥ 0,08, (2) le second pic ≤ 0,7 × le pic principal et (3) l'auto-similarité de la tuile de référence ≤ 0,6 (anti-trame) ; verdicts `aligne`, `decalage_global`, `deformation_locale`, `non_verifiable` |
| `harmoniser_radiometrie(ref, cible)` | normalisation relative affine par bande, par régression orthogonale sur pixels pseudo-invariants (itérative, MAD) | globale : ne peut pas effacer un changement local ; exclut les pixels identiques sur toutes les bandes (fond, saturation) ; **refus** si < 30 % d'invariants ou si la corrélation sur les invariants est < 0,6 ; égalisation d'histogramme et appariement moyenne / écart-type exclus |
| `preparer_paire(avant, apres)` | enchaîne tout sur une grille commune | journal complet ; `"inference": "aucune"` |

### 2.3 Précision géographique (`scripts/olv6_coordonnees.py`, nouveau, et cœur)

- **Lecture de la précision** : `decimales_coordonnees()` lit le nombre de décimales tel qu'écrit dans le CSV ou le GeoJSON. C'est la seule trace de l'arrondi : une fois converties en double, l'information est perdue.
- **Conversion** : `quantum_metres()` convertit ce nombre de décimales en mètres, selon la latitude.
- **Tolérance** : `tolerance_bord()` vaut la demi-diagonale de la cellule d'arrondi en pixels, plus la tolérance historique (1e-4). Elle est refusée (`PrecisionInsuffisante`) au-delà de 0,05 px.
- **Signalement** : `positions_ambigues()` repère les arbres dont le pixel dépend d'une convention plutôt que d'une mesure.
- **Cœur** (`olv6_inference.py`) : `load_trees(…, tolerance_bord_px=1e-4)` et `analyser(…, tolerance_bord_px=None)`. `None` donne la règle historique, **inchangée** : même code, aucune colonne ajoutée, résumé identique. Une autre valeur applique la tolérance aux pixels **et aux limites de blocs de 250 m**. Le second point était nécessaire : 30 arbres OQDS sont exactement sur une limite de bloc, et sans lui, des décisions changeaient malgré des scores identiques. Elle ajoute aussi la colonne `position_ambigue` et un résumé `precision_coordonnees`.
- **API** : champ `precision_coordonnees` (mètres ou `"auto"`) ; 400 `PRECISION_INSUFFISANTE` ou `PRECISION_ILLISIBLE`. **CLI** : `--precision-coordonnees`.

## 3. Comparaison des prétraitements avant / après

### 3.1 Agrégation des orthos drone vers 0,5 m (bande R, grille commune EPSG:26191)

« Avant » = méthodes GDAL naïves ; « après » = agrégation exacte.

| | Settat (2,2 cm, ×22) | Fkih Ben Salah (2,3 cm, ×22) |
|---|---|---|
| Pixels source par maille | 1 à 529 | 1 à 529 |
| Mailles sans donnée | 10,7 % | 60,7 % |
| Implémentation phase 1 (`agreger_moyenne`) | identique bit pour bit | identique bit pour bit |
| GDAL `average` sans masquage : écart relatif médian | 0,5 % | 0,3 % |
| GDAL `average` : mailles à écart > 5 % | 822 (0,3 %) | 1 716 (1,5 %) |
| GDAL `average` : mailles « valides » qui ne contiennent que du remplissage | 43 | **177 139** |
| GDAL plus proche voisin : écart relatif médian | 24,8 % | 12,3 % |
| GDAL plus proche voisin : mailles à écart > 5 % | 88,7 % | 76,2 % |

Lecture :
- à Fkih Ben Salah, le rééchantillonnage naïf transforme le remplissage non déclaré (1/65 536, 68 % de l'ortho) en 177 139 mailles de « réflectance » fictive ;
- le plus proche voisin, lui, ne garde qu'un pixel sur environ 500 : son bruit d'échantillonnage dépasse 10 % ;
- l'agrégation exacte élimine ces deux défauts.

### 3.2 Masquage (échantillon natif)

| | Settat drone | Settat MN6 | FBS drone | FBS MN6 |
|---|---|---|---|---|
| NaN | 15,1 % | 12,4 % | 0 % | 66,3 % |
| Remplissage non déclaré | – | – | **67,7 % (1,526e-5 sur les 5 bandes)** | – |
| Réflectance < −0,01 | 0 | 0 | 0 | 0 |

### 3.3 Réalignement identité (OQDS)

Un extrait de 2048 × 2048 px rééchantillonné sur sa propre grille donne une copie **bit pour bit** de la lecture directe. La méthode « identité » ne modifie donc pas les données dans le domaine.

### 3.4 Harmonisation radiométrique

| Cas | Résultat |
|---|---|
| Synthétique OQDS : cible = 1,15 × réf + 8, plus 120 × 120 px remplacés par du sol | gains 0,86957 (vrai : 0,86957), offsets −6,9565 (vrai : −6,9565), 92 % d'invariants ; écart hors zone 0,0 ; **changement dans la zone conservé** : 154,2, égal au changement réel |
| Même cas, égalisation d'histogramme (exclue) | changement dans la zone conservé ici (zone de 0,3 % de l'image), mais écart de 0,53 DN imposé à **toute** l'image ; le risque croît avec l'étendue du changement |
| OQDS réel, 2019 → 2021 | **refusée** : corrélation sur invariants 0,23–0,36 (contenu très changé, et décalage du § 6.1) |
| Settat, drone → MN6 | **refusée** : corrélation −0,04 à 0,01 |
| FBS, drone → MN6 | **refusée** : corrélation 0,10 à 0,18 |

La première version de ce composant acceptait la paire marocaine : elle ajustait une droite quasi horizontale (gain ≈ 0) sur un nuage sans relation, ce qui écrasait tout contraste. Elle produisait aussi un gain bloqué à 1 sur OQDS, à cause de l'amas de pixels noirs hors parcelles. Les deux défauts ont été corrigés (exclusion des pixels identiques sur toutes les bandes, seuil de corrélation). Les tests verrouillent les deux comportements.

## 4. Précision géographique : coordonnées exactes et arrondies

Les 10 205 arbres du test OQDS ont été scorés sur les rasters complets. 66,2 % sont posés à moins de 1e-6 px d'un bord de pixel ; la médiane des autres est à 0,5 px, au centre du pixel. Les écarts sont mesurés par rapport aux coordonnées exactes (UTM), elles-mêmes à 1,5e-7 de l'Étape 1.

| Coordonnées | Règle | Tolérance (px) | Pixels changés | Scores changés | Écart max | Décisions hors G4 changées | Arbres signalés ambigus |
|---|---|---|---|---|---|---|---|
| WGS84, 9 décimales | historique | 1e-4 | 151 | 149 | 0,098 | 2 | – |
| | correction | 0,00026 | **0** | **0** | 0 | **0** | 6 749 |
| WGS84, 8 décimales | historique | 1e-4 | 3 446 | 3 390 | 0,116 | 35 | – |
| | correction | 0,00166 | **1** | **1** | 0,006 | **0** | 6 750 |
| WGS84, 7 décimales | historique | 1e-4 | 3 652 | 3 586 | 0,124 | 41 | – |
| | correction | 0,0157 | 4 | 4 | 0,069 | 0 | 6 757 |
| WGS84, 6 décimales | historique | 1e-4 | 3 757 | 3 699 | 0,147 | 47 | – |
| | correction | **refusée** (0,156 px > 0,05) | – | – | – | – | – |
| UTM au cm | historique | 1e-4 | 4 | 4 | 0,069 | 0 | – |
| | correction | 0,0142 | 4 | 4 | 0,069 | 0 | 6 757 |

Lecture :
- **la règle historique est fragile** : même à 9 décimales (0,1 mm), 151 arbres changent de pixel ;
- **la correction retrouve les coordonnées exactes** à 9 décimales, et à 8 décimales à un arbre près. Cet arbre est réellement à 0,0014 px sous un bord : il est dans la bande d'incertitude et il est signalé ;
- **les résidus de 7 décimales et du cm** (4 arbres) sont des arbres proches d'un bord sans être dessus. Aucune règle ne peut les attribuer sans ambiguïté ; ils sont signalés ;
- **le signalement « ambigu » couvre environ 66 % des arbres OQDS** : leur pixel dépend d'une convention, ce qui est une propriété du jeu de données ;
- **le chemin de reproduction historique n'est pas modifié** : correction uniquement sur demande explicite (API ou CLI).

## 5. Données marocaines : ce que le prétraitement établit et n'établit pas

**Établi :**
- **masquage et grilles** : ortho drone et MN6 de chaque site masquées puis ramenées sur une grille commune alignée à 0,5 m, en EPSG:26191 (Settat 506 × 624, FBS 625 × 467) ;
- **méthodes de rééchantillonnage** : agrégation exacte ×22 pour le drone. Pour MN6 : bilinéaire à Settat (0,513 m) ; identité avec réalignement bilinéaire à FBS (0,504–0,506 m), car la grille n'est pas alignée ;
- **remplissage** : le remplissage non déclaré de FBS est détecté et exclu ;
- **sur-échantillonnage** : refusé, par exemple drone vers 1 cm ;
- **route de la paire drone → MN6** : toujours REJECTED (types et résolutions différents) ; aucun score.

**Non établi :**
- **Superposition drone / MN6** : la corrélation pixel à pixel est nulle (Settat −0,03 ; FBS 0,10), et le reste à 2 m et à 10 m. La recherche exhaustive (±24 px, NDVI) trouve des maxima faibles et incohérents entre sites : Settat (−12, 4) px avec r = 0,13 ; FBS (20, 16) px avec r = 0,26. Les tuiles de corrélation de phase sont ambiguës (auto-similarité médiane 0,41 à Settat et 0,73 à FBS) ou dispersées. Conclusion : le décalage n'est pas mesurable de façon fiable ; il pourrait atteindre plusieurs mètres et ne pas être une simple translation.
- **Ordre des bandes drone** : la confrontation à MN6 est **non concluante** sur les deux sites, par pixel comme par blocs de 10 m (meilleure corrélation moyenne ≤ 0,10), précisément faute de superposition.
- **Indices physiques défavorables** : bleu > vert sur la végétation ; NIR < rouge sur sol nu ; réflectance bleue anormalement haute (0,27 sur la végétation à FBS, 0,17 à Settat ; 0,50 sur les pixels clairs de Settat) ; NDVI proche de 0 sur les pixels sombres. Ces indices sont compatibles avec un problème d'étalonnage radiométrique, un étiquetage de bandes erroné, ou les deux. Rien ne permet de trancher. Les scripts R des auteurs utilisent les noms de couches du fichier tels quels.
- **Dates et capteurs** : absents des métadonnées des quatre fichiers. Aucune valeur n'est supposée.

## 6. Constats et limites scientifiques

### 6.1 Décalage apparent entre OQDS 2019 et 2021 (indice fort, non établi)

> **Mise à jour (phase 2.5)** : décalage **confirmé**, mais variable selon la zone (3 à 11 m en 2021, par rapport à 2019 et aux points d'arbres), et non une translation globale. Voir `outputs/audit_recalage_oqds/rapport.md`. Le « (14, −6) » ci-dessous est exprimé dans la convention inverse (2021 → 2019).

La méthode : recherche exhaustive (±16 px) sur 6 extraits de 512 px tirés au hasard (≥ 80 % de parcelles), fond hors parcelles masqué.

| Extrait (ligne, col.) | Luminance : meilleur décalage, r (r à 0) | Gradients : meilleur décalage, r (r à 0) |
|---|---|---|
| 4532, 11412 | (15, −6), 0,45 (0,11) | (13, −5), 0,36 (0,10) |
| 2506, 12277 | (−6, 10), 0,53 (0,24) | (−6, 10), 0,46 (0,12) |
| 4875, 8228 | (15, −6), 0,42 (0,06) | (15, −7), 0,37 (0,06) |
| 2356, 13434 | (12, −4), 0,46 (0,20) | (12, −3), 0,36 (0,10) |
| 5448, 7961 | (15, −7), 0,38 (0,19) | (15, −7), 0,28 (0,17) |
| 4946, 8015 | (14, −5), 0,25 (0,08) | (15, −7), 0,23 (0,09) |

Lecture :
- sur 5 extraits sur 6, répartis sur toute la scène, l'appariement est 2 à 6 fois meilleur à environ (14, −6) px, soit **≈ 7 m en lignes et 3 m en colonnes**, qu'à décalage nul ;
- la cohérence entre parcelles d'orientations différentes plaide contre un simple artefact de trame ;
- **sans masquer le fond**, la corrélation à décalage nul remonte à 0,55–0,73. Les bords du masque de parcelles, identiques aux deux dates, ancrent la mesure sur zéro.

C'est très probablement pour cela que G5 (fenêtres de 512 px fond compris) mesure 0,01 px sur ces zones.

Ce n'est pas établi : le contenu change fortement entre les deux dates (dépérissement, élagage), et la vérification visuelle reste non concluante (`phase2/figures/oqds_decalage_2019_2021.png`). Il faut une vérification par points d'appui stables (bâtiments, carrefours).

S'il se confirme, ce décalage concerne aussi les données d'entraînement de l'Étape 1. Il ne remet pas en cause la reproduction bit pour bit, mais il en change l'interprétation : le modèle compare des patchs de 16 m décalés d'environ 7 m. **Rien n'a été modifié** : ni modèle, ni G5, ni métriques. C'est à traiter explicitement avant toute adaptation.

### 6.2 Recalage dans les vergers réguliers

La corrélation de phase par tuiles de 64–128 px est peu fiable dans les vergers : pics faibles (≈ 0,1, contre 0,95 pour un vrai décalage) et pics secondaires dus à la trame.

Deux filtres ont été ajoutés : rapport des pics, et auto-similarité de la tuile de référence. Ils rendent le verdict honnête (`non_verifiable` sur trame pure ; 121 tuiles OQDS sur 259 écartées), mais ils ne créent pas d'information là où il n'y en a pas.

### 6.3 Autres limites

- **Signature de grille OQDS** : elle identifie un extrait géométrique, pas un capteur. Une image tierce posée sur cette grille hériterait du mode historique ; le mode est affiché pour cette raison.
- **Harmonisation** : globale et affine. Elle ne corrige ni la BRDF, ni les ombres, ni les différences de date phénologique. Elle n'est jamais appliquée au Siamese v2.
- **16 bits** : aucun gain ni offset fournisseur n'est disponible dans les données actuelles ; la conversion reste bloquée.
- **Correction de précision** : elle repose sur les décimales écrites dans le fichier. Spring stocke des doubles et ne transmet pas encore cette précision ; voir § 8.
- **Tests sur données réelles** : ils dépendent de `data/` et `donnees_maroc/`, non versionnés, et sont ignorés si ces dossiers sont absents.

## 7. Tests exécutés

| Suite | Résultat |
|---|---|
| FastAPI, `test_api.py` (historiques, inchangés) | 11 / 11 |
| FastAPI, `test_multisource.py` (phase 1, inchangés) | 22 / 22, dont non-régression OQDS bit pour bit |
| FastAPI, `test_pretraitement.py` (nouveau) | 27 / 27 |
| **Total FastAPI** | **60 passés, 0 échec** (115 s) |
| Spring Boot (`mvn test`, JDK 17) | 12 / 12 (aucun code Spring modifié en phase 2) |

Les 27 nouveaux tests couvrent :
- **compatibilité capteur** : signature de grille ; ancien appel OQDS en mode historique, sans capteur inventé ; copie décalée de 0,25 m sans capteur → EXPLORATORY `CAPTEUR_INCONNU`, puis 422 sans job ; même copie avec capteur → IN_DOMAIN ; paire marocaine toujours REJECTED ;
- **bandes** : sélection par rôle (BGR → 3, 2, 1 ; refus sans rôles ; déclaration tracée) ; détection d'une permutation R/NIR ; `non_concluant` sur images sans rapport ;
- **radiométrie et masquage** : refus des conversions arbitraires ; gain explicite appliqué ; profondeur 11 bits ; masque par cause ; remplissage 1/65 536 détecté ; négatif infime conservé ;
- **rééchantillonnage** : 7 plans ; grille alignée ; agrégation exacte égale à la moyenne de blocs (remplissage jamais moyenné) ; reprojection vers un fuseau UTM voisin sans contamination ; identité bit pour bit sur OQDS ;
- **recalage** : décalage connu (3, −2) retrouvé à 0,003 px près ; bruit non fiable ; trame périodique déclarée ambiguë ;
- **harmonisation** : gains et offsets retrouvés, changement local conservé ; refus documentés ;
- **coordonnées** : décimales (CSV, polygone GeoJSON), quantum, refus à 6 décimales, ambiguïtés ; pixels restaurés par la correction ; API en mode historique (scores changés, aucune colonne ajoutée) et corrigé (scores de référence bit pour bit hors arbres ambigus ; 400 `PRECISION_INSUFFISANTE`) ;
- **Maroc** : `preparer_paire` FBS sans score ; incertitudes des capteurs signalées ; refus du sur-échantillonnage.

## 8. Fichiers

**Nouveaux**

| Fichier | Contenu |
|---|---|
| `scripts/olv6_pretraitement.py` | composants de prétraitement |
| `scripts/olv6_coordonnees.py` | précision des coordonnées |
| `scripts/experiences_phase2.py` | trois expériences |
| `services/inference_api/tests/test_pretraitement.py` | 27 tests |
| `outputs/architecture_multisource/phase2/maroc_pretraitement.json`, `oqds_pretraitement.json`, `coordonnees_precision.json` | résultats des expériences |
| `outputs/architecture_multisource/phase2/figures/maroc_grilles_communes.png`, `oqds_decalage_2019_2021.png` | figures |
| `outputs/architecture_multisource/phase2/cache/*.npz` | grilles marocaines à 0,5 m (12 Mo), régénérables ; peuvent être supprimés |
| ce rapport | – |

**Modifiés**

| Fichier | Modification |
|---|---|
| `scripts/olv6_multisource.py` | `GRILLE_OQDS`, `sur_grille_oqds`, `Profil.grille_oqds_historique` ; règle capteur et `mode_entree` dans `evaluer` |
| `scripts/olv6_inference.py` | paramètre optionnel `tolerance_bord_px` (défaut = règle historique) ; colonne `position_ambigue` et résumé en mode correction seulement |
| `services/inference_api/app/main.py` | champ `precision_coordonnees`, codes 400, `mode_entree` |
| `services/inference_api/app/inference.py` | transmission de la tolérance ; `position_ambigue` si présent ; `mode_entree` |
| `scripts/inferer_nouvelle_zone.py` | `--precision-coordonnees` ; affichage du mode d'entrée |
| `services/README.md` | règle capteur, précision, prétraitement, tests |

## 9. Prochaines étapes pour une adaptation future du modèle aux drones

1. **Lever le doute sur OQDS 2019 / 2021 (§ 6.1)** : points d'appui stables, mesure du décalage par zone ; décider s'il faut recaler les rasters pour les prochaines expériences. Les résultats de l'Étape 1 restent ceux publiés.
2. **Obtenir les métadonnées OLEA-PRED** : modèle de caméra, ordre des bandes, méthode d'étalonnage (panneau de réflectance), dates d'acquisition, valeur de remplissage. Sans elles, l'ordre des bandes et la radiométrie restent incertains.
3. **Recaler drone et satellite** sur des points d'appui terrain (GNSS) ou par recalage élastique ; mesurer l'erreur résiduelle avant tout usage conjoint.
4. **Constituer un jeu drone annoté au Maroc** (arbres vivants, dépérissants, disparus), avec protocole terrain (`scripts/protocole_terrain.py`) et séparation spatiale des ensembles. C'est la condition de toute validation.
5. **Définir l'espace d'entrée d'un modèle drone** : réflectance agrégée à 0,5 m (rendue possible par `reechantillonner`) ou résolution native. Aucune conversion vers le 8 bits OQDS ne doit être bricolée ; un nouveau modèle, ou une adaptation explicite, avec ses propres métriques.
6. **Câbler la précision des coordonnées dans Spring** : mémoriser les décimales à l'import et transmettre `precision_coordonnees`.
7. **Seulement ensuite**, et sur décision explicite : entraînement ou adaptation, évaluation sur zones marocaines indépendantes, puis activation éventuelle d'une route dédiée. La route EXPLORATORY reste désactivée par défaut.
