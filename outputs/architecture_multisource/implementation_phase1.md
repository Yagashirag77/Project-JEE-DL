# OLV-6 — Phase 1 : sécurisation multi-source (implémentation)

Date : 2026-11-24. Documents d'entrée : `architecture_multisource.md`, `profils_et_routage.json`, `etude_pretraitement.json`, `prototype/olv6_multisource.py`.

## 1. Résumé

Le contrôle de compatibilité multi-source est intégré au backend FastAPI, à la CLI et, pour les points d'intégration, au backend Spring Boot. Chaque image est profilée à partir de ses métadonnées, confrontée au type déclaré, puis la paire reçoit l'une des quatre routes. **Seule IN_DOMAIN produit un score par défaut.** REJECTED et SPECIALIZED_MODEL_REQUIRED ne créent jamais de job. EXPLORATORY est désactivé par défaut.

Sur les entrées OQDS dans le domaine, les prédictions sont **identiques bit pour bit** à celles d'avant la phase 1. Elles sont comparées à une référence figée avec le cœur d'origine (sha256 `a2698c29…`), sur 1 688 arbres et 4 cas.

| Contrainte | État |
|---|---|
| Aucun checkpoint ni poids modifié, aucun entraînement | respecté (aucun fichier `.onnx`, `.pt` ou de résultat modifié depuis la référence) |
| Métriques et rapports de l'Étape 1 intacts | respecté (`outputs/runs/improved_v1/results`, `outputs/rapport_v3` non touchés) |
| Aucun score pour REJECTED / SPECIALIZED | 422 sans job ; vérifié par test (nombre de jobs inchangé) |
| EXPLORATORY désactivé par défaut | `OLIVESMART_EXPLORATOIRE` absent → 422 `EXPLORATOIRE_DESACTIVE` |
| Métadonnée absente signalée, jamais inventée | avertissements explicites ; `capteur_verifie=false` ; profil Spring `null` si FastAPI est indisponible |
| Image marocaine lisible ≠ validée | aucune route ne vaut validation ; les orthos marocaines ne sont jamais exécutées |
| 11 tests FastAPI existants conservés | 11/11 passent, inchangés |
| Photos au sol et feuilles | non implémentées : route SPECIALIZED_MODEL_REQUIRED uniquement |

## 2. Travaux réalisés

### 2.1 Profilage à l'import (`scripts/olv6_multisource.py`, `profiler()`)

Le profil couvre :
- le nombre de bandes et leur **rôle**. Les rôles viennent des descriptions de bande, puis de l'interprétation couleur, puis d'une déclaration explicite ; sinon ils restent `inconnue` ;
- dtype, radiométrie (`uint8`, `entier_16_bits`, `reflectance_flottante`, `flottant_unite_inconnue`), percentiles 2–98 % ;
- nodata déclaré, part de pixels invalides, valeur de remplissage non déclarée ;
- CRS (projeté ou non), résolution native et sa source ;
- date d'acquisition et sa source. EXIF `DateTimeOriginal` compte comme date d'acquisition ; `TIFFTAG_DATETIME` est rapporté à part comme `date_fichier` ;
- capteur et sa source ; EXIF/XMP DJI pour les photos (modèle, hauteur, GSD estimé) ;
- couleurs distinctes, pour détecter les rendus colorisés ;
- plausibilité spectrale (NDVI) quand le proche infrarouge est identifié.

Le profil se lit sur un échantillon décimé (≤ 1 024 px de côté), ce qui reste rapide sur des orthos de plusieurs Go.

### 2.2 Cohérence avec le type déclaré

Le type déclaré (11 types, voir `GET /routes`) est confronté au type détecté (`_confronter_type`). Les incompatibilités sont des **contradictions** et entraînent un refus. Par exemple, un OQDS déclaré « drone » est refusé, tout comme une photo DJI déclarée « satellite ». Il en va de même pour :
- une déclaration de bandes contredite par les métadonnées ;
- un capteur déclaré contredit par les métadonnées.

Une date déclarée différente de la date des métadonnées donne un avertissement, et la date des métadonnées est conservée. Les noms de capteur sont canonisés : WV2, WV-02 et WorldView-2 désignent le même satellite (idem WV3, GeoEye-1, Pléiades, Pléiades Neo, Mohammed VI, Sentinel-2).

### 2.3 Refus explicites

- **Rendu cartographique colorisé** (uint8 ; ≥ 10 000 px valides ; < 5 000 couleurs ; ratio < 0,02) → REJECTED `RENDU_CARTOGRAPHIQUE`.
  - Concerne `DEM_Meknas.tif` (1 568 couleurs) et aussi `2019_WV2_NDVI.tif` d'OQDS : 4 bandes uint8 étiquetées R, G, B, mais c'est un NDVI colorisé (208 couleurs).
- **Violation du contrat d'entrée** → REJECTED : bandes non identifiées, radiométrie inconnue, absence de géoréférencement, couverture insuffisante ; types, capteurs ou radiométries différents dans la paire ; dates inversées.
- **Fichier illisible** → 422 `FICHIER_ILLISIBLE` ; **type déclaré inconnu** → 400 `TYPE_INCONNU`.

### 2.4 Permutation des bandes RGB

`read_aligned()` lisait les bandes 1, 2, 3 sans vérifier leurs rôles. Désormais :
- `bandes_rgb()` prend les indices R, G, B dans les métadonnées ou dans une déclaration explicite (`bandes_avant`, `bandes_apres`) ;
- en l'absence des deux, l'analyse est refusée (`BANDES_NON_IDENTIFIEES`) ; l'ordre 1-2-3 n'est jamais supposé ;
- un fichier BGR correctement décrit est relu en (3, 2, 1). Ses scores sont identiques à ceux du RGB d'origine (test) ;
- les bandes effectivement lues sont tracées dans `resume.bandes_rgb_lues`.

Justification : sur les orthos OLEA-PRED, l'ordre est B, G, R, RE, NIR. Une lecture positionnelle aurait inversé rouge et bleu sans aucune erreur visible.

### 2.5 Réflectance, NaN et nodata

- Aucune normalisation nouvelle. Les rasters 8 bits sont lus tels quels avec la normalisation OQDS historique.
- L'ancien étirement 2–98 % appliqué aux rasters non 8 bits est supprimé : ces rasters sont désormais refusés par le cœur (« aucune conversion radiométrique validée »).
- NaN, nodata déclaré et **valeur de remplissage non déclarée** sont exclus.
  - Ce dernier cas a été constaté sur l'ortho drone de Fkih Ben Salah : 1/65 536 sur les 5 bandes, sur 68 % de l'échantillon, alors que le nodata déclaré est NaN.
  - La détection exige une valeur quasi nulle **identique sur toutes les bandes**, ce qu'aucune réflectance réelle ne produit. Elle est signalée « à confirmer par le fournisseur ».

### 2.6 Agrégation spatiale des orthomosaïques drone (préparée, non activée)

`agreger_moyenne()` calcule, pour chaque maille de 0,5 m, la moyenne des seuls pixels source valides dont le centre tombe dans la maille. Le calcul se fait par bandes de lignes, avec `np.bincount`, et renvoie aussi le nombre de pixels contributeurs.

Le moyennage GDAL (`WarpedVRT` average) n'a pas été retenu : avec `src_nodata=NaN`, les zéros contaminent la moyenne ; avec `src_nodata=0`, les NaN se propagent.

Vérifications :
- sur un raster synthétique, le résultat est exact ;
- sur la vraie ortho FBS, un pixel de bordure contenant du remplissage a été recalculé à la main (écart < 1e-6), et aucune valeur de remplissage ne subsiste.

`grille_reflectance()` refuse le rééchantillonnage bilinéaire quand un remplissage non déclaré est présent. **L'inférence sur orthos drone reste interdite** (`inference_autorisee=false`, `INFERENCE_NON_AUTORISEE`).

### 2.7 Les quatre routes

| Route | Conditions | Score |
|---|---|---|
| IN_DOMAIN | satellite_rgb ; R, G, B identifiés (métadonnées ou déclaration tracée) ; uint8 ; résolution native 0,45–0,55 m ; CRS projeté ; WorldView-2 ou capteur **absent (avertissement)** ; même capteur ; dates dans l'ordre | oui, chemin historique |
| EXPLORATORY | lisible, hors domaine : autre capteur, autre résolution, bandes à réordonner, réflectance, drone agrégé | seulement si `OLIVESMART_EXPLORATOIRE=1`, `autoriser_exploratoire=true` **et** paire uint8 à 0,5 m ; message « EXPLORATOIRE — NON VALIDÉS » ; jamais pour la réflectance ni le drone |
| SPECIALIZED_MODEL_REQUIRED | photo au sol, feuille ou branche, image drone brute, pas de bandes RGB, résolution trop grossière | jamais |
| REJECTED | contradiction, rendu colorisé, contrat violé, paire incohérente, fichier illisible | jamais |

**Choix à valider.** Un capteur non renseigné reste IN_DOMAIN, avec un avertissement et `capteur_verifie=false`. Sans cela, les 11 tests historiques et Spring (qui envoyait jusqu'ici une requête sans capteur) seraient cassés. Durcir cette règle (capteur obligatoire) ne demande qu'une ligne dans `evaluer()`.

### 2.8 Chemin OQDS historique

Le calcul des scores n'est pas modifié : extraction, normalisation, 5 ONNX, seuil 0,718514, garde-fous G1–G5. Les seuls changements du cœur (`olv6_inference.py`) sont :
- le choix explicite des bandes, qui vaut (1, 2, 3) pour OQDS ;
- le refus des rasters non 8 bits ;
- la traçabilité des bandes lues.

### 2.9 CLI

`scripts/inferer_nouvelle_zone.py` applique la même porte d'entrée : `--capteur-*`, `--date-*`, `--autoriser-exploratoire`. Sur la paire drone → MN6 de FBS, la CLI affiche les avertissements, s'arrête sur `REJECTED` (code de sortie 1) et ne crée aucun fichier de sortie.

### 2.10 Points d'intégration Spring Boot (sans modification d'écran)

- `InferenceClient` :
  - `DemandeAnalyse` transmet `capteur_*`, `date_*` et `type_image_*` (absents si null), avec un constructeur historique conservé ;
  - nouvelles méthodes `profiler()` (`/images/profil`) et `compatibilite()` (`/compatibilite`) ;
  - un refus 422 est décodé : `InferenceException.type` reçoit le code (`ENTREE_REJETEE`…) et `.route` la route.
- `ImageParcelle` gagne des colonnes facultatives : `typeDeclare`, `typeRetenu`, `routeIndicative`, `profilJson`. `Analyse` gagne `route`. Le schéma évolue par `ddl-auto=update`, sans migration destructive.
- `ProfilageService` profile l'image à l'import, **au mieux** : si FastAPI ne répond pas, l'import réussit quand même et le profil reste null.
- Nouveau point d'accès `GET /api/parcelles/{id}/images/{imageId}/profil`, qui recalcule un profil manquant et renvoie 503 `PROFIL_INDISPONIBLE` sinon.
- `typeDeclare` est accepté à l'import, validé contre la liste des types (400 `TYPE_IMAGE_INCONNU`).
- Les DTO `ImageDto` et `AnalyseDto` exposent les nouveaux champs. Spring **ne demande jamais** le mode exploratoire.

## 3. Liste précise des modifications

**Nouveaux fichiers**

| Fichier | Contenu |
|---|---|
| `scripts/olv6_multisource.py` | profilage, détection de type, contrôles C0–C7 et P1–P5, routes, agrégation exacte, grille de réflectance |
| `services/inference_api/app/compatibilite.py` | adaptation FastAPI : profils compacts, décisions, codes HTTP |
| `services/inference_api/tests/test_multisource.py` | 22 tests |
| `services/inference_api/tests/generer_reference_oqds.py` | génération de la référence avant/après (refuse d'écraser) |
| `services/inference_api/tests/reference/oqds_reference_avant_phase1.npz` | référence figée, produite avec le cœur d'origine |
| `services/backend-springboot/.../service/ProfilageService.java` | profilage au mieux à l'import |
| `outputs/architecture_multisource/implementation_phase1.md` | ce rapport |

**Fichiers modifiés**

| Fichier | Modification |
|---|---|
| `scripts/olv6_inference.py` | `read_aligned(bandes=…)` ; refus des rasters non uint8 ; suppression de l'étirement 2–98 % ; `bandes_rgb()` ; `analyser(bandes_avant, bandes_apres)` ; `resume.bandes_rgb_lues` |
| `scripts/inferer_nouvelle_zone.py` | porte d'entrée multi-source, options capteur, date et exploratoire |
| `services/inference_api/app/config.py` | `EXPLORATOIRE_ACTIVABLE` (variable `OLIVESMART_EXPLORATOIRE`, défaut 0) |
| `services/inference_api/app/main.py` | champs déclaratifs ; porte d'entrée dans `POST /analyses` (refus 422 sans job) ; `POST /images/profil`, `POST /compatibilite`, `GET /routes` |
| `services/inference_api/app/inference.py` | transmission des bandes ; `route` et `avertissements_entree` dans les résultats ; message EXPLORATOIRE |
| `services/inference_api/app/jobs.py` | `route` dans le statut du job |
| `services/inference_api/tests/conftest.py` | `construire_zone()` réutilisable ; `donnees_maroc/` ajouté aux racines de lecture des tests |
| `services/backend-springboot/.../InferenceClient.java` | champs capteur, date et type ; `profiler()`, `compatibilite()` ; décodage des refus 422 |
| `services/backend-springboot/.../ImageParcelle.java`, `Analyse.java` | colonnes facultatives (voir 2.10) |
| `services/backend-springboot/.../AnalyseService.java` | transmission capteur, date et type ; conservation de la route en cas de refus |
| `services/backend-springboot/.../ParcelleDonneesController.java` | `typeDeclare`, profilage à l'import, `GET …/images/{id}/profil` |
| `services/backend-springboot/.../Dtos.java` | nouveaux champs des DTO ; `TYPES_IMAGE` |
| `services/backend-springboot/src/test/.../FauxServiceInference.java` | mode `REJET_422` ; `/images/profil` ; réutilisation du port initial (voir § 5) |
| `services/backend-springboot/src/test/.../OliveSmartApiTest.java` | 4 tests ajoutés ; les 8 existants sont inchangés |
| `services/README.md` | points d'accès, formats et routes, tests, limites |

## 4. Résultats des tests

### 4.1 FastAPI : 33 passés, 0 échec (94 s)

Commande : `.venv/Scripts/python -m pytest services/inference_api/tests -v`. Les 11 tests historiques de `test_api.py` passent sans modification.

Les 22 tests de `test_multisource.py` :

| Test | Vérifie |
|---|---|
| `test_oqds_bit_pour_bit_avant_apres` | cœur après phase 1 = référence d'avant, **bit pour bit** : scores, Δlum, noir_max, décalage, décisions, blocs ; 4 cas (principal, bande noire, décalé, décalé corrigé), 1 688 arbres |
| `test_api_oqds_in_domain_scores_identiques` | via l'API, capteurs « WorldView-2 » / « WV2 » (même capteur canonique), route IN_DOMAIN, scores identiques à la référence |
| `test_profil_oqds` | profil OQDS : R, G, B issus des métadonnées, uint8, 0,5 m, EPSG:32633 |
| `test_profil_drone_marocain_reel` | ortho FBS réelle : B, G, R, RE, NIR ; réflectance ; ≈ 2,3 cm ; remplissage non déclaré détecté et signalé |
| `test_profil_photo_dji_brute` | photo DJI réelle (OliveTreeCrownsDb) : capteur FC6310R et date issus de l'EXIF, GSD estimé 1,5–1,8 cm, non géoréférencée |
| `test_rendu_mnt_colorise_rejete` | `DEM_Meknas.tif` → REJECTED `RENDU_CARTOGRAPHIQUE` |
| `test_photo_dji_modele_specialise_et_declaration_contredite` | photo DJI → SPECIALIZED ; déclarée satellite → REJECTED |
| `test_declaration_contredite_oqds` | OQDS déclaré drone → REJECTED |
| `test_capteurs_differents_et_dates_inversees` | WorldView-2 vs Pléiades-1A → REJECTED ; dates inversées → REJECTED |
| `test_ndvi_colorise_oqds_rejete` | NDVI colorisé d'OQDS (étiqueté R, G, B) → REJECTED |
| `test_raster_mono_bande_sans_roles_rejete` | mono-bande sans rôles → `BANDES_NON_IDENTIFIEES` |
| `test_fichier_illisible_et_type_inconnu` | 422 `FICHIER_ILLISIBLE`, 400 `TYPE_INCONNU` |
| `test_bandes_non_declarees_rejetees_puis_declarees` | sans rôles → refus ; R, G, B déclarés → IN_DOMAIN, scores identiques |
| `test_declaration_de_bandes_contredite` | déclaration contraire aux descriptions → REJECTED |
| `test_bgr_exploratoire_desactive_par_defaut` | BGR décrit → EXPLORATORY, 422 `EXPLORATOIRE_DESACTIVE` |
| `test_bgr_exploratoire_active_selection_explicite` | mode activé : sans `autoriser_exploratoire` → 422 ; avec → lecture (3, 2, 1), scores identiques bit pour bit au RGB d'origine, message « EXPLORATOIRE » |
| `test_coeur_refuse_drone_marocain_sans_score` | le cœur refuse la réflectance drone même appelé directement |
| `test_api_drone_et_mn6_marocains` | drone ou MN6 seuls, même autorisés → `INFERENCE_NON_AUTORISEE` ; drone → MN6 → REJECTED |
| `test_api_drone_marocain_desactive_par_defaut` | drone, mode exploratoire désactivé → 422 |
| `test_agregation_drone_exacte_sans_contamination` | agrégation exacte sur synthétique et sur l'ortho FBS réelle, pixel de bord recalculé à la main |
| `test_endpoint_profil_et_compatibilite` | `/images/profil`, `/compatibilite` |
| `test_endpoint_routes` | `/routes` : quatre routes, types, mode exploratoire désactivé |

Chaque refus vérifie le code HTTP, le code métier, la route et un **nombre de jobs inchangé**, donc aucun score.

### 4.2 Spring Boot : 12 passés, 0 échec

Commande : `mvn test` avec JDK 17. Les 8 tests historiques passent. Les 4 nouveaux :
- `imageProfileeALImportEtTypeDeclareVerifie` ;
- `profilIndisponibleNeBloquePasLImport` ;
- `capteurEtDatesTransmisALAnalyse` ;
- `refusDuControleDEntreeSansAucunScore`.

### 4.3 Test de fumée sur la pile réelle (FastAPI 8000 + Spring 8081, base H2 temporaire)

| Cas | Résultat |
|---|---|
| OQDS pleine taille, 400 arbres du test, WorldView-2 | images IN_DOMAIN ; analyse TERMINEE, route IN_DOMAIN, lot ACCEPTE, 399 arbres |
| OLEA-PRED FBS : drone 2023 → MN6 | images EXPLORATORY (indicatif) ; analyse ECHEC `ENTREE_REJETEE`, route REJECTED, aucun job FastAPI, résultats en 409 |
| `DEM_Meknas.tif` déclaré satellite_rgb | `typeRetenu` = inconnu (contradiction), route indicative REJECTED |

### 4.4 Comparaison avant/après

- **Cœur, données fixes** (`test_oqds_bit_pour_bit_avant_apres`) : égalité exacte (`np.array_equal`) sur tous les champs numériques et textuels.
- **Rasters OQDS complets, 400 arbres, coordonnées exactes** : ancien et nouveau cœur ont le même écart maximal à `test_predictions.csv` de l'Étape 1, soit 1,36e-07 (précision float32).

## 5. Constats et limites

1. **Précision des coordonnées des arbres (antérieur à la phase 1).**
   - Dans le test de fumée, les coordonnées passent par un CSV WGS84 arrondi à 8 décimales (≈ 1 mm). Les scores s'écartent alors de l'Étape 1 jusqu'à 0,066, sur 121 arbres sur 399.
   - La cause : 65 % des arbres OQDS sont à moins de 0,01 px d'un bord de pixel, et la tolérance de `floor(row + 1e-4)` vaut 0,05 mm. Un arrondi millimétrique change le pixel lu.
   - L'**ancien cœur donne exactement le même écart**. Ce n'est donc pas une régression, et le cœur n'a pas été modifié pour rester strictement inchangé.
   - À traiter dans une phase ultérieure : coordonnées projetées ou pleine précision dans les imports, ou tolérance documentée.
2. **Capteur absent présumé compatible** : choix de rétrocompatibilité (voir 2.7), à valider.
3. **Fixture « noir » des tests historiques** : sa bande noire ne touche aucun arbre. G1 s'y déclenche par les zones noires natives (134 arbres dans les cas principal et noir). C'est sans effet sur la non-régression, mais ce test ne prouve pas ce qu'il annonce.
4. **Orthos marocaines** : profilées et routées, jamais scorées. La route indicative EXPLORATORY d'une image seule ne vaut pas validation. L'agrégation est prête, mais aucune conversion réflectance → 8 bits n'est validée.
5. **Remplissage non déclaré** (FBS) : déduit des données, pas des métadonnées. Il est signalé comme tel, à confirmer par le fournisseur OLEA-PRED.
6. **Plausibilité spectrale** : calculée seulement quand le proche infrarouge est identifié. C'est un indicateur, pas un filtre.
7. **Test Spring `serviceInjoignable`** : il redémarre le faux service sur un nouveau port que le contexte Spring ignore. Les tests suivants n'atteignaient plus le faux service, ce qui n'avait jusqu'ici aucun effet visible. Le faux service réutilise désormais son port initial ; le test lui-même est inchangé.
8. Les rôles de bandes déclarés manuellement sont acceptés en IN_DOMAIN quand ils donnent l'ordre (1, 2, 3) sur 3 bandes. La déclaration est tracée (`source_roles = declaration`, avertissement).

## 6. Commandes

```bash
# tests
.venv/Scripts/python -m pytest services/inference_api/tests -v
cd services/backend-springboot && JAVA_HOME="C:/Program Files/Java/jdk-17" mvn test
# référence avant/après (déjà générée ; le script refuse d'écraser)
.venv/Scripts/python services/inference_api/tests/generer_reference_oqds.py
# mode exploratoire (désactivé par défaut)
OLIVESMART_EXPLORATOIRE=1 .venv/Scripts/python -m uvicorn services.inference_api.app.main:app --port 8000
```

Aucune nouvelle dépendance Python ou Java.
