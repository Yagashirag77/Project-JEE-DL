# OliveSmart OLV-6 — Contrats d'intégration des modèles (pour l'équipe JEE)

Date : 29/11/2026. Nature : **audit et documentation uniquement**. Aucun service, endpoint, modèle, checkpoint ni métrique n'a été modifié ; aucun service n'a été démarré.

Ce document décrit comment le **DL Service** (FastAPI, Python, port 8000) expose les deux modèles finaux, et ce que les microservices JEE (dont l'Analysis Service, port 8084) doivent lui fournir et en attendre.

**Sources auditées** (le code fait foi en cas de divergence) :
- DL Service : `services/inference_api/app/main.py`, `services/inference_api/app/couronnes.py`, `services/inference_api/app/inference.py`, `services/inference_api/app/jobs.py`, `services/inference_api/app/compatibilite.py`, `services/inference_api/app/config.py` ;
- cœurs d'inférence : `scripts/olv6_inference.py` (Siamese v2), `scripts/olv6_multisource.py` (contrôle d'entrée), `scripts/couronnes_inference.py` (YOLO11n) ;
- architecture : `services/README.md`, `outputs/architecture_multisource/architecture_multisource.md`, `outputs/integration_yolo/api_couronnes.md` ;
- fiches : `fiches_modeles/siamese_cnn_v2.md`, `fiches_modeles/yolo11n_couronnes.md`.

> **Réserve.** Les conventions propres aux microservices JEE (Analysis Service sur 8084, enveloppe `ApiResponse`, Eureka) ne sont décrites dans **aucun document du dépôt**. Elles sont prises ici telles qu'énoncées dans la demande d'audit : enveloppe de réponse commune, découverte par Eureka, GeoJSON en WGS84, arbres identifiés par `tree_id`. Le détail exact du format `ApiResponse` est à confirmer par l'équipe JEE.

---

## 0. En une page

| | Siamese CNN v2 — analyse temporelle | YOLO11n — détection de couronnes |
|---|---|---|
| Question traitée | Une couronne présente à la date 1 a-t-elle **apparemment disparu** à la date 2 ? | Où sont les couronnes d'olivier sur cette image drone ? |
| Ce n'est **pas** | un diagnostic de maladie (Xylella ou autre), ni un état sanitaire | un diagnostic, ni une détection de disparition, ni un comptage certifié |
| Entrée | 2 GeoTIFF RGB 8 bits ≈ 0,5 m (WorldView-2) + fichier d'arbres géoréférencé avec `tree_id` | 1 image drone RGB 8 bits ≈ 1,7 cm/px (JPEG, PNG ou GeoTIFF) |
| Sortie | 1 ligne par `tree_id` : score, décision, catégorie, garde-fous, lon/lat WGS84 | 1 boîte par couronne : pixels, score, diamètre ; lon/lat et polygone WGS84 si l'image est géoréférencée |
| Appel | `POST /analyses` → 202 → `GET /analyses/{id}` (polling) → `GET /analyses/{id}/results` | `POST /couronnes/detections` → 202 → `GET /couronnes/detections/{id}` → `…/resultats` |
| Seuil | 0,718514 (fixé sur la Validation) | 0,39451 (fixé sur la Validation) |
| Identité du modèle | `modele.checkpoint_sha256` (`889543ba…`) | `modele.onnx_sha256` (`78c19475…`) |
| Dépendance à Spring, Eureka, base métier | **aucune** | **aucune** |

**Verdict : COMPATIBLE AVEC ADAPTATIONS.** Aucune adaptation ne touche les modèles. Les adaptations nécessaires portent sur les microservices JEE et le déploiement (voir § 6).

---

## 1. Contrats d'entrée

### 1.A Siamese CNN v2 — analyse temporelle

| Élément | Contrat | Où c'est appliqué |
|---|---|---|
| Type d'image | **Deux GeoTIFF** (ou autre raster GDAL : `.tif`, `.tiff`, `.vrt`, `.img`, `.jp2`) : une image « avant », une image « après » | `olv6_multisource.py` |
| Type de scène | `satellite_rgb`. Photos drone brutes, photos au sol, photos de feuilles, rendus cartographiques : refusés ou orientés vers « modèle spécialisé requis » | `controles_image` C0 |
| Radiométrie | **uint8 uniquement**. Réflectance flottante et entiers 16 bits : non convertis (aucune conversion validée) | `read_aligned`, C4 |
| Bandes | 3 bandes **R, G, B identifiées** par les métadonnées (interprétation couleur ou descriptions). Sinon, l'appelant doit déclarer le rôle de chaque bande (`bandes_avant`, `bandes_apres`, par exemple `["R","G","B"]`). **Jamais déduites de la seule position.** Les bandes supplémentaires (PIR…) sont ignorées après sélection explicite | `bandes_rgb`, C2 |
| Ordre des canaux transmis au réseau | R, G, B (NCHW), patch 32×32 px | `scorer` |
| Résolution | **0,5 m** (domaine validé : 0,45 à 0,55 m natif). Rapport de résolution entre les deux images ≤ 1,25. Plus grossier que 0,6 m : refusé. Plus fin : hors domaine (exploratoire, désactivé par défaut) | C3, P3 |
| Géoréférencement | Obligatoire. L'image « avant » doit être en **CRS projeté métrique** (par exemple UTM). L'image « après » est reprojetée (bilinéaire) sur la grille à 0,5 m de l'image « avant » | `reference_grid`, `read_aligned` |
| Normalisation | Faite par le DL Service, **à ne pas reproduire côté JEE** : (x/255 − m)/s, m = [0,5994 ; 0,6177 ; 0,5749], s = [0,2724 ; 0,2635 ; 0,2784] (Train OQDS, lues dans le checkpoint) | `scorer` |
| Capteur | **WorldView-2**, lu dans les métadonnées ou déclaré (`capteur_avant`, `capteur_apres`). Même capteur aux deux dates. Capteur absent : hors domaine, sauf extrait exact de la grille OQDS historique | `_domaine_capteur`, P2 |
| Dates | Facultatives. Si les deux sont connues (métadonnées ou `date_avant` / `date_apres`, format AAAA-MM-JJ), « avant » doit précéder « après », sinon refus `ORDRE_DES_DATES`. Domaine d'apprentissage : écart d'environ 2 ans (2019 → 2021) | P5 |
| Données géographiques des arbres | Fichier **GeoJSON, GPKG, SHP**, ou **CSV** avec colonnes `x`, `y` + `crs_csv` obligatoire. Points ou polygones (le centroïde est pris). CRS quelconque mais **déclaré** : WGS84 accepté, reprojeté en interne | `load_trees` |
| Identifiant des arbres | Colonne **`tree_id`**. Elle est recopiée telle quelle dans les résultats. **Si elle est absente, le service numérote les arbres 0, 1, 2…** : l'appelant ne pourrait plus relier les résultats à ses oliviers. Côté JEE, `tree_id` doit donc être **toujours fourni** | `load_trees` |
| Transport des fichiers | **Par chemin, jamais par contenu** : chemin relatif au stockage partagé (`OLIVESMART_STORAGE`) ou absolu dans une racine autorisée (`OLIVESMART_READ_ROOTS`). Pas de téléversement HTTP | `resoudre_chemin` |

**Paramètres de `POST /analyses`**

| Champ | Obligatoire | Rôle |
|---|---|---|
| `image_avant`, `image_apres` | oui | chemins des deux GeoTIFF |
| `arbres` | oui | chemin du fichier d'arbres |
| `crs_csv` | oui si `arbres` est un CSV | CRS des colonnes x, y (par exemple `EPSG:4326`) |
| `reference_externe` | non, **recommandé** | identifiant de l'analyse côté JEE, recopié dans le statut (traçabilité) |
| `type_image_*`, `capteur_*`, `date_*`, `bandes_*` | non | déclarations confrontées aux métadonnées, jamais substituées à une métadonnée lue (contradiction → refus) |
| `corriger_recalage` | non (défaut `false`) | **laisser à `false`** : G5 n'est pas fiable sur OQDS et la correction du recalage n'a montré aucun gain (`limites_scientifiques.md` § 2 et § 9) |
| `autoriser_exploratoire` | non (défaut `false`) | **laisser à `false`** : les résultats exploratoires ne sont pas validés ; le mode est de toute façon désactivé sur le service par défaut |
| `precision_coordonnees` | non | nouveaux imports seulement (quantum des coordonnées en m, ou `"auto"`) ; absent = règle historique |

Routes de contrôle sans inférence, utiles avant de lancer une analyse : `POST /compatibilite` (route qu'obtiendrait la paire) et `POST /images/profil` (profil d'une image).

**Règles de rejet** (aucun score n'est produit ; HTTP renvoyé par `POST /analyses`)

| HTTP | `detail.code` | Cas |
|---|---|---|
| 400 | `FICHIER_INVALIDE` | chemin hors des racines autorisées, ou fichier introuvable |
| 400 | `CRS_MANQUANT` | fichier d'arbres CSV sans `crs_csv` |
| 400 | `TYPE_INCONNU` | type d'image déclaré hors de la liste (`GET /routes`) |
| 400 | `PRECISION_INSUFFISANTE`, `PRECISION_ILLISIBLE` | `precision_coordonnees` invalide |
| 422 | `ENTREE_REJETEE` | entrée invalide ou contradictoire. `detail.compatibilite.codes` précise : `DECLARATION_CONTREDITE`, `RENDU_CARTOGRAPHIQUE`, `GEOREFERENCE_ABSENTE`, `BANDES_NON_IDENTIFIEES`, `RADIOMETRIE_INCONNUE`, `COUVERTURE_INSUFFISANTE` (≥ 90 % de pixels invalides), `TYPES_DIFFERENTS`, `CAPTEURS_DIFFERENTS`, `RESOLUTIONS_INCOMPATIBLES`, `RADIOMETRIES_DIFFERENTES`, `ORDRE_DES_DATES`, `FICHIER_ILLISIBLE` |
| 422 | `MODELE_SPECIALISE_REQUIS` | aucun modèle validé : une seule image (`IMAGE_SEULE`), photo drone brute ou photo au sol ou de feuille (`TYPE_SANS_MODELE`), pas de bandes RGB, résolution > 0,6 m |
| 422 | `EXPLORATOIRE_DESACTIVE`, `EXPLORATOIRE_NON_DEMANDE`, `INFERENCE_NON_AUTORISEE` | hors domaine validé : capteur autre que WorldView-2 ou inconnu, CRS géographique, rééchantillonnage nécessaire, 16 bits, drone… |
| 503 | `MODELE_INDISPONIBLE` | modèle non chargé (voir `GET /health`) |

Refus découverts pendant l'exécution (statut `ECHEC`, `erreur.type`) : `DONNEES_INVALIDES` (CRS non projeté, aucun arbre dans l'emprise, bandes absentes…), `ERREUR_INTERNE`, `INTERROMPUE` (redémarrage du service).

### 1.B YOLO11n — détection de couronnes

| Élément | Contrat | Où c'est appliqué |
|---|---|---|
| Type d'image | **Une** image drone **au nadir** : JPEG, PNG, ou TIFF/GeoTIFF. Photo brute non géoréférencée acceptée (sorties en pixels seulement) | `profiler` |
| Radiométrie | **RGB 8 bits**. 16 bits, réflectance, flottant : refusés (aucune conversion) | `_profil_tiff`, `_profil_raster_simple` |
| Bandes | JPEG/PNG : mode RGB (canal alpha ignoré). GeoTIFF : bandes rouge, vert, bleu **déclarées** dans l'interprétation couleur ; l'ordre seul ne suffit pas | idem |
| Résolution au sol | Domaine validé **1,50 à 1,85 cm/px** (vol d'entraînement : 1,66). De 1,30 à 2,30 : accepté, **non validé** (`HORS_DOMAINE_VALIDE`). En dehors : refusé. Aucun rééchantillonnage | `profiler` |
| Source de l'échelle | EXIF drone (altitude relative et focale), transformée du GeoTIFF, ou `gsd_cm` déclaré. Écart > 15 % entre déclaré et lu : refus. Échelle inconnue : acceptée avec le statut `ECHELLE_NON_VERIFIEE` | `profiler` |
| Dimensions | côté ≥ 256 px ; ≤ 150 Mpx en JPEG/PNG, ≤ 1 500 Mpx en GeoTIFF (lecture fenêtrée) ; ≤ 20 000 tuiles | `profiler`, `detecter` |
| Prétraitement (fait par le DL Service) | Tuiles 912×608 px à la résolution native, chevauchement 320 px (paramétrable, 0 à 600), letterbox carré 640×640 (remplissage 114), RGB/255. NMS IoU 0,6, ≤ 100 détections par tuile, seuil appliqué, puis fusion inter-tuiles | `couronnes_inference.py` |
| Normalisation | RGB/255 uniquement, **à ne pas reproduire côté JEE** | `pretraiter` |
| Données géographiques | Aucune obligatoire. Si l'image est un GeoTIFF géoréférencé, les sorties sont projetées en WGS84 | `_decrire` |
| Date, capteur | Non requis. Date et appareil lus dans l'EXIF, à titre informatif | `detecter` |
| Arbres / `tree_id` | **Aucun fichier d'arbres en entrée** : le détecteur ne connaît pas les `tree_id` (voir § 5) | — |

**Paramètres de `POST /couronnes/detections`** : `image` (obligatoire, chemin), `gsd_cm` (facultatif), `chevauchement_px` (facultatif, défaut 320), `reference_externe` (recommandé). Contrôle sans inférence : `POST /couronnes/compatibilite`.

**Règles de rejet** (aucune détection n'est créée)

| HTTP | `detail.code` | Cas |
|---|---|---|
| 400 | `FICHIER_INVALIDE` | chemin hors des racines autorisées, ou fichier introuvable |
| 422 | `FORMAT_NON_SUPPORTE` | extension autre que JPEG, PNG ou TIFF |
| 422 | `FICHIER_ILLISIBLE` | décodage impossible |
| 422 | `RADIOMETRIE_INCOMPATIBLE`, `BANDES_INCOMPATIBLES` | pas du RGB 8 bits, ou rôles R, G, B non déclarés |
| 422 | `IMAGE_TROP_PETITE`, `IMAGE_TROP_GRANDE` | dimensions hors limites |
| 422 | `ECHELLE_INCOMPATIBLE`, `ECHELLE_ILLISIBLE`, `DECLARATION_CONTREDITE` | résolution hors de 1,3 à 2,3 cm/px, `gsd_cm` invraisemblable ou contredit |
| 422 | `VUE_NON_NADIRALE` | nacelle inclinée de plus de 10° par rapport au nadir |
| 503 | `DETECTEUR_INDISPONIBLE` | détecteur non chargé |

Échecs pendant l'exécution (`ECHEC`) : `FICHIER_ILLISIBLE` (JPEG tronqué…), `MEMOIRE_INSUFFISANTE`, `ERREUR_INTERNE`, `INTERROMPUE`.

---

## 2. Contrats de sortie

### 2.A Siamese CNN v2 — `GET /analyses/{id}/results` (HTTP 200 si `TERMINEE`, sinon 409)

```json
{
  "id": "<uuid hex du job>",
  "statut_lot": "ACCEPTE | SUSPENDU",
  "message_lot": "…",
  "avertissement": "… pas un diagnostic phytosanitaire …",
  "route": "IN_DOMAIN",
  "mode_entree": "STANDARD | COMPATIBILITE_HISTORIQUE_OQDS",
  "avertissements_entree": [],
  "seuil": 0.718514084815979,
  "bande_incertitude_G3": [0.5063, 0.9308],
  "modele": {"nom": "Siamese CNN v2 (ensemble de 5 graines)", "checkpoint_sha256": "889543ba…"},
  "resume": {"arbres": 0, "hors_emprise": 0, "crs": "…", "taux_alerte_lot": 0.0, "G4_lot_suspendu": false,
             "decisions": {}, "decisions_hors_G4": {}, "…": "…"},
  "arbres": [
    {"tree_id": 123, "lon": 17.1234567, "lat": 40.7654321, "x": 707000.0, "y": 4510000.0,
     "score": 0.83, "decision": "alerte_a_verifier", "decision_hors_G4": "alerte_a_verifier",
     "categorie": "alerte", "G1": false, "G2": false, "G5": false, "recalage_verifiable": true,
     "decalage_px": 0.4, "dlum": -3.1, "noir_max": 0.0, "bloc": "2828_18041"}
  ]
}
```

| Champ | Signification |
|---|---|
| `tree_id` | recopié du fichier d'entrée (entier si entier, sinon chaîne). **Clé de jointure avec l'olivier côté JEE** |
| `lon`, `lat` | **WGS84 (EPSG:4326)**, 7 décimales. `x`, `y` : coordonnées dans le CRS projeté de l'image « avant » |
| `score` | moyenne des probabilités sigmoïdes des 5 réseaux, dans [0 ; 1]. **Score de disparition apparente, pas une probabilité calibrée de maladie.** Sur le Test OQDS, au seuil, la précision n'est que de 0,362 : environ 2 alertes sur 3 sont de fausses alertes |
| `decision` | voir le tableau ci-dessous. Priorité : G1 > G2 > G5 > score ; G4 s'applique au lot entier |
| `decision_hors_G4` | décision qu'aurait l'arbre sans la suspension du lot. **Indicatif seulement** quand le lot est suspendu |
| `categorie` | `alerte`, `non_alerte`, `non_evaluable`, `suspendu`. **C'est le champ à utiliser pour la logique métier** |
| `G1`, `G2`, `G5`, `recalage_verifiable`, `decalage_px`, `dlum`, `noir_max`, `bloc` | diagnostics des garde-fous, pour l'affichage et l'audit |

| `decision` | `categorie` | Règle |
|---|---|---|
| `alerte_forte` | `alerte` | score ≥ 0,931 (au-dessus de la bande d'incertitude G3) |
| `alerte_a_verifier` | `alerte` | 0,718514 ≤ score < 0,931 |
| `pas_d_alerte` | `non_alerte` | score < 0,718514 |
| `image_non_exploitable` | `non_evaluable` | G1 : plus de 20 % de pixels noirs dans un des patches |
| `bloc_atypique` | `non_evaluable` | G2 : changement de luminance du bloc de 250 m hors de [−25,0 ; 21,3] |
| `recalage_douteux` | `non_evaluable` | G5 : décalage > 1 px avec un pic de corrélation ≥ 0,08 |
| `lot_suspendu` | `suspendu` | G4 : taux d'alerte du lot hors de [1,3 % ; 7,7 %] ; aucune décision automatique n'est valable |

**Limites d'interprétation, à faire apparaître dans l'interface :**
- une alerte signifie « couronne apparemment absente à la date 2 », quelle qu'en soit la cause (arrachage, coupe, maladie, ombre, décalage d'image) : **jamais « arbre malade »** ;
- `G5 = false` **ne garantit pas** que les images sont bien recalées : sur OQDS, G5 est aveugle (corrélation bloquée à 0 par le masque noir). Seul `recalage_verifiable = false` est informatif (« non vérifiable ») ;
- G4 suppose un taux de disparition proche d'OQDS (2,3 %) : une zone réellement plus touchée sera suspendue à tort ;
- validation interne sur OQDS (Italie) uniquement : **aucune validation au Maroc** ;
- **arbres absents des résultats** : un arbre à moins de 16 px (8 m) du bord du raster, ou hors emprise, n'est pas analysé. Il est seulement compté dans `resume.hors_emprise`. Côté JEE, il doit apparaître comme « non analysé », pas comme « pas d'alerte ».

Autres sorties : `GET /analyses/{id}/results.geojson` renvoie une FeatureCollection de **points WGS84** (propriétés `tree_id`, `score`, `decision`, garde-fous). `GET /analyses/{id}` renvoie le statut : `id`, `statut`, `etape`, `cree_le`, `debut`, `fin`, `erreur`, `statut_lot`, `reference_externe`, `route`, `nb_arbres`.

### 2.B YOLO11n — `GET /couronnes/detections/{id}/resultats` (HTTP 200 si `TERMINEE`, sinon 409)

```json
{
  "id": "<uuid hex>",
  "modele": {"nom": "couronnes_yolo11n", "onnx_sha256": "78c19475…"},
  "seuil_score": 0.39451,
  "image": {"fichier": "…", "format": "JPEG", "largeur_px": 5472, "hauteur_px": 3648, "gsd_cm": 1.66,
            "source_gsd": "…", "crs": null, "georeference": false, "appareil": "…", "date_prise_de_vue": "…"},
  "statut_compatibilite": "DOMAINE_VALIDE | HORS_DOMAINE_VALIDE | ECHELLE_NON_VERIFIEE",
  "avertissements": [], "message": "…",
  "tuiles": {"nombre": 35, "taille_px": [912, 608], "chevauchement_px": 320, "non_analysees_hors_donnees": 0},
  "nb_couronnes": 0, "confiance": {"moyenne": 0.0, "mediane": 0.0, "min": 0.0, "max": 0.0},
  "reference_externe": "…", "avertissement": "… pas un diagnostic …",
  "couronnes": [
    {"id": 1, "x1": 10.0, "y1": 20.0, "x2": 110.0, "y2": 118.0, "score": 0.91, "coupee_bord_tuile": false,
     "diametre_m": 1.65, "x_crs": 0.0, "y_crs": 0.0, "lon": -5.5, "lat": 33.9,
     "contour_wgs84": [[-5.5, 33.9], "…"]}
  ]
}
```

| Champ | Signification |
|---|---|
| `couronnes[].id` | numéro **local à cette détection** (1…N). **Ce n'est pas un `tree_id`** et il n'est pas stable d'une image à l'autre |
| `x1`, `y1`, `x2`, `y2` | boîte en **pixels de l'image d'origine** |
| `lon`, `lat`, `contour_wgs84`, `x_crs`, `y_crs` | **seulement si l'image est un GeoTIFF géoréférencé** : centre et polygone de la boîte en WGS84 ; coordonnées dans le CRS de l'image |
| `score` | confiance du détecteur (≥ 0,39451) ; ce n'est pas une probabilité calibrée |
| `diametre_m` | moyenne largeur/hauteur de la boîte × résolution ; `null` si l'échelle est inconnue |
| `coupee_bord_tuile` | boîte touchant un bord intérieur de tuile, à vérifier |
| `statut_compatibilite` | **à afficher** : seuls les résultats `DOMAINE_VALIDE` correspondent à des conditions évaluées |

Autres sorties : `…/resultats.csv` (séparateur `;`), `…/resultats.geojson` (FeatureCollection de **polygones WGS84** ; 409 `IMAGE_NON_GEOREFERENCEE` pour une photo non géoréférencée), `…/apercu.jpg`.

**Limites d'interprétation :** localisation seulement, aucun état sanitaire ; performances mesurées sur un seul vol (Meknès, avril 2021) ; une boîte n'est pas un arbre identifié ; le nombre de boîtes n'est pas un inventaire certifié ; licence AGPL-3.0 des poids à régler avant toute exposition externe.

### 2.C Version et identifiant du modèle

Aucun numéro de version sémantique n'est exposé. L'**empreinte sha256** fait office d'identifiant immuable : `modele.checkpoint_sha256` (Siamese ; les empreintes des 5 ONNX sont dans `GET /model/info`) et `modele.onnx_sha256` (YOLO). Côté JEE, **enregistrer ces empreintes avec chaque résultat**. `GET /model/info` et `GET /couronnes/modele` exposent aussi seuil, normalisation, garde-fous, domaine et performances de référence.

---

## 3. Compatibilité architecturale

| Exigence | Constat | Statut |
|---|---|---|
| DL Service Python, port 8000 | FastAPI, lancé sur 8000 (`uvicorn … --port 8000`) ; documentation OpenAPI sur `/docs` | conforme |
| Appel par l'Analysis Service (8084) | API HTTP JSON sans état côté client. Le client Spring de démonstration (`services/backend-springboot/src/main/java/com/olivesmart/service/InferenceClient.java`) l'appelle déjà : modèle d'intégration éprouvé, transposable à l'Analysis Service | conforme |
| Indépendance vis-à-vis de Spring Boot, Eureka et des bases métier | Aucune dépendance dans `services/inference_api/` ni dans les cœurs `scripts/` : pas de JDBC, d'ORM ni de client Eureka. État local limité à des fichiers JSON dans `storage/` | conforme |
| Enveloppe `ApiResponse` | **Non produite** : succès = JSON brut ; erreurs = `{"detail": {"code", "message", …}}`. Attention : un 422 peut aussi venir de la validation Pydantic, avec `detail` = **liste** d'erreurs et non objet | adaptation JEE |
| Découverte Eureka | Le DL Service **ne s'enregistre pas** dans Eureka | adaptation JEE ou déploiement |
| GeoJSON et WGS84 | Sorties GeoJSON en **EPSG:4326** (points Siamese, polygones YOLO). Arbres en entrée acceptés en WGS84. Images Siamese : CRS **projeté** exigé (WGS84 refusé pour les rasters) | conforme (rasters : contrainte d'entrée) |
| Identification par `tree_id` | Siamese : `tree_id` recopié de l'entrée vers la sortie. YOLO : pas de `tree_id` | conforme (Siamese) ; association à faire (YOLO, § 5) |
| Transmission des fichiers | **Par chemin dans un stockage partagé**, pas par téléversement | adaptation déploiement |
| Traitements asynchrones | 202 + identifiant, statuts `EN_ATTENTE → EN_COURS → TERMINEE \| ECHEC`, persistés sur disque. Polling seulement : ni callback, ni annulation. 1 analyse à la fois (`OLIVESMART_WORKERS=1`). Redémarrage : jobs en cours → `ECHEC/INTERROMPUE` | conforme, avec règles d'appel |
| Gestion des erreurs | Codes HTTP cohérents (400 référence, 422 refus métier, 404 inconnu, 409 non terminé, 503 modèle absent) et codes métier stables dans `detail.code` | conforme |
| Santé | `GET /health` : 200 si le Siamese est chargé, 503 sinon. L'état du détecteur de couronnes est dans le corps (`detecteur_couronnes_charge`) mais **n'influence pas** le code HTTP | à prendre en compte |

**Incohérence documentaire constatée (non corrigée : hors périmètre)** : `services/README.md` et l'interface de démonstration (`services/backend-springboot/src/main/resources/static/app.js`) nomment deux décisions `changement_radiometrique_global` et `recalage_a_verifier`. Le code émet en réalité `bloc_atypique` et `recalage_douteux` (vérifié dans `olv6_inference.py` et les tests). La logique Spring de démonstration n'est pas affectée, car elle s'appuie sur `categorie`. **Pour l'équipe JEE : utiliser les noms du § 2.A et baser la logique sur `categorie`.**

---

## 4. Comment appeler chaque modèle (séquence recommandée)

**Siamese CNN v2 (Analysis Service → DL Service)**
1. Écrire les fichiers dans le stockage partagé : les deux GeoTIFF et `arbres.geojson` (points WGS84, propriété `tree_id` = identifiant de l'olivier en base).
2. Facultatif : `POST /compatibilite` pour afficher la route avant de lancer (`IN_DOMAIN` attendu).
3. `POST /analyses` avec les chemins **relatifs au stockage partagé** et `reference_externe` = identifiant JEE de l'analyse. Réponse 202 : `id`, `liens.statut`, `liens.resultats`.
4. Interroger `GET /analyses/{id}` toutes les 3 à 5 s, jusqu'à `TERMINEE` ou `ECHEC`, avec un délai maximal côté JEE.
5. `TERMINEE` : `GET /analyses/{id}/results`, puis enregistrer par `tree_id` : `score`, `decision`, `categorie`, garde-fous, `statut_lot`, `modele.checkpoint_sha256`. Marquer « non analysé » les oliviers absents des résultats.
6. `ECHEC` : afficher `erreur.type` et `erreur.message` ; ne **jamais** produire de résultat par défaut.

**YOLO11n**
1. Déposer l'image drone dans le stockage partagé.
2. Facultatif : `POST /couronnes/compatibilite` (statut d'échelle, nombre de tuiles prévu).
3. `POST /couronnes/detections` (`image`, éventuellement `gsd_cm`, `reference_externe`) → 202.
4. Polling sur `GET /couronnes/detections/{id}`, puis `GET …/resultats` (ou `…/resultats.geojson` si l'image est géoréférencée).
5. Enregistrer les boîtes avec `statut_compatibilite` et `modele.onnx_sha256`.

**Cas que le JEE doit refuser ou ne pas proposer en amont**, pour éviter des appels voués au refus :
- analyse temporelle avec **une seule image**, ou avec des images d'une autre source que WorldView-2 0,5 m (Sentinel, Planet, Pléiades, drone…) ;
- rasters 16 bits ou en réflectance ; rasters en WGS84 pour le Siamese ;
- dates « avant » postérieures à « après » ;
- fichier d'arbres sans `tree_id` ou sans CRS ;
- détection de couronnes sur image satellite ou sur photo oblique ;
- toute demande de **diagnostic de maladie** : aucun des deux modèles n'y répond.

---

## 5. Fonctionnalités qui nécessitent encore du tracking

Aucun des deux modèles ne suit un arbre dans le temps ou d'une image à l'autre. Ce suivi n'existe pas encore :

| Fonctionnalité | Ce qui manque | Responsable proposé |
|---|---|---|
| Relier une couronne YOLO à un olivier (`tree_id`) | Appariement spatial des boîtes WGS84 aux points d'oliviers (plus proche voisin avec tolérance, ou point dans le polygone), avec gestion des cas ambigus | JEE (données métier) ; un utilitaire Python d'appariement est possible, sans modifier le modèle |
| Créer des oliviers à partir des couronnes détectées | Validation humaine, attribution d'un `tree_id` persistant, dédoublonnage entre images qui se recouvrent | JEE |
| Historique d'un arbre sur plus de deux dates | Le Siamese ne compare que deux dates. Une série = plusieurs analyses par paires, à agréger et à dater côté JEE | JEE |
| Suivi des alertes (vérifiée sur le terrain, faux positif, confirmée) | Statut de vérification par `tree_id` et par analyse : aucune vérité terrain n'est produite par les modèles | JEE |
| Traçabilité des inférences | En partie assurée par le DL Service (`storage/analyses/<id>/requete.json` et `storage/analyses/<id>/statut.json`, `reference_externe`, empreinte du modèle). À compléter côté JEE : lien analyse ↔ empreinte ↔ fichiers d'entrée | JEE, à partir des champs déjà exposés |
| Rapprochement Siamese ↔ YOLO | Les deux modèles travaillent à des échelles d'environ 30 fois d'écart, sans lien direct. Une fusion supposerait un appariement géographique et un protocole non validé | hors périmètre (aucune fusion validée) |

---

## 6. Partage des responsabilités et adaptations

### Responsabilités du DL Service (Python)
- lecture des images et des arbres, contrôle d'entrée, routage et refus motivés ;
- reprojection, choix des bandes, extraction des patches, tuilage, letterbox, normalisation ;
- inférence (5 ONNX pour le Siamese, 1 ONNX pour YOLO), seuils, garde-fous G1 à G5, NMS et fusion ;
- conversion des sorties en WGS84 et en GeoJSON ;
- file asynchrone, persistance des statuts, messages d'avertissement ;
- exposition de l'identité du modèle (empreintes) et de ses limites.

### Responsabilités des microservices JEE (Spring Boot)
- utilisateurs, exploitations, parcelles, oliviers, attribution et persistance des `tree_id` ;
- dépôt des fichiers dans le stockage partagé et construction de `arbres.geojson` ;
- orchestration : appel, polling, délai maximal, nouvelle tentative explicite ;
- enveloppe `ApiResponse` et traduction des codes d'erreur du DL Service ;
- découverte de service (Eureka ou URL configurée), passerelle, sécurité, authentification ;
- persistance des résultats en base métier, avec l'empreinte du modèle ;
- tracking (§ 5), statuts de vérification terrain, historique ;
- affichage des avertissements : « disparition apparente, pas un diagnostic », lot suspendu, hors domaine, G5 non probant.

### Adaptations nécessaires

| # | Adaptation | Concerne | Obligatoire ? |
|---|---|---|---|
| 1 | Envelopper les réponses du DL Service dans `ApiResponse` côté Analysis Service ; traduire `detail.code` en codes métier JEE ; distinguer un 422 Pydantic (`detail` liste) d'un refus métier (`detail` objet avec `code`) | **microservices JEE** | oui |
| 2 | Joindre le DL Service sans Eureka : URL configurée (`http://dl-service:8000`), comme `olivesmart.inference.url` dans le backend de démonstration, ou route statique dans la passerelle. Option : enregistrer le service par un sidecar Eureka, sans toucher au code Python | **microservices JEE** (ou déploiement) | oui (l'une des deux options) |
| 3 | Monter un **stockage partagé** entre l'Analysis Service et le DL Service, avec la même racine (`OLIVESMART_STORAGE`), et ne transmettre que des chemins relatifs | **déploiement / microservices JEE** | oui |
| 4 | Toujours fournir `tree_id` dans le fichier d'arbres, et `crs_csv` pour un CSV | **microservices JEE** | oui |
| 5 | Polling avec délai maximal ; traiter `ECHEC/INTERROMPUE` par une nouvelle soumission explicite ; ne pas paralléliser les demandes en attendant une réponse rapide (1 analyse à la fois) | **microservices JEE** | oui |
| 6 | Baser la logique sur `categorie` ; utiliser les noms de décisions réels (§ 2.A) ; traiter les oliviers absents des résultats comme « non analysés » | **microservices JEE** | oui |
| 7 | Laisser `corriger_recalage` et `autoriser_exploratoire` à `false` | **microservices JEE** (paramétrage) | recommandé |
| 8 | Appariement couronnes ↔ `tree_id` (§ 5) | **microservices JEE** (éventuellement un utilitaire Python séparé) | seulement si la fonctionnalité est voulue |
| 9 | Corriger les libellés de décision dans `services/README.md` et `services/backend-springboot/src/main/resources/static/app.js` | **DL Service (documentation)** et front de démonstration | recommandé (hors périmètre de cet audit) |
| 10 | Si un stockage partagé est impossible : ajouter au DL Service une route de téléversement | **DL Service** | seulement dans ce cas |
| — | Aucune modification des modèles, checkpoints, seuils, normalisations ou métriques | **modèle** | **aucune adaptation** |

---

## 7. Verdict

### **COMPATIBLE AVEC ADAPTATIONS**

- **Modèles : compatibles tels quels.** Contrats d'entrée et de sortie explicites, prétraitement et normalisation encapsulés, seuils figés, identité vérifiable par sha256, aucune dépendance à Spring Boot, Eureka ou une base métier.
- **DL Service : compatible.** Asynchrone, erreurs typées, sorties WGS84 et GeoJSON, `tree_id` conservé. Seule une correction de documentation est recommandée (libellés de décisions). Une route de téléversement ne serait nécessaire que sans stockage partagé.
- **Microservices JEE : adaptations d'intégration à prévoir côté client** : enveloppe `ApiResponse`, accès sans Eureka natif, stockage partagé, `tree_id` obligatoire, polling, logique sur `categorie`. Aucune n'exige de modifier un endpoint existant du DL Service.
- **À confirmer par l'équipe JEE** : le format exact d'`ApiResponse` et les conventions de l'Analysis Service, absents du dépôt.
