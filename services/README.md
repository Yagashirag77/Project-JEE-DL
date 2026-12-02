# OliveSmart — application (OLV-6, Étape 2)

Intégration du modèle OLV-6 (Siamese CNN v2, ensemble de 5 graines) dans une application :

- **Spring Boot** porte la logique métier et l'orchestration.
- **FastAPI** fait l'inférence ONNX et le géospatial.
- **Une base de données** (H2 par défaut, PostgreSQL en option) conserve les données.
- **Une interface web** sert les utilisateurs.

> Les résultats estiment la **disparition apparente d'une couronne d'olivier** entre deux images. Ce n'est **pas un
> diagnostic phytosanitaire**. Le modèle est entraîné et calibré sur OQDS (Pouilles, Italie, WorldView-2 0,5 m) et n'est
> **pas validé au Maroc** (voir `outputs/validation_maroc/audit_initial.md`).

## Architecture

```
 Navigateur (index.html + Leaflet)
        │  HTTP JSON / multipart          (port 8081 ici ; 8080 par défaut)
        ▼
 ┌──────────────────────────── Spring Boot (services/backend-springboot) ───────────────────────────┐
 │ Exploitations · Parcelles · Oliviers (import GeoJSON/CSV WGS84) · Images (import ou référence)  │
 │ Analyses : préparation arbres.geojson → POST FastAPI → sondage toutes les 3 s → enregistrement  │
 │ Résultats/alertes : catégories, garde-fous, lot ACCEPTE/SUSPENDU ; erreurs typées               │
 └──────────────┬──────────────────────────────────────────────┬────────────────────────────────────┘
                │ JPA                                           │ HTTP JSON (chemins de fichiers, jamais d'images)
                ▼                                               ▼
     H2 (h2-data/) ou PostgreSQL               ┌──────── FastAPI (services/inference_api) ────────┐
                                               │ jobs asynchrones persistés (storage/analyses/)    │
                                               │ → scripts/olv6_inference.py (cœur UNIQUE, partagé │
                                               │   avec la CLI inferer_nouvelle_zone.py)          │
                                               │ → 5 modèles ONNX, normalisation OQDS, seuil      │
                                               │   0,718514, garde-fous G1/G2/G4/G5               │
                                               └───────────────────────┬──────────────────────────┘
                                                                       ▼
                                 storage/ (partagé : uploads/, spring/analyses/<id>/arbres.geojson, analyses/<uuid>/)
                                 data/ (racine en lecture seule pour les GeoTIFF référencés)
```

### Déroulé d'une analyse

1. L'utilisateur crée une exploitation et une parcelle.
2. Il importe les oliviers (GeoJSON de points ou de couronnes, ou CSV `id,lon,lat`, en WGS84).
3. Il ajoute deux GeoTIFF RGB :
   - soit par téléversement (copie dans `storage/uploads/`) ;
   - soit par référence à un fichier serveur situé dans une racine autorisée (aucune copie).
4. Il lance l'analyse. Spring écrit `storage/spring/analyses/<id>/arbres.geojson` (`tree_id` = identifiant interne de l'olivier), puis appelle `POST /analyses` sur FastAPI avec des **chemins** de fichiers.
5. FastAPI renvoie 202 et un identifiant de job. Le job passe par `EN_ATTENTE → EN_COURS → TERMINEE | ECHEC`, avec l'étape en cours.
6. Toutes les 3 s, Spring interroge le statut. Quand le job est terminé, il lit `GET /analyses/{id}/results` et enregistre chaque `ResultatArbre`, les compteurs et le résumé.
7. Lot `SUSPENDU` (G4) :
   - toutes les lignes sont enregistrées en catégorie `suspendu` ;
   - `nbAlertes` vaut 0 et `decisionsExploitables` vaut `false` ;
   - l'interface affiche un bandeau orange, et la décision « hors G4 » est marquée « non validée ».

   Un lot suspendu n'est jamais présenté comme une prédiction validée.

### Garde-fous

Les valeurs sont calibrées dans `outputs/runs/improved_v1/experiments/fiche/garde_fous_resume.json`.

| Garde-fou | Règle | Effet |
|---|---|---|
| G1 | plus de 20 % de pixels noirs dans le patch | `image_non_exploitable` (non évaluable) |
| G2 | médiane de Δluminosité du bloc de 250 m hors de [−24,99 ; 21,32] | `changement_radiometrique_global` (non évaluable) |
| G5 | décalage de recalage supérieur à 1 px (corrélation de phase sur 512 px, pic ≥ 0,08) | `recalage_a_verifier` (non évaluable), ou correction si `corriger_recalage` |
| G3 | score dans [0,506 ; 0,931] | alerte « à vérifier » plutôt que « forte » |
| G4 | taux d'alerte du lot hors de [1,29 % ; 7,75 %] | lot `SUSPENDU` |

Ordre de priorité : G1 > G2 > G5 > score, et G4 s'applique au lot entier.

## Démarrage

Prérequis :
- le `.venv` de l'Étape 1 ;
- le JDK 17 ou plus (`C:\Program Files\Java\jdk-17`) : le `java` par défaut de cette machine est un Java 8, trop ancien ;
- Maven 3.9.

```bash
# 0. dépendances Python de l'application (une fois)
.venv/Scripts/python -m pip install -r services/inference_api/requirements.txt

# 1. service d'inférence (depuis la racine du projet)
.venv/Scripts/python -m uvicorn services.inference_api.app.main:app --host 127.0.0.1 --port 8000

# 2. backend + interface (autre terminal)
cd services/backend-springboot
mvn -DskipTests package
"C:/Program Files/Java/jdk-17/bin/java" -jar target/olivesmart-backend-1.0.0.jar      # port 8080
#   PORT=8081 ...  si 8080 est occupé (ici par Docker Desktop)
#   --spring.profiles.active=postgres  avec docker compose -f services/docker-compose.yml up -d

# 3. interface : http://localhost:8080/  (ou :8081)
```

Variables d'environnement (toutes optionnelles) :

| Variable | Défaut | Rôle |
|---|---|---|
| `OLIVESMART_STORAGE` | `<racine>/storage` | stockage partagé : les **deux** services doivent pointer au même endroit |
| `OLIVESMART_READ_ROOTS` (FastAPI) / `OLIVESMART_REFERENCE_ROOTS` (Spring) | `<racine>/data` et `<racine>/donnees_maroc` | racines autorisées pour les GeoTIFF référencés |
| `OLIVESMART_INFERENCE_URL` | `http://localhost:8000` | URL de FastAPI vue par Spring |
| `OLIVESMART_DB_URL` | H2 fichier `h2-data/olivesmart` | base de données |
| `OLIVESMART_THREADS` / `OLIVESMART_WORKERS` | 8 / 1 | threads ONNX / analyses simultanées |
| `PORT` | 8080 | port Spring |

## Points d'accès

### FastAPI (`:8000`)

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/health` | 200 si le modèle est chargé, 503 sinon (avec l'erreur) |
| GET | `/model/info` | checkpoint et sha256, 5 ONNX et sha256, normalisation, seuil, bande G3, garde-fous, domaine |
| POST | `/analyses` | 202 avec un job **si la route est IN_DOMAIN** (ou EXPLORATORY autorisée, voir plus bas), sinon 422. Corps : `image_avant`, `image_apres`, `arbres`, `crs_csv?`, `corriger_recalage?`, `reference_externe?` ; facultatifs : `type_image_avant/apres`, `capteur_avant/apres`, `date_avant/apres`, `bandes_avant/apres` (indices 1-based R, G, B), `autoriser_exploratoire`, `precision_coordonnees` (m ou `"auto"`, phase 2). Réponse : `route`, `mode_entree` |
| POST | `/images/profil` | profil d'une image `{chemin, type_declare?, capteur?, date?, bandes?}` : bandes et rôles, résolution native, dtype, nodata, CRS, date, capteur, type détecté ; contrôles C0–C7 ; route qu'obtiendrait une paire homogène. Aucune inférence |
| POST | `/compatibilite` | route d'une image ou d'une paire, mêmes champs que `/analyses`, sans créer de job |
| GET | `/routes` | les quatre routes, les types d'image reconnus, l'état du mode exploratoire |
| GET | `/analyses` | liste des jobs |
| GET | `/analyses/{id}` | statut et étape (404 `ANALYSE_INCONNUE`) |
| GET | `/analyses/{id}/results` | résultats par arbre ; 409 `RESULTATS_NON_DISPONIBLES` si le job n'est pas terminé |
| GET | `/analyses/{id}/results.geojson` | alertes en GeoJSON WGS84 |

Erreurs de requête possibles : 400 `FICHIER_INVALIDE` (chemin hors racine, fichier absent), 400 `CRS_MANQUANT`, 400 `TYPE_INCONNU`, 422 (schéma). Les données illisibles donnent un job en `ECHEC` avec le type `DONNEES_INVALIDES`.

Refus du contrôle d'entrée : HTTP 422 `{detail: {code, route, message, compatibilite}}`, **aucun job créé, donc aucun score**. Codes :
`FICHIER_ILLISIBLE`, `ENTREE_REJETEE` (REJECTED), `MODELE_SPECIALISE_REQUIS` (SPECIALIZED_MODEL_REQUIRED),
`EXPLORATOIRE_DESACTIVE` (mode désactivé côté serveur), `EXPLORATOIRE_NON_DEMANDE` (requête sans `autoriser_exploratoire`),
`INFERENCE_NON_AUTORISEE` (EXPLORATORY mais entrée non exécutable : réflectance, orthomosaïque drone…).
400 `PRECISION_INSUFFISANTE` : coordonnées des arbres trop arrondies pour attribuer un pixel (incertitude > 0,05 px).

### Spring Boot (`:8080`, préfixe `/api`)

| Méthode | Chemin | Rôle |
|---|---|---|
| GET, POST | `/exploitations` | lister, créer |
| GET, PUT, DELETE | `/exploitations/{id}` | lire, modifier, supprimer (409 si l'exploitation a des parcelles) |
| GET, POST | `/exploitations/{id}/parcelles` | parcelles d'une exploitation |
| GET, PUT, DELETE | `/parcelles/{id}` | parcelle (409 si elle a un historique d'analyses) |
| GET, DELETE | `/parcelles/{id}/oliviers` | lister, supprimer (l'historique des résultats est conservé) |
| POST | `/parcelles/{id}/oliviers/import` | multipart `fichier` (.geojson, .json ou .csv) |
| GET, POST | `/parcelles/{id}/images` | lister ; téléverser un GeoTIFF (multipart `fichier`, `dateAcquisition`, `capteur`, `typeDeclare?`) |
| POST | `/parcelles/{id}/images/reference` | référencer un GeoTIFF serveur `{chemin, dateAcquisition, capteur, typeDeclare?}` |
| GET | `/parcelles/{id}/images/{imageId}/profil` | profil multi-source (calculé à l'import, recalculé s'il manque ; 503 `PROFIL_INDISPONIBLE` si FastAPI ne répond pas) |
| DELETE | `/parcelles/{id}/images/{imageId}` | supprimer (409 si l'image est utilisée ; le fichier n'est pas effacé) |
| POST | `/parcelles/{id}/analyses` | lancer `{imageAvantId, imageApresId, corrigerRecalage}` → 202 |
| GET | `/parcelles/{id}/analyses` | historique de la parcelle |
| GET | `/analyses`, `/analyses/{id}` | historique global, détail |
| POST | `/analyses/{id}/rafraichir` | synchronisation immédiate avec FastAPI |
| POST | `/analyses/{id}/relancer` | relancer une analyse en ÉCHEC (409 sinon) |
| GET | `/analyses/{id}/resultats?categorie=` | arbres et comptes par catégorie (`alerte`, `non_alerte`, `non_evaluable`, `suspendu`) |
| GET | `/inference/etat` | santé et info du modèle vues depuis Spring |

Toutes les erreurs ont la forme `{code, message, statut, horodatage}`. Codes possibles :
- `INTROUVABLE`, `REQUETE_INVALIDE`, `FORMAT_NON_SUPPORTE` ;
- `COORDONNEES_INVALIDES` : coordonnées non WGS84 refusées ;
- `CHEMIN_NON_AUTORISE`, `FICHIER_INTROUVABLE` ;
- `ORDRE_DES_DATES`, `IMAGES_IDENTIQUES`, `AUCUN_OLIVIER`, `RESULTATS_NON_DISPONIBLES` ;
- `TYPE_IMAGE_INCONNU` : `typeDeclare` hors de la liste de `GET /routes`.

Sur une analyse en ECHEC, `erreurType` vaut l'un de :
- `SERVICE_INFERENCE_INJOIGNABLE` ;
- `REQUETE_REJETEE` ;
- `DONNEES_INVALIDES` ;
- `ANALYSE_INCONNUE` ;
- un code de refus du contrôle d'entrée (`ENTREE_REJETEE`, `MODELE_SPECIALISE_REQUIS`, `EXPLORATOIRE_DESACTIVE`…), avec le champ `route` renseigné.

Les images importées portent `typeDeclare`, `typeRetenu` et `routeIndicative` (null si FastAPI était indisponible : rien n'est inventé). Les analyses portent `route`. Spring transmet capteur et date de chaque image et ne demande jamais le mode exploratoire.

## Contrôle d'entrée multi-source (phase 1)

Code : `scripts/olv6_multisource.py`, partagé par FastAPI (`app/compatibilite.py`) et la CLI (`scripts/inferer_nouvelle_zone.py`). Rapport : `outputs/architecture_multisource/implementation_phase1.md`.

Chaque image est **profilée** à partir de ses métadonnées : nombre et rôle des bandes (descriptions ou interprétation couleur, **jamais l'ordre seul**), dtype et radiométrie, nodata, CRS, résolution native, date d'acquisition (EXIF `DateTimeOriginal` ; `TIFFTAG_DATETIME` n'est qu'une date de fichier), capteur, type détecté. Le type déclaré est confronté au type détecté ; une contradiction entraîne un refus. Une métadonnée absente est signalée, jamais remplacée.

| Route | Signification | Score |
|---|---|---|
| `IN_DOMAIN` | contrat du Siamese v2 : RGB uint8, rôles R, G, B identifiés (métadonnées, ou déclaration tracée), résolution native 0,45–0,55 m, CRS projeté, capteur WorldView-2 déclaré ou lu, même capteur, dates dans l'ordre. **Capteur non renseigné** : IN_DOMAIN seulement en mode `COMPATIBILITE_HISTORIQUE_OQDS` (extrait exact de la grille OQDS : EPSG:32633, 0,5 m, origine alignée ; aucune valeur de capteur attribuée) ; sinon EXPLORATORY `CAPTEUR_INCONNU` | oui, chemin historique inchangé |
| `EXPLORATORY` | lisible mais hors du domaine validé (autre capteur, autre résolution, bandes à réordonner, réflectance, drone agrégé) | **désactivé par défaut**. Exécuté seulement si `OLIVESMART_EXPLORATOIRE=1` côté serveur, `autoriser_exploratoire=true` dans la requête et paire uint8 à 0,5 m. Le message du lot porte « EXPLORATOIRE — NON VALIDÉS ». Réflectance et orthomosaïques drone : jamais exécutées |
| `SPECIALIZED_MODEL_REQUIRED` | photo au sol, photo de feuille ou de branche, image drone brute, image sans bandes RGB, résolution trop grossière | jamais |
| `REJECTED` | fichier illisible, rendu cartographique colorisé (MNT, NDVI coloré), bandes non identifiées, déclaration contredite, types, capteurs ou radiométries différents, dates inversées, couverture insuffisante | jamais |

Lire une image techniquement ne la « valide » pas : aucune route ne vaut validation au Maroc.

Radiométrie : aucune normalisation nouvelle. Les rasters 8 bits sont lus tels quels, avec la normalisation OQDS historique. Les rasters de réflectance sont profilés et peuvent être agrégés, mais pas convertis en 8 bits. NaN, nodata déclaré et valeur de remplissage non déclarée (même valeur quasi nulle sur toutes les bandes) sont exclus.

Orthomosaïques drone : `agreger_moyenne()` agrège exactement à 0,5 m (moyenne des seuls pixels source valides dont le centre tombe dans la maille, sans mélange avec le fond). C'est préparé, mais **l'inférence n'est pas activée**.

```bash
# CLI : même règle que l'API
.venv/Scripts/python scripts/inferer_nouvelle_zone.py --avant A.tif --apres B.tif --arbres arbres.geojson --sortie out \
    --capteur-avant WV2 --capteur-apres WV2 --date-avant 2019-06-01 --date-apres 2021-06-01
# activer le mode exploratoire côté FastAPI (désactivé par défaut)
OLIVESMART_EXPLORATOIRE=1 .venv/Scripts/python -m uvicorn services.inference_api.app.main:app --port 8000
```

## Détection des oliviers (Étape 3 : couronnes, YOLO11n)

Parcours **distinct** de l'analyse temporelle : autre modèle, autres routes, autres tables. Il **localise des couronnes** sur une image drone et ne donne **aucun diagnostic de santé**. Le Siamese v2 et ses routes ne sont pas modifiés.

- Modèle : `outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx`. Son empreinte sha256 est vérifiée au démarrage. Le seuil validé (0,3945) est lu dans `export.json`.
- Code partagé par l'API et la CLI : `scripts/couronnes_inference.py`. Le prétraitement est identique à Ultralytics 8.4.219 (LetterBox 640, NMS IoU 0,6). Les tuiles font 912×608 px avec 320 px de chevauchement, puis une fusion supprime les doublons entre tuiles.
- Échelle :
  - de 1,5 à 1,85 cm/px : `DOMAINE_VALIDE` ;
  - de 1,3 à 2,3 cm/px : `HORS_DOMAINE_VALIDE`, exécuté avec un avertissement ;
  - en dehors : refus `ECHELLE_INCOMPATIBLE` ;
  - échelle inconnue : `ECHELLE_NON_VERIFIEE`, exécuté avec un avertissement.
- Refus avec HTTP 422, sans job et sans couronne : `FORMAT_NON_SUPPORTE`, `FICHIER_ILLISIBLE`, `BANDES_INCOMPATIBLES`, `RADIOMETRIE_INCOMPATIBLE` (réflectances float32, comme OLEA-PRED), `IMAGE_TROP_PETITE`, `IMAGE_TROP_GRANDE`, `VUE_NON_NADIRALE`, `DECLARATION_CONTREDITE`.
- Limites mémoire réglables par variables d'environnement :
  - `OLIVESMART_COURONNES_MAX_MPX` = 150 (JPEG/PNG, chargés entiers en mémoire) ;
  - `OLIVESMART_COURONNES_MAX_MPX_GEOTIFF` = 1500 (lecture fenêtrée) ;
  - `OLIVESMART_COURONNES_MAX_TUILES` = 20000 ;
  - `OLIVESMART_COURONNES_CHEVAUCHEMENT` = 320.

| FastAPI | Spring Boot (`/api/detections-couronnes`) |
|---|---|
| `GET /couronnes/modele` | `GET /modele` (avec `joignable`) |
| `POST /couronnes/compatibilite` | via la soumission (refus 422 → détection `ECHEC` avec code) |
| `POST /couronnes/detections` → 202 | `POST` multipart `fichier` (+ `libelle`, `parcelleId`, `gsdCm`, `chevauchementPx`) ; `POST /reference` (fichier serveur) |
| `GET /couronnes/detections[/{id}]` | `GET` (historique), `GET /{id}`, `POST /{id}/rafraichir`, `POST /{id}/relancer` |
| `GET …/{id}/resultats[.csv/.geojson]`, `…/apercu.jpg` | `GET /{id}/couronnes`, `/{id}/export.csv`, `/{id}/export.geojson`, `/{id}/apercu` |

Interface : l'onglet « Détection des oliviers » de l'en-tête (`static/couronnes.js`) propose :
- l'import d'une image ;
- l'historique ;
- l'aperçu avec les boîtes ;
- le nombre de couronnes, la confiance et le statut de compatibilité ;
- les exports ;
- les limites du modèle.

Détails : `outputs/integration_yolo/rapport_integration.md` et `api_couronnes.md`.

**Licence.** Les poids sont dérivés d'Ultralytics YOLO11, sous licence **AGPL-3.0**. Avant toute exposition à des utilisateurs externes, deux options :
- publier tout le code de l'application sous AGPL-3.0 ;
- acquérir une licence Ultralytics Enterprise.

Données d'entraînement : OliveTreeCrownsDb (CC BY 4.0), à citer.

## Tests

```bash
# FastAPI : 11 tests historiques sur les vraies données OQDS (extraits de rasters) et les 5 ONNX
#         + 22 tests multi-source (test_multisource.py) : non-régression OQDS bit à bit, images marocaines réelles, refus
#         + 27 tests de prétraitement (test_pretraitement.py, phase 2) : composants, compatibilité capteur, coordonnées
#         + 27 tests de détection de couronnes (test_couronnes.py, Étape 3) : ONNX, identité Ultralytics, tuiles, fusion, refus
.venv/Scripts/python -m pytest services/inference_api/tests -v -p no:cacheprovider --rootdir services/inference_api -W ignore

# Spring Boot : 8 tests MockMvc historiques + 4 tests du contrôle d'entrée, avec un faux service FastAPI (HTTP réel, port local)
#              + 5 tests du parcours « Détection des oliviers » (DetectionCouronnesApiTest)
# (JDK 17 requis : JAVA_HOME="C:/Program Files/Java/jdk-17")
cd services/backend-springboot && mvn test

# Bout en bout : les deux services lancés, puis
.venv/Scripts/python services/demo/demo_bout_en_bout.py --api http://localhost:8081
.venv/Scripts/python services/demo/demo_couronnes.py --api http://localhost:8081   # détection des couronnes
```

La démonstration bout en bout utilise **OQDS, déjà vu à l'Étape 1**. Ce n'est pas une validation externe : elle vérifie seulement que la chaîne applicative reproduit les scores de l'Étape 1. Son bilan est écrit dans `outputs/olivesmart_demo/demo_bout_en_bout.json`.

## Limites connues

- Aucune validation au Maroc, aucune donnée terrain : l'application est prête à recevoir de telles données, sans plus.
- G4 suppose une prévalence proche d'OQDS (environ 2,3 %). Une zone réellement plus touchée sera suspendue, ce qui est voulu : il faut alors une vérification humaine.
- Pas d'authentification ni de gestion des utilisateurs.
- Un seul worker d'inférence par défaut. Les jobs interrompus par un redémarrage de FastAPI passent en `ECHEC/INTERROMPUE` et peuvent être relancés depuis Spring.
- Le fond de carte OpenStreetMap n'est pas l'image analysée : il ne sert qu'au repérage.
- Seules les paires IN_DOMAIN sont analysées par défaut : RGB uint8 à 0,5 m, dans un CRS projeté. Les autres entrées sont refusées (422) ou réservées au mode exploratoire, désactivé par défaut.
- Capteur non renseigné : présumé compatible seulement pour les extraits de la grille OQDS historique (`mode_entree = COMPATIBILITE_HISTORIQUE_OQDS`, `capteur_verifie=false`). C'est une signature géométrique, pas une preuve de capteur.
- Les coordonnées des arbres doivent être transmises à pleine précision : 65 % des arbres OQDS sont à moins de 0,01 px d'un bord de pixel, et un arrondi WGS84 à 8 décimales (≈ 1 mm) change le pixel lu pour environ un tiers d'entre eux (écart de score jusqu'à 0,066). Ce comportement est antérieur à la phase 1. Correction isolée pour les nouveaux imports (phase 2) : `precision_coordonnees` (API) ou `--precision-coordonnees` (CLI) ; voir `outputs/architecture_multisource/implementation_phase2.md`.

### Prétraitement multi-capteurs (phase 2)

Composants dans `scripts/olv6_pretraitement.py` (sélection des bandes par rôle, radiométrie, masquage, plans de rééchantillonnage, agrégation exacte avec reprojection, recalage, harmonisation radiométrique relative) et `scripts/olv6_coordonnees.py`. Ils ne produisent **aucun score** et ne sont pas branchés sur le chemin Siamese v2. Expériences : `python scripts/experiences_phase2.py maroc|oqds|coordonnees` (sorties dans `outputs/architecture_multisource/phase2/`).
