# API — Détection des oliviers (couronnes, YOLO11n)

Ce parcours est **distinct de l'analyse temporelle** (Siamese v2). Il **localise des couronnes** et ne donne **aucun diagnostic de santé**.

La documentation interactive est générée par FastAPI à l'adresse `http://localhost:8000/docs`, dans la section `/couronnes`.

## 1. FastAPI (`:8000`, préfixe `/couronnes`)

### Format des erreurs

Les erreurs ont la forme `{"detail": {"code", "message", …}}`.

| Code HTTP | Codes d'erreur |
|---|---|
| 400 | `FICHIER_INVALIDE` (chemin hors des racines autorisées ou fichier absent) |
| 404 | `DETECTION_INCONNUE` |
| 409 | `RESULTATS_NON_DISPONIBLES`, `IMAGE_NON_GEOREFERENCEE` |
| 422 | refus du contrôle d'entrée, avec le champ `profil` en plus de `code` et `message` (détail ci-dessous) |
| 503 | `DETECTEUR_INDISPONIBLE` |

Codes de refus possibles en 422 :
- `FORMAT_NON_SUPPORTE` ;
- `FICHIER_ILLISIBLE` ;
- `BANDES_INCOMPATIBLES` ;
- `RADIOMETRIE_INCOMPATIBLE` ;
- `IMAGE_TROP_PETITE` ;
- `IMAGE_TROP_GRANDE` ;
- `VUE_NON_NADIRALE` ;
- `ECHELLE_INCOMPATIBLE` ;
- `DECLARATION_CONTREDITE`.

### Routes

| Méthode | Chemin | Rôle |
|---|---|---|
| GET | `/couronnes/modele` | Décrit le modèle : nom, empreinte `onnx_sha256`, `seuil_score`, entrée et sortie, taille des tuiles, chevauchement par défaut, domaine d'échelle, performances Test, concordance avec PyTorch, licence, avertissement |
| POST | `/couronnes/compatibilite` | Contrôle d'entrée seul, sans inférence. Corps : `{image, gsd_cm?}`. Réponse : `{compatible, statut_compatibilite, avertissements, tuiles_prevues, profil}` |
| POST | `/couronnes/detections` | Lance une détection asynchrone et renvoie 202. Corps : `{image, gsd_cm?, chevauchement_px=320 (0–600), reference_externe?}`. Réponse : `{id, statut, etape, statut_compatibilite, avertissements, tuiles_prevues, liens}` |
| GET | `/couronnes/detections` | Liste les détections |
| GET | `/couronnes/detections/{id}` | Renvoie le statut : `EN_ATTENTE`, `EN_COURS` (avec l'étape « tuile k/n »), `TERMINEE` ou `ECHEC` (avec `erreur.type` et `erreur.message`) |
| GET | `/couronnes/detections/{id}/resultats` | Renvoie les résultats JSON (détail ci-dessous) |
| GET | `…/{id}/resultats.csv` | Liste les couronnes au format CSV, séparateur `;` |
| GET | `…/{id}/resultats.geojson` | Renvoie les polygones WGS84. Disponible seulement si l'image est géoréférencée |
| GET | `…/{id}/apercu.jpg` | Renvoie l'aperçu JPEG, de 1600 px au plus |

Le champ `image` est un chemin relatif au stockage partagé, ou un chemin absolu dans `OLIVESMART_READ_ROOTS`.

### Contenu de `/resultats`

| Champ | Contenu |
|---|---|
| `modele` | Description du modèle |
| `seuil_score` | Seuil validé appliqué |
| `image` | Fichier, `largeur_px`, `hauteur_px`, `gsd_cm`, `source_gsd`, `georeference`, `crs` |
| `statut_compatibilite` | Statut issu du contrôle d'entrée |
| `avertissements` | Liste des avertissements |
| `tuiles` | `nombre`, `chevauchement_px`, `ignorees_vides` |
| `nb_detections_brutes_toutes_tuiles` | Nombre de détections avant fusion |
| `nb_couronnes` | Nombre de couronnes retenues |
| `confiance` | `moyenne`, `mediane`, `min`, `max` |
| `apercu` | `facteur`, `largeur_px`, `hauteur_px` |
| `duree_s` | Durée de la détection |
| `message`, `avertissement` | Message de résultat et avertissement d'usage |
| `couronnes[]` | Liste des couronnes (détail ci-dessous) |

Chaque élément de `couronnes[]` contient :
- `id` ;
- `x1`, `y1`, `x2`, `y2` : pixels de l'image d'origine ;
- `score` : toujours supérieur ou égal au seuil ;
- `coupee_bord_tuile` ;
- `diametre_m`, si l'échelle est connue ;
- si l'image est géoréférencée : `x_crs`, `y_crs`, `lon`, `lat`, `contour_wgs84`.

### Statut de compatibilité (échelle)

| GSD | Statut | Exécution |
|---|---|---|
| 1,50–1,85 cm/px | `DOMAINE_VALIDE` | oui |
| 1,30–2,30 cm/px (hors plage précédente) | `HORS_DOMAINE_VALIDE` | oui, avec l'avertissement « résultats non validés » |
| inconnu | `ECHELLE_NON_VERIFIEE` | oui, avec un avertissement |
| < 1,30 ou > 2,30 cm/px | refus `ECHELLE_INCOMPATIBLE` (422) | non |

D'où vient le GSD :
- pour un GeoTIFF : de la transformation et du CRS ;
- pour une photo DJI : de l'EXIF/XMP (altitude relative, focale en équivalent 35 mm, largeur de l'image) ;
- sinon : de la valeur `gsd_cm` déclarée.

Une déclaration qui s'écarte de plus de 15 % des métadonnées donne le refus `DECLARATION_CONTREDITE`.

## 2. Spring Boot (`:8080`, préfixe `/api/detections-couronnes`)

### Format des erreurs

Le format est celui du reste de l'API : `{code, message, statut, horodatage}`.

| Méthode | Chemin | Rôle |
|---|---|---|
| POST | `/api/detections-couronnes` (multipart) | Importe une image et lance la détection. Champs : `fichier` (jpg, jpeg, png, tif ou tiff), `libelle?`, `parcelleId?`, `gsdCm?` (0,1–100), `chevauchementPx?` (0–600). Renvoie 202 |
| POST | `/api/detections-couronnes/reference` | Analyse un fichier serveur sans le copier. Corps JSON : `{chemin, libelle?, parcelleId?, gsdCm?, chevauchementPx?}`. Le chemin doit être dans `olivesmart.reference-roots`. Renvoie 202 |
| GET | `/api/detections-couronnes[?parcelleId=]` | Historique, du plus récent au plus ancien |
| GET | `/api/detections-couronnes/{id}` | Détail de la détection : statut, compatibilité, avertissements, nombre de couronnes, confiances, dimensions, GSD, tuiles, empreinte du modèle, erreur |
| POST | `/{id}/rafraichir` | Synchronise immédiatement la détection. Le sondage `@Scheduled` le fait aussi toutes les 3 s |
| POST | `/{id}/relancer` | Relance une détection en `ECHEC`. Sinon : 409 `NON_RELANCABLE` |
| GET | `/{id}/couronnes` | Couronnes enregistrées en base. 409 `RESULTATS_NON_DISPONIBLES` si la détection n'est pas terminée |
| GET | `/{id}/apercu` | Aperçu JPEG lu dans le stockage partagé (`couronnes/<inferenceId>/apercu.jpg`) |
| GET | `/{id}/export.csv` | Export CSV. Un en-tête `#` porte l'avertissement, le seuil, la compatibilité et l'empreinte du modèle |
| GET | `/{id}/export.geojson` | Export GeoJSON (Polygon ou Point). 409 `IMAGE_NON_GEOREFERENCEE` si l'image n'est pas géoréférencée |
| GET | `/modele` | `{joignable, modele}` ou `{joignable: false, erreur}` |

Statuts d'une détection : `SOUMISE`, `EN_COURS`, `TERMINEE`, `ECHEC`.

Quand FastAPI refuse une image (422), la détection est enregistrée en `ECHEC` avec `erreurType` égal au code du refus. Elle n'a alors **aucune couronne** et `inferenceId` vaut `null`.

### Tables

| Table | Contenu |
|---|---|
| `detection_couronnes` | Une détection : image, origine, compatibilité, résumé, empreinte du modèle, erreur |
| `couronne_detectee` | Une ligne par couronne : boîte, score, bord de tuile, diamètre, longitude et latitude, contour |

Ces tables sont indépendantes des tables de l'analyse temporelle (`analyse`, `resultat_arbre`, …).
