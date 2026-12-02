# OliveSmart OLV-6 — Étape 3 : intégration du détecteur de couronnes YOLO11n

**Objet.** Le détecteur de couronnes (YOLO11n, ONNX) est disponible dans l'application, comme parcours distinct « Détection des oliviers ». Il est servi par FastAPI, piloté par Spring Boot et affiché dans l'interface.

**Ce qui n'a pas été modifié :**
- le Siamese CNN v2 ;
- les checkpoints ;
- les rapports scientifiques ;
- les résultats OQDS ;
- les données brutes.

Aucun réentraînement n'a été lancé.

> **Rappel.** La détection *localise* des couronnes. Ce n'est **pas un diagnostic de santé**. Les performances ont été mesurées sur un seul vol drone marocain (OliveTreeCrownsDb, ≈ 1,7 cm/px). **Aucune performance n'est revendiquée sur les orthomosaïques OLEA-PRED** : ce sont des réflectances float32 multispectrales, que le contrôle d'entrée refuse (`RADIOMETRIE_INCOMPATIBLE`).

## 1. Audit de l'architecture existante (Mission 1)

| Couche | Existant | Réutilisé tel quel |
|---|---|---|
| FastAPI | `app/main.py` (lifespan, `/health`, `/analyses`, `/images/profil`) ; `jobs.py` : `GestionnaireAnalyses`, jobs persistés dans `storage/analyses/<id>/statut.json` ; `config.py` : stockage partagé, racines de lecture, `resoudre_chemin` | Gestionnaire de jobs (une sous-classe redéfinit `_executer`), résolution des chemins, configuration, format d'erreur `{detail: {code, message}}` |
| Spring Boot | Spring Boot 3.5.13 et JPA (H2 ou PostgreSQL) ; `InferenceClient` (RestClient avec `InferenceException` typée) ; `StockageService` (enregistrement des fichiers importés, contrôle des références) ; `ApiException` et `GestionErreurs` ; sondage `@Scheduled` toutes les 3 s | `InferenceClient` (étendu par ajout seulement), `StockageService.enregistrer` et `verifierReference`, `ApiException`, intervalle de sondage `olivesmart.inference.poll-interval-ms` |
| Interface | `static/index.html`, `app.js`, `style.css` : thème olive, Leaflet, carte des arbres | Variables CSS, classes `.bandeau`, `.statut`, `.defile`, `.avertissement`, zone `#message` |
| Garde-fous | Contrôle d'entrée multi-source (Siamese) ; G1 à G5 | Même principe : un refus en amont ne donne aucune prédiction |

Choix d'architecture :
- **nouveaux routeurs, nouvelles entités et nouveau script**, plutôt qu'une extension des entités `Analyse` et `ResultatArbre` ;
- la détection de couronnes n'a ni paire avant/après, ni arbres importés, ni décision de santé. Les mêler aurait créé une confusion entre les deux fonctions.

## 2. Ce qui a été réalisé

### 2.1 Cœur d'inférence et service FastAPI (Mission 2)

**`scripts/couronnes_inference.py` (nouveau)** est partagé par l'API et la CLI.

Chargement du modèle :
- le fichier ONNX est vérifié par son empreinte sha256 (`78c19475…98a2`) et par la forme de son interface ([1,3,640,640] → [1,5,8400]) ;
- le seuil 0,39451 est lu dans `export.json`, jamais codé en dur.

Prétraitement et post-traitement, **identiques à Ultralytics 8.4.219** :
- décodage OpenCV, conversion BGR→RGB ;
- LetterBox 640 (remplissage 114, arrondis −0,1/+0,1) ;
- seuil de score minimal 0,001, NMS IoU 0,6, 100 détections au plus par tuile ;
- `scale_boxes` avec un gain par axe.

Vérification : 100 tuiles, 497 couronnes, scores identiques, écart maximal de 0,00004 px sur les boîtes.

Découpage et fusion :
- tuiles de 912×608 px, la taille des tuiles 6×6 d'entraînement ;
- chevauchement de 320 px par défaut (les couronnes vont jusqu'à 560 px au 99ᵉ centile) ; les dernières tuiles sont alignées sur les bords de l'image ;
- le seuil validé est appliqué **avant** la fusion inter-tuiles. La fusion :
  - priorité aux boîtes non coupées, puis aux scores les plus élevés ;
  - entre deux tuiles différentes : suppression si IoU ≥ 0,5 ou IoS ≥ 0,6 ;
  - dans une même tuile : seuls deux fragments coupés par un bord intérieur sont réunis.

Contrôle d'entrée :
- formats : JPEG, PNG, GeoTIFF ;
- bandes RGB identifiées par `colorinterp`, jamais par leur ordre ;
- radiométrie uint8 obligatoire ;
- bande alpha ou nodata : les tuiles avec moins de 5 % de pixels valides sont ignorées ;
- vue nadirale (inclinaison de la nacelle lue dans le XMP DJI) ;
- échelle : GSD lu dans le GeoTIFF ou dans l'EXIF/XMP DJI, ou déclaré par l'utilisateur ; une déclaration contredite est refusée ;
- domaine d'échelle :

| GSD | Statut |
|---|---|
| 1,50–1,85 cm/px | `DOMAINE_VALIDE` |
| 1,30–2,30 cm/px | `HORS_DOMAINE_VALIDE`, avec avertissement |
| hors de cette plage | refus |
| inconnu | `ECHELLE_NON_VERIFIEE`, avec avertissement |

Mémoire :
- JPEG et PNG sont chargés entiers, 150 Mpx au plus ;
- les GeoTIFF sont lus par fenêtres, 1500 Mpx au plus ;
- 20 000 tuiles au plus ;
- le manque de mémoire est capturé et signalé (`MEMOIRE_INSUFFISANTE`) ;
- toutes ces limites se règlent par variables d'environnement.

Sorties :
- `resultats.json` ;
- `couronnes.csv` ;
- `couronnes.geojson`, si l'image est géoréférencée (contour WGS84 et diamètre en mètres) ;
- `apercu.jpg`, de 1600 px au plus.

**`services/inference_api/app/couronnes.py` (nouveau)** : routeur `/couronnes` et `GestionnaireDetections`, avec des jobs dans `storage/couronnes/<id>/`. Les routes sont décrites dans `api_couronnes.md`.

**`services/inference_api/app/main.py` (modifié, 4 ajouts).** Le dossier `services/` n'est pas suivi par git ; la version d'après modification est copiée dans `sauvegarde_avant/main.py.modifie_deja`.
1. `from . import couronnes`.
2. Dans le lifespan : `couronnes.demarrer()` après la création du gestionnaire d'analyses, et `couronnes.arreter()` après son arrêt. Si le chargement du détecteur échoue, seul `/couronnes` répond 503 ; le Siamese n'est pas touché.
3. La description de l'application mentionne le parcours `/couronnes`, puis `app.include_router(couronnes.router)`.
4. `/health` reçoit deux champs informatifs, `detecteur_couronnes_charge` et `erreur_detecteur_couronnes`, sans changer le code HTTP.

**`services/inference_api/requirements.txt`** : ajout de `opencv-python>=4.8`. Le service n'importe pas `ultralytics` à l'exécution : il n'utilise qu'onnxruntime, OpenCV, numpy et rasterio.

### 2.2 Spring Boot (Mission 3)

Nouveaux fichiers :
- `domain/DetectionCouronnes.java` et `domain/CouronneDetectee.java` : tables `detection_couronnes` et `couronne_detectee` ;
- `repository/DetectionCouronnesRepository.java` et `repository/CouronneDetecteeRepository.java` ;
- `service/DetectionCouronnesService.java`. Il gère :
  - la soumission ;
  - le sondage `@Scheduled` ;
  - l'enregistrement des couronnes, en écartant par précaution toute boîte sous le seuil ;
  - les échecs : refus 422 transformé en `ECHEC` avec code, 404, 20 échecs de sondage consécutifs ;
  - la relance ;
- `web/DetectionCouronnesController.java` : `/api/detections-couronnes`, avec import multipart, référence à un fichier serveur, historique, détail, rafraîchissement, relance, couronnes, aperçu, exports CSV et GeoJSON, modèle.

Fichier modifié :
- `service/InferenceClient.java` : **ajout seulement** de 4 enregistrements et 4 méthodes (`infoDetecteur`, `soumettreDetection`, `statutDetection`, `resultatsDetection`). Les appels existants sont inchangés ; l'original est dans `sauvegarde_avant/`.

Le parcours « Analyse temporelle » (contrôleurs, services, entités) n'a pas été modifié.

### 2.3 Interface (Mission 4)

| Fichier | Modification |
|---|---|
| `index.html` | 4 insertions : onglets « Analyse temporelle » et « Détection des oliviers » dans l'en-tête, enveloppe `#vue-temporelle` autour du contenu existant, conteneur `#vue-couronnes`, script `couronnes.js` |
| `app.js` | Non modifié |
| `couronnes.js` | Nouveau, portée isolée |
| `style.css` | Ajouts en fin de fichier seulement, avec les variables du thème existant |

L'onglet « Détection des oliviers » contient :
- un avertissement en tête : aucun diagnostic de santé, un seul vol évalué ;
- l'import d'une image, avec un champ facultatif pour le GSD, et une option pour une orthomosaïque déjà présente sur le serveur ;
- une fiche du modèle : empreinte, seuil, performances Test, tuiles, mention de licence ;
- la liste des limites du modèle ;
- un historique cliquable, avec statut, compatibilité, nombre de couronnes, confiance moyenne, et un bouton de relance en cas d'échec.

Le détail d'une détection affiche :
- un bandeau de compatibilité :
  - vert : `DOMAINE_VALIDE` ;
  - orange : résultats non validés, avec les avertissements ;
  - rouge : refus, avec la mention « aucune couronne » ;
- les chiffres : couronnes, confiance moyenne, minimum et maximum, seuil, résolution, tuiles et durée ;
- l'aperçu de l'image avec les boîtes dessinées sur un canvas :
  - vert si la confiance est d'au moins 0,70 ;
  - jaune en dessous ;
  - orange en pointillés si la boîte est coupée par un bord de tuile ;
  - au survol d'une ligne du tableau, la boîte correspondante est mise en évidence ;
- un curseur de confiance, qui ne fait que filtrer l'affichage et ne descend jamais sous le seuil validé ;
- le tableau des couronnes ;
- les exports CSV et GeoJSON (GeoJSON désactivé si l'image n'est pas géoréférencée).

L'onglet choisi est mémorisé dans `localStorage`, dans un try/catch.

## 3. Tests (Mission 5)

### 3.1 Synthèse

| Suite | Avant | Après | Journal |
|---|---|---|---|
| FastAPI (pytest) | 60 réussis | **87 réussis** (60 + 27 nouveaux) | `journaux/pytest_avant.log`, `journaux/pytest_apres.log` |
| Spring Boot (JUnit, MockMvc) | 12 réussis | **17 réussis** (12 + 5 nouveaux) | `journaux/mvn_apres.log` |
| Bout en bout (services réellement lancés) | – | réussi | `demo_couronnes.json` |

Les 60 tests FastAPI et les 12 tests Spring existants passent sans modification. Cela vaut non-régression du Siamese v2 : scores OQDS identiques au bit près, 5 ONNX, garde-fous, contrôle d'entrée.

### 3.2 Les 27 tests de `services/inference_api/tests/test_couronnes.py`

Modèle :
- chargement de l'ONNX, empreinte et interface ;
- refus d'un ONNX modifié (empreinte différente).

Concordance :
- **identité avec Ultralytics ONNX** sur 25 tuiles : mêmes boîtes et mêmes scores ;
- **cohérence avec PyTorch** : sur la bande Validation passée par le service, mAP50-95 à moins de 0,003 de PyTorch et à moins de 0,001 de l'ONNX évalué.

Images invalides :
- 7 cas paramétrés : texte renommé en `.jpg`, niveaux de gris, image trop petite, BMP, uint16, GeoTIFF sans rôle de bande, satellite à 0,5 m. Chacun donne un code 422 précis et aucun job ;
- chemins hors des racines autorisées ;
- échelle et déclarations contradictoires ;
- **OLEA-PRED** (`fbs_drone_sr.tif`) refusé, avec `RADIOMETRIE_INCOMPATIBLE`.

Tuiles, fusion et NMS :
- grille de tuiles sur 6 cas : couverture complète, chevauchement, alignement sur les bords, petites images ;
- fusion des doublons inter-tuiles et des fragments ;
- NMS identique à torchvision.

Grandes images et mémoire :
- JPEG entier puis GeoTIFF tuilé géoréférencé (EPSG:32629), avec contrôle des coordonnées par pyproj ;
- dépassement des limites mémoire et du nombre de tuiles ;
- orthomosaïque avec bande alpha : les zones vides sont ignorées.

Routes :
- erreurs 404, 409, 422 et 503 ;
- le parcours `/couronnes` n'affecte pas `/analyses`.

### 3.3 Les 5 tests de `DetectionCouronnesApiTest.java`

Ils utilisent un faux FastAPI en HTTP réel (`FauxServiceInference`, étendu aux routes `/couronnes`).

1. **Import, persistance, historique et exports** :
   - la requête transmise contient le chemin, `gsd_cm` et `reference_externe` ;
   - code 409 avant la fin ;
   - synchronisation : 3 couronnes enregistrées, la boîte sous le seuil est écartée ;
   - historique ;
   - CSV avec avertissement ;
   - GeoJSON avec Polygon et Point ;
   - aperçu lu dans le stockage partagé ;
   - **aucune analyse temporelle créée**.
2. **Refus du contrôle d'entrée** (422 `ECHELLE_INCOMPATIBLE`) : détection en `ECHEC`, `inferenceId` à null, 0 couronne, export refusé.
3. **EN_COURS, puis ECHEC, puis relance** : la détection aboutit ensuite à 3 couronnes. Relancer une détection terminée donne 409.
4. **Validations** :
   - extension `.bmp` ;
   - GSD négatif ;
   - parcelle inconnue ;
   - référence hors des racines autorisées ;
   - référence valide, avec chevauchement transmis.
5. **Service injoignable** : `ECHEC SERVICE_INFERENCE_INJOIGNABLE`, `/modele` renvoie `joignable: false`.

### 3.4 Bout en bout (`services/demo/demo_couronnes.py`)

La chaîne testée va du navigateur simulé à FastAPI et à ONNX Runtime, en passant par Spring Boot :
- FastAPI sur `:8010` ;
- le jar Spring sur `:8091` ;
- une base H2 sur fichier ;
- un stockage partagé temporaire.

| Contrôle | Résultat |
|---|---|
| Photo drone entière DJI_0408 (5472×3648 px, bande Validation), importée par multipart | `TERMINEE`, `DOMAINE_VALIDE`, GSD 1,673 cm/px lu dans l'EXIF/XMP, 108 tuiles |
| Couronnes détectées / annotées | 111 / 105 ; 103 annotations retrouvées à IoU ≥ 0,5 |
| Doublons (paires de détections à IoU > 0,5) | 0 |
| Durée | 15,5 s côté FastAPI, 19,9 s au total, sur CPU |
| Export CSV / aperçu / GeoJSON | 111 lignes / `image/jpeg` / 409 (photo non géoréférencée : comportement attendu) |
| Image satellite OQDS 0,5 m (référence serveur) | `ECHEC ECHELLE_INCOMPATIBLE`, aucune couronne |
| Analyse temporelle après ces opérations | joignable, seuil Siamese 0,718514, 5 ONNX : inchangé |

> Ce bout en bout est un **test de fonctionnement**, **pas une mesure de performance** :
> - la photo appartient à la bande Validation, utilisée pour choisir le seuil ;
> - les mêmes arbres figurent sur des photos d'entraînement voisines.
>
> Les seules performances de référence restent celles du Test, rapportées par `outputs/detection_couronnes/` : mAP50 0,839, mAP50-95 0,545, F1 0,823.

L'interface a été vérifiée de trois façons :
- analyse syntaxique de `couronnes.js` ;
- service des fichiers statiques par le jar ;
- tests des routes qu'elle appelle.

Elle **n'a pas été testée visuellement** dans un navigateur au cours de cette étape. C'est à faire lors de la recette (section 6).

## 4. Licences (obligation AGPL-3.0)

Ultralytics YOLO11 est distribué sous **AGPL-3.0**. Ultralytics considère les poids affinés avec son code comme des œuvres dérivées.

Conséquences :
- l'exécution par onnxruntime, sans le paquet `ultralytics`, **ne lève pas** cette obligation ;
- usage interne, recherche ou démonstration locale : pas d'obligation de publication ;
- **avant toute exposition à des utilisateurs externes** (service réseau, SaaS, application distribuée), il faut soit :
  - publier le code source complet de l'application qui sert le modèle sous AGPL-3.0 (FastAPI, Spring Boot, interface), ce que l'article 13 exige aussi pour un accès par le réseau ;
  - soit acquérir une **licence Ultralytics Enterprise**.

Données : OliveTreeCrownsDb est sous **CC BY 4.0**. L'attribution est obligatoire : la citer dans l'interface ou la documentation, et dans toute publication.

La mention de licence figure :
- dans `/couronnes/modele` ;
- dans la fiche du modèle de l'interface ;
- dans `services/README.md`.

**Aucune exposition externe n'a été faite.**

## 5. Limites

- **Domaine** : un seul vol, un seul verger marocain, une seule date (avril 2021), un seul capteur DJI, ≈ 1,7 cm/px. La généralisation à d'autres vergers, saisons, densités ou capteurs n'est pas mesurée.
- **Orthomosaïques** : la chaîne les accepte (GeoTIFF RGB uint8 tuilé), et un test de fonctionnement synthétique passe. Mais **aucune orthomosaïque annotée** n'a servi à mesurer une performance. Effets non mesurés :
  - artefacts d'orthorectification ;
  - lignes de raccord ;
  - autre GSD.
- **OLEA-PRED** : refusé (réflectance float32 multispectrale). Aucune conversion validée vers du RGB 8 bits ; aucune performance revendiquée.
- **Couronnes coupées** : le chevauchement et la fusion réduisent les fragments et les doublons (0 doublon sur la photo de démonstration) sans les éliminer. Les boîtes concernées sont signalées (`coupee_bord_tuile`).
- **Faux positifs possibles** : objets artificiels, autres arbres (le modèle n'est pas un classifieur d'espèces).
- **Diamètre** : la largeur de la boîte multipliée par le GSD donne une indication, pas une mesure de couronne.
- **Calcul** : CPU seulement ; environ 0,07 à 0,15 s par tuile, soit 8 à 16 s pour une photo de 20 Mpx.
- **Concurrence** : un seul worker de détection. La file est persistée, mais une détection en cours lors d'un redémarrage de FastAPI passe en `ECHEC`, puis peut être relancée.
- **Pas d'authentification** : comme le reste de l'application.

## 6. Étapes restantes pour finaliser OliveSmart

1. **Recette visuelle** de l'onglet « Détection des oliviers » dans un navigateur : import, suivi, boîtes, exports, affichage sur petit écran.
2. **Validation externe** :
   - annoter au moins une orthomosaïque ou un vol marocain indépendant (autre verger ou autre date) ;
   - mesurer précision, rappel et F1 par le service, avec le chevauchement par défaut ;
   - ajuster les plages de GSD si nécessaire.
3. **Licence** : choisir entre publication sous AGPL-3.0 et licence Ultralytics Enterprise **avant** toute mise à disposition externe ; ajouter l'attribution CC BY 4.0 dans l'interface publique.
4. **Lien entre les deux parcours** (facultatif, à concevoir séparément) : utiliser les couronnes géoréférencées comme inventaire d'arbres pour l'analyse temporelle. C'est une décision méthodologique à valider : la résolution est de 1,7 cm contre 50 cm, et il faut apparier les arbres.
5. **Exploitation** : authentification et rôles, purge des fichiers importés, GPU ou plusieurs workers pour les grandes orthomosaïques, supervision (`/health` expose déjà l'état du détecteur).
6. **Versionnement** : `services/` n'est pas suivi par git. L'ajouter au dépôt, et faire un commit sur demande, pour tracer ces changements.

## 7. Fichiers

| Fichier | Contenu |
|---|---|
| `outputs/integration_yolo/rapport_integration.md` | Ce rapport |
| `outputs/integration_yolo/api_couronnes.md` | Documentation des API FastAPI et Spring Boot |
| `outputs/integration_yolo/demo_couronnes.json` | Bilan du test bout en bout |
| `outputs/integration_yolo/journaux/` | Journaux pytest (avant/après) et Maven |
| `outputs/integration_yolo/sauvegarde_avant/` | Copies d'avant modification : `InferenceClient.java`, `index.html`, `app.js`, `style.css` ; plus `main.py` déjà modifié |
