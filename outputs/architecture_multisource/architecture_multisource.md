# OliveSmart OLV-6 — vers une plateforme multi-source

Date : 24/11/2026. Document d'architecture.

Aucun modèle n'a été réentraîné. Aucun checkpoint, aucune métrique de l'étape 1, aucun rapport existant n'a été modifié. Aucune inférence n'a été lancée. Le code des services FastAPI et Spring Boot **n'a pas été modifié** : le prototype vit dans ce dossier.

| Fichier | Contenu |
|---|---|
| `architecture_multisource.md` | Ce document : audit, architecture, composants, datasets, feuille de route |
| `prototype/olv6_multisource.py` | Prototype du guichet : profilage, détection du type, confrontation à la déclaration, contrôles de compatibilité, routage |
| `prototype/etude_compatibilite.py` | Étude reproductible sur les fichiers réels |
| `profils_et_routage.json` | Profils de 11 fichiers et décisions de 10 scénarios |
| `etude_pretraitement.json` | Prétraitement actuel et proposé sur les orthomosaïques marocaines (statistiques) |
| `figures/pretraitement_actuel_vs_propose.png` | Ce que le modèle recevrait aujourd'hui, et avec le prétraitement proposé |

---

## 1. Audit de l'existant

### 1.1 Chaîne actuelle

```
Navigateur ─► Spring Boot 3.5 (port 8081, H2/Postgres)
                 Exploitation ─ Parcelle ─ Olivier (WGS84)
                 ImageParcelle (GeoTIFF, date, capteur en texte libre)
                 Analyse (2 images, statut, statutLot G4) ─ ResultatArbre
              │ REST JSON (chemins de fichiers dans un stockage partagé)
              ▼
           FastAPI (port 8000)  /health  /model/info  POST /analyses  /analyses/{id}[/results]
              │ file persistée (storage/analyses/<id>/statut.json)
              ▼
           scripts/olv6_inference.py  (implémentation unique)
              reference_grid → read_aligned → load_trees → G5 → scorer (5 ONNX) → G1, G2, G3, G4
```

### 1.2 Contrat implicite du Siamese CNN v2

Il est lu dans le code et dans `model/info` :
- **Entrée.** Deux patchs RGB 32 × 32 px à 0,5 m (16 m de côté), centrés sur un arbre connu.
- **Normalisation.** Valeurs 8 bits / 255, puis normalisation OQDS (moyenne [0,599 ; 0,618 ; 0,575], écart-type [0,272 ; 0,264 ; 0,278]).
- **Domaine de validation.** WorldView-2 RGB 8 bits, 0,5 m natif, même capteur aux deux dates, Pouilles 2019 → 2021.
- **Sortie.** Disparition apparente d'une couronne. Ce n'est pas un état sanitaire, ni une maladie.

### 1.3 Ce qui est solide et réutilisable

- Implémentation unique de l'inférence, vérifiée contre l'étape 1 (scores OQDS retrouvés à 1e-7) et testée (`services/inference_api/tests`, 11 tests).
- Garde-fous G1–G5 calibrés et exposés ; suspension de lot (G4) propagée jusqu'à l'interface.
- File d'analyses persistée, erreurs typées (`ErreurDonnees` → 400 ; `ECHEC` explicite après redémarrage), racines de lecture contrôlées.
- Spring : séparation domaine / service / web, client d'inférence avec timeouts et erreurs typées, stockage IMPORTE / REFERENCE, tests avec un faux service.

### 1.4 Ce qui bloque le multi-source : défauts constatés sur des fichiers réels

L'étude `prototype/etude_compatibilite.py` a été menée sur les orthomosaïques OLEA-PRED et les images MN6, en appelant les **vraies** fonctions de lecture du cœur, sans inférence.

| # | Défaut | Preuve mesurée | Conséquence |
|---|---|---|---|
| D1 | `read_aligned` lit **toujours les bandes 1-3 comme R, G, B** | Les 4 fichiers marocains sont ordonnés **B, G, R, (RedEdge), NIR** (descriptions GDAL). Le cœur prendrait le bleu pour le rouge. | Image fausse **sans aucune erreur**. Le service produirait des scores. |
| D2 | Conversion des rasters non 8 bits : étirement par bande avec un **dénominateur plancher à 1** (`max(hi − lo, 1)`) | Sur une réflectance flottante (0–0,6), l'image produite est presque noire : MN6 Fkih Ben Salah moyenne 0,05–0,07 (max 53/255), MN6 Settat 0,04 (max 164), contre **0,60** attendu par la normalisation OQDS. | Entrées hors distribution. G1 (noir) ou G2 (luminosité) se déclencheraient peut-être, mais par accident. |
| D3 | Pixels NaN convertis en `uint8` sans masque | Avertissement NumPy « invalid value encountered in cast » sur les 4 fichiers (nodata = NaN, et fonds à 0) | Valeurs indéfinies dans les patchs proches des bords. |
| D4 | Rééchantillonnage **bilinéaire** quelle que soit la réduction | Drone à 2,2 cm vers 0,5 m : facteur **22**. Le bilinéaire n'échantillonne que 4 pixels sur ≈ 500. L'écart moyen avec une agrégation par moyenne est de 1,5 (FBS) à 5,9 (Settat) niveaux de gris, avec une texture différente. | Repliement de spectre. Le résultat dépend de la position de la grille. |
| D5 | Aucun contrôle du type ni du capteur | `ImageParcelle.capteur` est un texte libre jamais vérifié. Une paire drone 2023 / MN6 serait acceptée. | Fausses alertes de changement de capteur (déjà constatées dans l'audit drone / MN6). |
| D6 | Seuls les GeoTIFF sont acceptés, sans notion de photo | Pas d'entité pour une photo d'arbre ou de feuille, ni d'état « modèle requis » | Les nouveaux formats n'ont aucune place dans le modèle de données. |
| D7 | Une image déclarée RGB peut ne pas en être une | `DEM_Meknas.tif` (OliveTreeCrownsDb) : 3 bandes uint8, interprétation couleur R/G/B, mais c'est un **rendu coloré de MNT** (1 568 couleurs distinctes, contre > 100 000 pour OQDS). | Passerait tous les contrôles actuels. |

**Les données OQDS ne sont pas concernées.** Fichiers uint8 en R, G, B, à 0,5 m : le comportement actuel y est correct, et le prototype les classe `SIAMESE_V2_DOMAINE`.

### 1.5 Constat spectral sur les données marocaines (à confirmer par les auteurs)

Contrôle de plausibilité : rôles déclarés, NDVI calculé avec R et NIR.

| Fichier | NDVI végétation dense | Visible sur végétation (B / G / R) | Sol nu | Verdict |
|---|---|---|---|---|
| Drone Fkih Ben Salah | 0,60 | 0,27 / 0,23 / 0,11 → **Bleu > Vert** | NDVI −0,25 (PIR < Rouge) | à confirmer |
| Drone Settat | 0,55 | 0,17 / 0,14 / 0,09 → **Bleu > Vert** | NDVI −0,28 | à confirmer |
| MN6 Fkih Ben Salah | 0,44 | 0,145 / 0,129 / 0,134 → **Bleu > Vert** | NDVI 0,23 | à confirmer |
| MN6 Settat | 0,32 | 0,116 / 0,134 / 0,150 | NDVI 0,14 | plausible |

Les bandes Rouge et PIR sont cohérentes : NDVI élevé sur la végétation. En revanche, le bleu dépasse le vert sur la végétation, et le PIR est inférieur au rouge sur le sol nu (drone). Cela ne correspond pas à une réflectance de surface habituelle. Deux explications sont possibles :
- la calibration (panneau, capteur de lumière) ;
- l'étiquetage des bandes 1 et 2.

**Rien n'a été corrigé automatiquement.** La question est ajoutée aux demandes faites aux auteurs OLEA-PRED. C'est la raison d'être du contrôle C7 (section 2.4) : avertir sans réordonner.

### 1.6 Écart de domaine, au-delà du format

Même correctement lus, ces fichiers restent hors du domaine d'entraînement :
- **Radiométrie.** Une fois étirées, les moyennes RGB valent 0,20–0,54, contre 0,60–0,66 pour OQDS.
- **Netteté.** Elle dépend de la scène, et on ne peut donc pas la comparer directement. Laplacien moyen : 88 pour le drone de Settat agrégé à 0,5 m, 21 pour celui de Fkih Ben Salah (beaucoup de sol nu), 41 sur un extrait OQDS. À Settat, le drone est deux fois plus net que WorldView-2, qui est flou par nature (fonction de transfert de modulation, pansharpening).

Un prétraitement correct rend donc le Siamese v2 **exécutable**, pas **valide**. D'où la distinction entre `SIAMESE_V2_DOMAINE` et `SIAMESE_V2_EXPLORATOIRE`.

---

## 2. Architecture multi-source proposée

### 2.1 Vue d'ensemble

```
                      ┌──────────────────────────── FastAPI ────────────────────────────────┐
 Spring Boot          │                                                                       │
 POST /images  ──────►│ 1. GUICHET D'ENTRÉE  (/images/profil)                                 │
 (fichier + type      │    a. Profileur : bandes et rôles, résolution native, CRS, radiométrie,│
  déclaré, capteur,   │       nodata, date, capteur, EXIF/XMP, statistiques                    │
  date)               │    b. Détecteur de type, à partir de preuves                           │
                      │    c. Confrontation à la déclaration : confirmée / compatible /        │
                      │       non vérifiable / contradictoire                                  │
                      │    d. Contrôles de plausibilité (C7 spectral, palette)                 │
                      │                                                                       │
 POST /analyses ─────►│ 2. ROUTEUR  (registre des analyseurs)                                 │
                      │    Pour chaque analyseur enregistré : contrat.verifier(profils)        │
                      │    → SIAMESE_V2_DOMAINE | SIAMESE_V2_EXPLORATOIRE |                    │
                      │      MODELE_SPECIALISE_NECESSAIRE | REJET                              │
                      │                                                                       │
                      │ 3. PRÉTRAITEURS (par famille de source)                                │
                      │    satellite_rgb · satellite_multispectral · drone_ortho → grille     │
                      │    commune 0,5 m RGB uint8 + masque + journal des opérations           │
                      │                                                                       │
                      │ 4. ANALYSEURS  (plug-ins, chacun avec son contrat et ses garde-fous)   │
                      │    siamese_v2 (actif) · photo_arbre (futur) · feuilles (futur) · …     │
                      │                                                                       │
                      │ 5. RÉSULTAT TYPÉ : route, analyseur et version, prétraitements         │
                      │    appliqués, garde-fous, avertissements, prédictions (ou aucune)      │
                      └───────────────────────────────────────────────────────────────────────┘
```

**Principe directeur.** **Aucune image n'est envoyée à un modèle dont le contrat n'est pas satisfait.** Une image incompatible est conservée, profilée et classée `MODELE_SPECIALISE_NECESSAIRE` (ou `REJET`) : **aucun score n'est produit, pas même à zéro**.

### 2.2 Détection ou déclaration vérifiable du type (point 1)

L'utilisateur **déclare** le type et, si possible, le capteur et la date. Le guichet **détecte** à partir de preuves et confronte les deux.

| Type | Preuves utilisées | Vérifiable sans modèle ? |
|---|---|---|
| `satellite_rgb` / `satellite_multispectrale` | Géoréférencé, résolution ≥ 0,3 m, rôles des bandes (descriptions GDAL, interprétation couleur), PIR ou plus de 4 bandes | Oui |
| `aerien_ou_satellite_tres_fin` | Géoréférencé, 0,15–0,3 m | Partiellement : la déclaration tranche |
| `drone_orthomosaique_rgb` / `_multispectrale` | Géoréférencé, ≤ 0,15 m (inaccessible aux satellites civils) | Oui |
| `drone_image_brute` | Pas de géoréférence de pixels, EXIF/XMP de vol (DJI : altitude relative, tangage de nacelle, RTK) ; GSD estimé avec la table des caméras | Oui |
| `photo_sol_arbre` / `photo_feuille_branche` | Photo sans géoréférence ni métadonnées de vol | **Non** : la déclaration est enregistrée comme `non_verifiable`. Un classifieur de scène léger pourra la vérifier plus tard (section 2.7). |
| `rendu_cartographique` | uint8 avec moins de 5 000 couleurs distinctes sur l'échantillon, nom de fichier évocateur (DEM, MNT, carte…) | Oui (heuristique) |

**Règles de confrontation**
- Déclaration égale à la détection : **confirmée**.
- La détection ne peut pas trancher mais reste compatible avec la déclaration (photo arbre / feuille, aérien / satellite) : **compatible** ou **non_verifiable**. Le type déclaré est retenu et la traçabilité l'indique.
- Contradiction (par ex. orthomosaïque drone déclarée pour une image à 0,5 m ; feuille déclarée pour une photo DJI à 61 m nadir ; satellite RGB déclaré pour un rendu de MNT) : **REJET avec explication**, et l'utilisateur corrige.

### 2.3 Lecture des bandes, résolution, CRS, métadonnées (point 2)

Le profil (`Profil`, dans le prototype) est **calculé une fois à l'import** et stocké avec l'image. Il contient :
- format, taille, nombre de bandes, dtype, nodata, part de nodata ;
- rôles des bandes et **source de ces rôles** : descriptions, interprétation couleur, hypothèse (à confirmer) ou aucune ;
- CRS, CRS projeté ou non, **résolution native en mètres** (convertie depuis les degrés si besoin). La résolution native n'est jamais confondue avec la résolution de travail ;
- radiométrie : 8 bits d'affichage, 16 bits, réflectance flottante ;
- plages p2–p98, couleurs distinctes (détection de palette) ;
- date et capteur : lus, sinon **déclarés et tracés comme tels** ;
- EXIF/XMP pour les photos : marque, modèle, date, altitude relative, tangage, RTK, GSD estimé ;
- plausibilité spectrale (C7).

### 2.4 Contrôles de compatibilité avec le Siamese CNN v2 (point 4)

Chaque contrôle vaut `ok`, `a_pretraiter`, `bloquant` ou `a_confirmer`.

**Sur chaque image**

| Contrôle | ok | a_pretraiter | bloquant |
|---|---|---|---|
| C0 type | satellite | orthomosaïque drone, aérien | photo, image drone brute, rendu, inconnu |
| C1 géoréférence | CRS projeté | CRS géographique (reprojection) | absente |
| C2 bandes RGB | rôles R, G, B identifiés, dans l'ordre | rôles identifiés dans un autre ordre (sélection explicite), ou ordre R, G, B supposé (à confirmer) | rôles introuvables |
| C3 résolution native | 0,45–0,55 m | < 0,45 m (agrégation par moyenne) | > 0,6 m (**pas de sur-échantillonnage**) |
| C4 radiométrie | uint8 | 16 bits, réflectance (conversion documentée) | unité inconnue |
| C5 couverture | < 90 % nodata | — | ≥ 90 % nodata |
| C6 déclaration | cohérente | — | contradictoire |
| C7 plausibilité spectrale | plausible | `a_confirmer` : avertissement, sans correction automatique | — |

**Sur la paire**

| Contrôle | Règle |
|---|---|
| P1 | Même type aux deux dates |
| P2 | Même capteur (lu ou déclaré) |
| P3 | Rapport des résolutions natives ≤ 1,25 |
| P4 | Même radiométrie |
| P5 | Dates connues et ordonnées |

Ces contrôles s'ajoutent aux garde-fous G1–G5, qui restent inchangés et s'appliquent après l'inférence.

### 2.5 Routage et états sans prédiction fictive (point 5)

| Route | Condition (prototype) | Ce qui est produit |
|---|---|---|
| `SIAMESE_V2_DOMAINE` | 2 images satellite RGB 8 bits à 0,5 m natif, même capteur WorldView-2, aucun prétraitement, aucun avertissement | Analyse actuelle, inchangée |
| `SIAMESE_V2_EXPLORATOIRE` | Contrat technique satisfait après prétraitement, mais hors domaine validé (autre capteur, drone, réflectance…) | Analyse **étiquetée « non validée »**, avec la liste des prétraitements et des avertissements. Désactivable par configuration ; **désactivée par défaut** tant qu'aucune validation externe n'existe. |
| `MODELE_SPECIALISE_NECESSAIRE` | Photo, image drone brute, image unique (mono-date), résolution > 0,6 m, bandes introuvables | Image conservée et profilée, **aucune prédiction**, modèle requis indiqué |
| `REJET` | Déclaration contradictoire, rendu cartographique, paire de capteurs différents | Explication et correction demandée |

**Résultats sur les fichiers réels** (`profils_et_routage.json`) :

| Scénario | Route | Motif principal |
|---|---|---|
| OQDS 2019 → 2021 (WV-2 déclaré) | SIAMESE_V2_DOMAINE | — |
| FBS drone 2023 seul | MODELE_SPECIALISE_NECESSAIRE | Mono-date : le Siamese v2 compare deux dates |
| FBS drone → MN6 | REJET | P1 type, P2 capteur, P3 résolution (2,2 cm contre 0,5 m) |
| Settat MN6 → MN6 (paire hypothétique) | SIAMESE_V2_EXPLORATOIRE | Bandes B, G, R à réordonner ; réflectance à convertir |
| Settat drone → drone (paire hypothétique) | SIAMESE_V2_EXPLORATOIRE + avertissement | Agrégation ×22, conversion, bandes à confirmer (C7) |
| Photo DJI brute (FC6310R, 61 m, nadir, GSD ≈ 1,7 cm) | MODELE_SPECIALISE_NECESSAIRE | Orthorectification (photogrammétrie) préalable |
| Photo DJI brute déclarée « feuille » | REJET | Contradiction avec l'EXIF de vol |
| Tuile JPEG déclarée « photo d'arbre » | MODELE_SPECIALISE_NECESSAIRE | Futur modèle photo d'arbre ; déclaration non vérifiable |
| Rendu MNT déclaré « satellite RGB » | REJET | Palette de 1 568 couleurs, nom « DEM » |
| OQDS déclaré « orthomosaïque drone » | REJET | 0,5 m est incompatible avec un drone (≤ 15 cm) |

**Remarques sur les scénarios**
- Les deux paires hypothétiques utilisent le **même fichier aux deux dates**, uniquement pour exercer le routage. Ce ne sont pas de vraies paires temporelles.
- Le FBS drone → MN6 est routé en **REJET** et non en « modèle requis », car aucun modèle ne doit comparer deux capteurs différents.

### 2.6 Prétraitements spécifiques satellite / drone (point 3)

Chaque prétraitement est déterministe, journalisé dans le résultat, et produit la **grille commune** : RGB uint8 à 0,5 m, masque de validité, CRS projeté.

| Étape | Satellite RGB 8 bits | Satellite multispectral / réflectance (MN6, Pléiades…) | Orthomosaïque drone |
|---|---|---|---|
| Sélection des bandes | R, G, B par rôle (aujourd'hui : 1-3) | R, G, B **par rôle** : MN6 = bandes 3, 2, 1 | R, G, B par rôle : drone OLEA-PRED = 3, 2, 1 |
| Masque | Pixels noirs (G1) | NaN, nodata, fond à 0 sur toutes les bandes | Idem, plus les bords de mosaïque |
| Rééchantillonnage | Bilinéaire si la résolution native ≈ 0,5 m (inchangé, pour conserver l'équivalence avec l'étape 1) | Bilinéaire (≈ 0,5 m) | **Agrégation par moyenne** (facteur ≈ 22), jamais bilinéaire |
| Radiométrie | Aucune | Étirement **commun aux 3 bandes** (p1–p99), et **mêmes bornes aux deux dates** de la paire. Jamais d'étirement par date, qui fabriquerait du changement. | Idem |
| Harmonisation optique | — | — | Option de recherche : flou gaussien imitant la fonction de transfert de WorldView-2 (netteté 88 → ≈ 41). **À valider avant tout usage.** |
| Recalage | G5 (inchangé) | G5 | G5 ; les mosaïques drone sont souvent décalées de plusieurs mètres d'un vol à l'autre |

Le chemin **satellite RGB 8 bits doit rester bit à bit identique** à l'actuel : le test `test_pretraitement_identique_etape1` existe déjà. Les nouveaux prétraitements ne s'appliquent qu'aux autres familles.

### 2.7 Extensibilité : registre d'analyseurs (point 6)

```python
class Analyseur(Protocol):
    nom: str                   # "siamese_v2", "photo_arbre_v1", "feuilles_v1"
    version: str               # sha256 des poids, comme aujourd'hui
    statut: str                # "valide" | "experimental" | "desactive"
    types_acceptes: set[str]   # {"satellite_rgb", ...} | {"photo_sol_arbre"} | {"photo_feuille_branche"}
    cardinalite: int           # 2 (paire temporelle) | 1 (image seule)
    def verifier(self, profils) -> Controles: ...       # son propre contrat (C0-C7, P1-P5 pour le Siamese)
    def pretraiter(self, profils) -> Entrees: ...
    def analyser(self, entrees, contexte) -> Resultat: ...   # avec SES garde-fous et SON avertissement
    def info(self) -> dict: ...                          # domaine de validation, métriques, limites
```

**Analyseurs prévus**

| Analyseur | Entrée | Sortie | Statut |
|---|---|---|---|
| `siamese_v2` | Paire satellite (domaine) ou paire prétraitée (exploratoire) | Disparition apparente de couronne | Actif |
| `photo_arbre` | 1 photo au sol, rattachée à un olivier | État visuel de l'arbre : vigueur, dessèchement partiel, défoliation. **Pas de diagnostic** sans validation agronomique. | Futur |
| `feuilles` | 1 photo rapprochée | Classes de symptômes foliaires : sain, œil de paon, acariose (*Aculus olearius*), etc., avec probabilité et option « hors classes » | Futur |
| `classifieur_scene` | 1 photo | Arbre / feuille / autre : rend la déclaration **vérifiable** | Futur, léger |
| `ortho_drone` | Images drone brutes | Orthomosaïque (photogrammétrie, hors ligne) | Outil externe |

**Règles d'extension**
- Un nouvel analyseur n'est enregistré `valide` qu'avec :
  - son rapport de validation (jeu de test indépendant, métriques) ;
  - ses garde-fous (au minimum un contrôle hors distribution) ;
  - son avertissement d'usage.
- Avant cela, il reste `experimental`, invisible par défaut.
- Le routeur ne choisit **jamais** un analyseur hors de ses `types_acceptes`.
- Aucun analyseur n'est « par défaut » : en l'absence de candidat, la route est `MODELE_SPECIALISE_NECESSAIRE`.

### 2.8 Intégration FastAPI et Spring Boot, sans rupture (point 7)

**FastAPI : ajouts compatibles**

| Point d'accès | Rôle |
|---|---|
| `POST /images/profil` (nouveau) | `{chemin, type_declare?, capteur?, date?}` → profil, type retenu, cohérence, contrôles |
| `GET /analyseurs` (nouveau) | Registre : nom, version, statut, types acceptés, domaine |
| `POST /compatibilite` (nouveau) | `{images: [...]}` → route et motifs, **sans lancer d'analyse** |
| `POST /analyses` (inchangé pour OQDS) | Exécute d'abord le routeur. Domaine : comportement actuel. Exploratoire : refusé par défaut (`422 ENTREE_HORS_DOMAINE`, avec route et motifs), accepté si `autoriser_exploratoire=true` et la configuration le permet, résultats étiquetés. Modèle requis ou rejet : `422`, jamais de file d'attente. |
| `GET /model/info` | Conservé (alias de `/analyseurs/siamese_v2`) |

**Changement volontaire de comportement.** Un GeoTIFF drone ou MN6, accepté **silencieusement** aujourd'hui (D1–D3), sera refusé avec une explication. Les 11 tests existants (données OQDS) doivent passer inchangés ; de nouveaux tests utiliseront les fichiers réels de la section 2.5.

**Spring Boot : migrations additives** (colonnes nullables, aucune suppression)
- `ImageParcelle` :
  - `typeDeclare`, `typeDetecte`, `typeRetenu`, `coherenceDeclaration` ;
  - `resolutionNativeM`, `crs`, `bandesJson`, `radiometrie` ;
  - `profilJson` (TEXT), `routeParDefaut`, `dateSource` (`METADONNEE` | `DECLAREE`).
  - Le champ `capteur` existant est conservé.
- Le type d'entité « image » est élargi : `chemin` peut désigner un JPEG/PNG. L'extension `.tif` n'est plus le seul critère ; le profil fait foi.
- Nouvelle entité **`Observation`** pour les photos rattachées à un `Olivier` (ou à une parcelle). Champs : type, fichier, date, auteur, `statut` (`EN_ATTENTE_MODELE` | `ANALYSEE` | `REJETEE`), `analyseur`, `resultatJson`. L'entité `Analyse` reste dédiée aux paires temporelles.
- `Analyse` : ajout de `route` et `avertissementsJson`. Les `Statut`/`StatutLot` existants ne changent pas. `MODELE_SPECIALISE_NECESSAIRE` est un **état d'Observation ou de demande**, pas une analyse terminée.
- `AnalyseService.lancer` appelle `/compatibilite` avant la soumission et refuse avec `ApiException.invalide("ENTREE_HORS_DOMAINE", motifs)`.
- Interface : choix du type à l'import, profil affiché (« bandes lues : B, G, R, RE, NIR → R, G, B = 3, 2, 1 »), badge « exploratoire, non validé », liste « en attente d'un modèle spécialisé ».

---

## 3. Inventaire des composants réutilisables

| Composant | Fichier | Réutilisation | Changement requis |
|---|---|---|---|
| Lecture de grille 0,5 m | `scripts/olv6_inference.py` `reference_grid`, `read_aligned` | Chemin satellite 8 bits | Sélection des bandes par rôle, masque NaN, rééchantillonnage selon le facteur, conversion radiométrique injectée. **Équivalence OQDS à conserver.** |
| Recalage G5 | `phase_shift`, `windows`, `gray` ; `scripts/recalage.py` | Toutes les paires géoréférencées | Aucun |
| Ensemble ONNX, normalisation, seuil | `charger_modele`, `scorer` | Analyseur `siamese_v2` | À envelopper dans l'interface `Analyseur` |
| Garde-fous G1–G4 | `analyser` | `siamese_v2` | Aucun (seuils calibrés sur OQDS : les signaler en exploratoire) |
| Lecture des arbres | `load_trees` | Toute analyse par arbre, et rattachement des Observations | Aucun |
| File persistée, statuts, reprise | `services/inference_api/app/jobs.py` | Tous les analyseurs | Champ `analyseur` dans la requête |
| Racines de lecture, chemins sûrs | `app/inference.py` `resoudre_chemin` | Profilage | Aucun |
| Client d'inférence, erreurs typées | `InferenceClient.java` | Nouveaux appels `/compatibilite`, `/images/profil` | Ajout de méthodes |
| Stockage IMPORTE / REFERENCE | `StockageService.java` | Photos | Extensions acceptées |
| Import d'oliviers WGS84 | `ImportOliviersService.java` | Rattachement des Observations | Aucun |
| Gestion d'erreurs uniforme | `GestionErreurs.java`, `ApiException` | Nouveaux codes | Aucun |
| Profilage, type, compatibilité, routage | `outputs/architecture_multisource/prototype/olv6_multisource.py` | Point de départ du guichet | À déplacer dans `scripts/` ou `services/inference_api/app/`, avec des tests |
| Collecte de métadonnées d'imagerie | `scripts/collecte_images_maroc.py` | Recherche de paires satellite | Aucun |
| Inventaire géographique, candidats de couronnes | `outputs/validation_maroc/outils/inventaire_maroc.py` | Couches d'arbres pour le drone | Aucun |
| Protocole terrain | `scripts/protocole_terrain.py` | Vérité terrain des Observations | Ajout des photos |

---

## 4. Datasets nécessaires

| Besoin | Disponible localement | Manque | Piste (licence à vérifier avant usage) |
|---|---|---|---|
| **Satellite, domaine actuel** | OQDS WV-2 2019/2020/2021 (Pouilles) | — | — |
| **Satellite, validation externe Maroc** | MN6 2023 mono-date (OLEA-PRED) | Une paire de même capteur | Archive Maxar WV-2 Settat 2021-05-15 → 2023-04-13 (`outputs/validation_maroc/rapport_scraping.md`, achat) ; archives MN6 via les auteurs OLEA-PRED ou le CRTS |
| **Drone, paire temporelle** | Orthomosaïques OLEA-PRED 2023 (5 bandes, 2,2 cm), une seule date | Un 2ᵉ vol avec le même drone, **et la confirmation de l'ordre des bandes et de la calibration** (section 1.5) | Fiche `fiche_demande_acquisition_OLEA-PRED.md` |
| **Drone, détection de couronnes** | **OliveTreeCrownsDb** (`data/crownsdb`) : Meknès, DJI Phantom 4 RTK (FC6310R), 27/04/2021, images brutes et tuiles 1×1 à 9×9 avec boîtes VOC, MNT et nuage de points | Orthomosaïque (à produire par photogrammétrie) | Utile pour un détecteur de couronnes, **pas** pour du changement (une seule date) |
| **Photos d'arbres au sol** | Aucune | Un jeu annoté : état de l'arbre, avec date, position, variété, saison | Pas de jeu ouvert identifié. Collecte au Maroc avec `protocole_terrain.py`, consentement des exploitants, au moins 2 saisons. |
| **Photos de feuilles et branches** | Aucune | Jeu multi-classes, fonds réels | Jeux identifiés : Roboflow Universe « olive leaf diseases » (sain, *Aculus olearius*, œil de paon, tuberculose ; CC BY 4.0 annoncé) ; X-FIDO, Cruz et al. 2017, feuilles Xylella, **licence non précisée** ; sources listées par une étude sur des vergers marocains (arXiv 2610.35984). À compléter par une collecte locale : les jeux publics ont souvent un fond uni. |
| **Classifieur de scène** | Les tuiles OliveTreeCrownsDb et OQDS peuvent fournir la classe « vue aérienne » | Photos arbre et feuille | Construit à partir des deux jeux précédents |

**Règle.** Aucun de ces jeux ne sert à **valider** un modèle dans le domaine où il a été entraîné. Chaque analyseur futur a besoin d'un jeu de test indépendant, si possible marocain, annoté par un humain.

---

## 5. Feuille de route d'implémentation

Aucune phase ne réentraîne le Siamese v2. Les phases 0 à 3 ne touchent à aucun poids.

| Phase | Contenu | Critère d'acceptation |
|---|---|---|
| **0. Sécuriser l'existant** (≈ 2 j) | Dans `olv6_inference.py` : lever `ErreurDonnees` si les rôles R/G/B ne sont pas identifiés ou si le dtype n'est pas uint8 (en attendant la phase 2) ; masquer les NaN. | Les 11 tests passent ; scores OQDS identiques à 1e-7 ; un test sur `fbs_drone_sr.tif` échoue proprement (400) au lieu de produire des scores. |
| **1. Guichet de profilage** (≈ 4 j) | Déplacer `olv6_multisource.py` dans le service, avec `POST /images/profil` et `GET /analyseurs` ; colonnes additives dans `ImageParcelle` ; profil calculé à l'import ; affichage dans l'interface. | Les 10 scénarios réels de la section 2.5 donnent la même route en test automatisé ; les tests Spring existants passent. |
| **2. Routeur et prétraitements** (≈ 5 j) | `POST /compatibilite` ; gate dans `POST /analyses` ; prétraiteurs satellite multispectral et drone (rôles, masque, moyenne, étirement commun à la paire), journalisés ; mode exploratoire désactivé par défaut. | Chemin OQDS bit à bit identique ; paire MN6 → MN6 de test exécutable en exploratoire avec badge ; drone → MN6 refusé. |
| **3. Observations et états « modèle requis »** (≈ 3 j) | Entité `Observation`, import de photos (JPEG/PNG + EXIF), état `EN_ATTENTE_MODELE`, liste dans l'interface. | Une photo importée n'a **aucun** score ; l'API ne renvoie jamais de prédiction pour elle. |
| **4. Validation externe du Siamese v2** (dépend des données) | Paire WV-2 Maroc, ou paire drone OLEA-PRED après réponse des auteurs ; mesure des fausses alertes, puis de la détection. | Rapport de validation. Le mode exploratoire ne devient « validé » que pour le domaine testé. |
| **5. Analyseurs spécialisés** (après accord, hors périmètre actuel) | Collecte et annotation (section 4) ; entraînement `feuilles_v1`, `classifieur_scene`, puis `photo_arbre_v1` ; chacun avec rapport, garde-fous et statut `experimental` → `valide`. | Jeu de test indépendant ; calibration ; détection hors distribution ; avertissement non diagnostique. |

**Risques**

| Risque | Parade |
|---|---|
| Croire qu'un prétraitement correct suffit | Le mode exploratoire est désactivé et étiqueté. |
| Étirement radiométrique par date, qui fabrique du changement | Bornes communes à la paire. |
| Déclaration utilisateur erronée | Confrontation aux preuves, rejet si contradiction. |
| Seuils G2/G4 calibrés sur OQDS | Les signaler hors domaine. |
| Ordre des bandes OLEA-PRED incertain (section 1.5) | Confirmation des auteurs avant toute analyse drone. |

**Reproduire l'étude** (aucune inférence, ≈ 1 min) :
```bash
.venv/Scripts/python outputs/architecture_multisource/prototype/etude_compatibilite.py
```
