"""OLV-6 — contrôle d'entrée multi-source : profilage, type d'image, compatibilité avec le Siamese CNN v2, routage.

Utilisé par :
  - scripts/olv6_inference.py : choix explicite des bandes R, G, B (bandes_rgb_fichier) ;
  - scripts/inferer_nouvelle_zone.py : refus des entrées hors domaine en ligne de commande ;
  - services/inference_api : POST /images/profil, POST /compatibilite, porte d'entrée de POST /analyses.

Il ne charge aucun modèle et ne produit aucun score. Quatre routes :
  IN_DOMAIN                   format du produit d'entraînement : satellite RGB 8 bits, bandes R, G, B déclarées par le
                              fichier, 0,5 m natif, CRS projeté, capteur WorldView-2 ou non renseigné (signalé).
                              Le chemin d'inférence historique est appliqué tel quel.
  EXPLORATORY                 lisible après un prétraitement explicite, mais hors du domaine validé. DÉSACTIVÉ par défaut.
                              Même activé, seules les paires 8 bits à 0,5 m peuvent être exécutées en phase 1 ; la
                              réflectance et les orthomosaïques drone ne le peuvent pas (inference_autorisee = False).
  SPECIALIZED_MODEL_REQUIRED  aucun modèle validé pour ce type d'entrée (photo, image drone brute, image seule,
                              résolution > 0,6 m, bandes sans RGB). Aucun score.
  REJECTED                    entrée invalide ou contradictoire (rendu cartographique, déclaration contredite, capteurs
                              différents, dates inversées, bandes non identifiées…). Aucun score.

Règles :
  - les rôles des bandes ne sont JAMAIS déduits d'un indice numérique ;
  - une métadonnée absente est signalée, jamais remplacée par une valeur inventée ;
  - aucune normalisation radiométrique n'est appliquée ici.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

IN_DOMAIN, EXPLORATORY, SPECIALIZED, REJECTED = "IN_DOMAIN", "EXPLORATORY", "SPECIALIZED_MODEL_REQUIRED", "REJECTED"
ROUTES = {
    IN_DOMAIN: "Format du produit d'entraînement (WorldView-2 RGB 8 bits, 0,5 m) : chemin d'inférence historique.",
    EXPLORATORY: "Exécutable seulement après prétraitement, hors domaine validé : désactivé par défaut, résultats non validés.",
    SPECIALIZED: "Aucun modèle validé pour cette entrée : image conservée, aucune prédiction.",
    REJECTED: "Entrée invalide ou contradictoire : correction demandée, aucune prédiction.",
}
TYPES = {
    "satellite_rgb": "Image satellite couleur, 3 bandes R, G, B",
    "satellite_multispectrale": "Image satellite avec R, G, B et d'autres bandes (PIR…)",
    "aerien_ou_satellite_tres_fin": "Raster géoréférencé entre 15 et 30 cm (aérien ou satellite 30 cm)",
    "drone_orthomosaique_rgb": "Orthomosaïque drone RGB, ≤ 15 cm",
    "drone_orthomosaique_multispectrale": "Orthomosaïque drone multispectrale, ≤ 15 cm",
    "drone_image_brute": "Photo drone individuelle, non orthorectifiée",
    "photo_sol_arbre": "Photographie d'un olivier prise au sol",
    "photo_feuille_branche": "Photographie de feuilles ou de branches",
    "photo_non_georeferencee": "Photo sans géoréférence ni métadonnées de vol",
    "rendu_cartographique": "Rendu coloré (MNT, carte, capture), pas une image de luminance",
    "inconnu": "Type indéterminé",
}
ROLES_VALIDES = ("R", "G", "B", "NIR", "RE", "PAN", "AUTRE")
RES_CIBLE, TOL_DOMAINE, RES_MAX_NATIVE = 0.5, 0.05, 0.6
RAPPORT_RES_MAX = 1.25
EXT_RASTER = (".tif", ".tiff", ".vrt", ".img", ".jp2")

# (largeur du capteur en mm, focale en mm) des caméras drone connues, pour estimer le GSD d'une photo nadir
CAMERAS = {"FC6310": (13.2, 8.8), "FC6310R": (13.2, 8.8), "FC6310S": (13.2, 8.8), "FC6360": (4.96, 5.74),
           "FC220": (6.17, 4.73), "FC330": (6.17, 3.61)}
_ROLES_RX = [("R", r"^(red|rouge|r|b04|band ?4 ?- ?red)$"), ("G", r"^(green|vert|g|b03)$"), ("B", r"^(blue|bleu|b|b02)$"),
             ("NIR", r"^(nir|pir|near.?infrared|b08|nir1)$"), ("RE", r"^(red.?edge|rededge|re|b05)$"),
             ("PAN", r"^(pan|panchromatic|panchromatique)$")]
_CLES_DATE_ACQ = ("ACQUISITION_DATE", "ACQUISITIONDATE", "DATE_ACQUISITION", "IMAGING_DATE", "ACQUISITION_START_TIME",
                  "FIRSTLINETIME")
_CLES_CAPTEUR = ("SENSOR", "SATELLITE", "SATELLITEID", "SATID", "PLATFORM", "MISSION", "INSTRUMENT")


class EntreeIllisible(ValueError):
    """Fichier absent ou illisible comme image."""


@dataclass
class Profil:
    chemin: str
    format: str = ""
    taille_px: list = field(default_factory=list)
    n_bandes: int = 0
    dtype: str = ""
    nodata: str | None = None
    georeference: bool = False
    crs: str | None = None
    crs_projete: bool | None = None
    resolution_native_m: float | None = None
    source_resolution: str | None = None          # transform | exif_estimation | None
    roles_bandes: list = field(default_factory=list)
    source_roles: str = "inconnue"                # descriptions | colorinterp | declaration | inconnue
    radiometrie: str = ""
    plage_valeurs_p2_p98: list = field(default_factory=list)
    part_invalide: float | None = None            # NaN, nodata déclaré, ou fond constant non déclaré
    fond_valeur: float | None = None              # valeur de remplissage NON déclarée (identique sur toutes les bandes)
    couleurs_distinctes_echantillon: int | None = None
    pixels_echantillon: int | None = None
    date_acquisition: str | None = None
    source_date: str | None = None                # metadonnee | exif | declaration | None
    date_fichier: str | None = None               # TIFFTAG_DATETIME : date d'écriture du fichier, PAS d'acquisition
    capteur: str | None = None
    source_capteur: str | None = None             # metadonnee | exif | declaration | None
    exif: dict = field(default_factory=dict)
    type_detecte: str = "inconnu"
    preuves: list = field(default_factory=list)
    type_declare: str | None = None
    coherence_declaration: str = "non_declare"    # confirmee | compatible | non_verifiable | contradictoire | non_declare
    type_retenu: str = "inconnu"
    plausibilite_spectrale: dict = field(default_factory=dict)
    avertissements: list = field(default_factory=list)
    contradictions: list = field(default_factory=list)
    grille_oqds_historique: bool = False          # extrait exact de la grille des rasters OQDS (signature, pas un capteur)

    def resume(self) -> dict:
        d = asdict(self)
        return d


# ----------------------------------------------------------------------------------------------- rôles des bandes
def roles_depuis_metadonnees(descriptions, colorinterp) -> tuple[list, str]:
    """Rôles lus dans les descriptions GDAL, puis dans l'interprétation couleur. Jamais d'après la position."""
    roles = []
    for d in descriptions:
        d = (d or "").strip().lower()
        roles.append(next((r for r, rx in _ROLES_RX if d and re.match(rx, d)), None))
    if any(roles):
        return roles, "descriptions"
    ci = [str(c).lower() for c in colorinterp]
    m = {"red": "R", "green": "G", "blue": "B"}
    if {"red", "green", "blue"} <= set(ci):
        return [m.get(c) for c in ci], "colorinterp"
    return [None] * len(ci), "inconnue"


def indices_rgb(roles) -> tuple[int, int, int] | None:
    """Indices GDAL (1-based) des bandes R, G, B d'après leurs rôles, ou None si un rôle manque ou est en double."""
    if any(roles.count(r) != 1 for r in ("R", "G", "B")):
        return None
    return tuple(roles.index(r) + 1 for r in ("R", "G", "B"))


def bandes_rgb_fichier(path) -> tuple[int, int, int] | None:
    """Indices R, G, B d'un raster selon SES métadonnées (descriptions ou interprétation couleur), sinon None."""
    import rasterio
    with rasterio.open(path) as s:
        roles, _ = roles_depuis_metadonnees(s.descriptions, [c.name for c in s.colorinterp])
    return indices_rgb(roles)


# ----------------------------------------------------------------------------------------------- profilage
_ALIAS_CAPTEURS = [(r"^(WV0?2|WORLDVIEW0?2)", "WORLDVIEW-2"), (r"^(WV0?3|WORLDVIEW0?3)", "WORLDVIEW-3"),
                   (r"^(GE0?1|GEOEYE0?1)", "GEOEYE-1"), (r"^PLEIADESNEO|^PNEO", "PLEIADES-NEO"), (r"^(PLEIADES|PHR)", "PLEIADES"),
                   (r"^(MN6|MOHAMMEDVI|MOHAMMED6)", "MOHAMMED-VI"), (r"^(S2|SENTINEL2)", "SENTINEL-2")]


def _norm_capteur(c):
    """Nom canonique d'un capteur : « WV2 », « WV-02 » et « WorldView-2 » désignent le même satellite.
    La distinction des satellites d'une même constellation (Pléiades 1A / 1B) n'est pas faite."""
    if not c:
        return ""
    n = re.sub(r"[^A-Z0-9]", "", str(c).upper())
    return next((canon for rx, canon in _ALIAS_CAPTEURS if re.match(rx, n)), n)


# Grille des deux rasters du produit d'entraînement (data/raw/repository/raster_data/2019|2021_WV2_RGB.tif) : valeurs
# figées ici pour ne pas dépendre de la présence des fichiers. Sert UNIQUEMENT au mode de compatibilité historique.
GRILLE_OQDS = {"crs": "EPSG:32633", "res": 0.5, "x0": 706165.0, "y0": 4513574.0,
               "bounds": (706165.0, 4508710.5, 713396.0, 4513574.0)}
MODE_STANDARD, MODE_HISTORIQUE = "STANDARD", "COMPATIBILITE_HISTORIQUE_OQDS"


def sur_grille_oqds(crs, transform, bounds) -> bool:
    """Vrai si le raster est un extrait exact de la grille OQDS : même CRS, pas de 0,5 m, origine alignée sur la grille,
    emprise incluse dans celle du produit. C'est une signature géométrique, pas une preuve de capteur."""
    g = GRILLE_OQDS
    if crs is None or crs.to_string() != g["crs"]:
        return False
    if abs(transform.a - g["res"]) > 1e-9 or abs(transform.e + g["res"]) > 1e-9 or transform.b or transform.d:
        return False
    cx, cy = (transform.c - g["x0"]) / g["res"], (transform.f - g["y0"]) / g["res"]
    if abs(cx - round(cx)) > 1e-6 or abs(cy - round(cy)) > 1e-6:
        return False
    l, b, r, t = g["bounds"]
    return bounds.left >= l - 1e-6 and bounds.bottom >= b - 1e-6 and bounds.right <= r + 1e-6 and bounds.top <= t + 1e-6


def _profil_raster(p: Profil, path: Path):
    import rasterio
    try:
        s = rasterio.open(path)
    except Exception as e:  # noqa: BLE001
        raise EntreeIllisible(f"{path.name} : raster illisible ({type(e).__name__}).") from e
    with s:
        p.format, p.taille_px, p.n_bandes, p.dtype = s.driver, [s.width, s.height], s.count, s.dtypes[0]
        p.nodata = None if s.nodata is None else str(s.nodata)
        p.georeference = s.crs is not None and not s.transform.is_identity
        if p.georeference:
            p.crs = s.crs.to_string()
            p.crs_projete = bool(s.crs.is_projected)
            if s.crs.is_projected:
                f = float(s.crs.linear_units_factor[1])
                p.resolution_native_m = round(float(max(abs(s.res[0]), abs(s.res[1]))) * f, 4)
            else:
                lat = (s.bounds.top + s.bounds.bottom) / 2
                p.resolution_native_m = round(max(s.res[0] * 111320 * math.cos(math.radians(lat)), s.res[1] * 110540), 4)
                p.avertissements.append("CRS géographique (degrés) : résolution convertie en mètres à la latitude du centre.")
            p.source_resolution = "transform"
        else:
            p.avertissements.append("Raster sans géoréférence (pas de CRS ou transformation identité).")
        p.roles_bandes, p.source_roles = roles_depuis_metadonnees(s.descriptions, [c.name for c in s.colorinterp])
        p.grille_oqds_historique = sur_grille_oqds(s.crs, s.transform, s.bounds)
        tags = {k.upper(): v for k, v in s.tags().items()}
        p.date_fichier = tags.get("TIFFTAG_DATETIME")
        acq = next((tags[k] for k in _CLES_DATE_ACQ if tags.get(k)), None)
        if acq:
            p.date_acquisition, p.source_date = acq, "metadonnee"
        cap = next((tags[k] for k in _CLES_CAPTEUR if tags.get(k)), None)
        if cap:
            p.capteur, p.source_capteur = cap, "metadonnee"
        h, w = min(s.height, 1024), min(s.width, 1024)
        a = s.read(out_shape=(s.count, h, w)).astype(np.float64)    # échantillon décimé de toute l'emprise
    invalide = ~np.isfinite(a).all(0)
    if p.nodata not in (None, "nan"):
        invalide |= (a == float(p.nodata)).all(0)
    if p.dtype != "uint8" and p.n_bandes >= 2:
        # Remplissage non déclaré : même valeur quasi nulle sur TOUTES les bandes, fréquente (ex. 1/65536 = trace d'une
        # conversion 16 bits). Une réflectance réelle n'est jamais identique sur 3 à 5 bandes à 1e-3 près.
        egal = (a == a[:1]).all(0) & ~invalide
        if egal.mean() > 0.001:
            vals, cnt = np.unique(a[0][egal], return_counts=True)
            v = float(vals[cnt.argmax()])
            if abs(v) <= 1e-3 and cnt.max() / a[0].size > 0.001:
                p.fond_valeur = v
                invalide |= egal & (a[0] == v)
                p.avertissements.append(f"Valeur de remplissage non déclarée détectée : {v:.6g} sur toutes les bandes "
                                        f"({cnt.max() / a[0].size:.1%} de l'échantillon) ; nodata déclaré : {p.nodata}. "
                                        "Pixels exclus, à confirmer par le fournisseur.")
    p.part_invalide = round(float(invalide.mean()), 4)
    v = a[:, ~invalide]
    p.pixels_echantillon = int(v.shape[1])
    if v.size:
        p.plage_valeurs_p2_p98 = [round(float(x), 4) for x in np.percentile(v, [2, 98])]
        if p.dtype == "uint8" and p.n_bandes >= 3:
            px = v[:3].T.astype(np.int64)
            p.couleurs_distinctes_echantillon = int(len(np.unique(px[:, 0] * 65536 + px[:, 1] * 256 + px[:, 2])))
    hi = p.plage_valeurs_p2_p98[1] if p.plage_valeurs_p2_p98 else None
    if p.dtype == "uint8":
        p.radiometrie = "uint8"
    elif p.dtype in ("uint16", "int16"):
        p.radiometrie = "entier_16_bits"
    elif p.dtype.startswith("float"):
        p.radiometrie = "reflectance_flottante" if hi is not None and hi <= 1.5 else "flottant_unite_inconnue"
    else:
        p.radiometrie = f"autre_{p.dtype}"
    p.plausibilite_spectrale = _plausibilite(a, ~invalide, p.roles_bandes)


def _plausibilite(a, ok, roles):
    """Contrôle physique des rôles (avertissement uniquement, jamais une correction automatique)."""
    if not {"R", "G", "B", "NIR"} <= {r for r in roles if r}:
        return {"statut": "non_verifiable", "raison": "PIR absent ou rôles inconnus"}
    i = {r: roles.index(r) for r in ("R", "G", "B", "NIR")}
    ok = ok & (a > 0).all(0)
    if ok.sum() < 1000:
        return {"statut": "non_verifiable", "raison": "trop peu de pixels valides"}
    nd = (a[i["NIR"]] - a[i["R"]]) / (a[i["NIR"]] + a[i["R"]] + 1e-12)
    veg, sol = ok & (nd >= np.percentile(nd[ok], 90)), ok & (nd <= np.percentile(nd[ok], 20))
    m = lambda b, z: round(float(a[i[b]][z].mean()), 4)   # noqa: E731
    r = {"ndvi_vegetation": round(float(nd[veg].mean()), 3), "ndvi_sol": round(float(nd[sol].mean()), 3),
         "vegetation_B_G_R_NIR": [m("B", veg), m("G", veg), m("R", veg), m("NIR", veg)],
         "sol_B_G_R_NIR": [m("B", sol), m("G", sol), m("R", sol), m("NIR", sol)]}
    an = []
    if r["ndvi_vegetation"] < 0.3:
        an.append("NDVI de la végétation dense < 0,3")
    if r["vegetation_B_G_R_NIR"][0] > r["vegetation_B_G_R_NIR"][1]:
        an.append("Bleu > Vert sur la végétation")
    if r["ndvi_sol"] < -0.05:
        an.append("PIR < Rouge sur le sol nu (NDVI négatif)")
    r["anomalies"], r["statut"] = an, ("a_confirmer" if an else "plausible")
    return r


def _profil_photo(p: Profil, path: Path):
    from PIL import ExifTags, Image, UnidentifiedImageError
    try:
        im = Image.open(path)
    except (UnidentifiedImageError, OSError) as e:
        raise EntreeIllisible(f"{path.name} : ni raster ni image lisible.") from e
    with im:
        p.format, p.taille_px, p.n_bandes = im.format, list(im.size), len(im.getbands())
        p.dtype, p.radiometrie = "uint8", "uint8"
        if im.mode == "RGB":
            p.roles_bandes, p.source_roles = ["R", "G", "B"], "colorinterp"     # mode PIL explicite
        else:
            p.roles_bandes, p.source_roles = [None] * p.n_bandes, "inconnue"
        ex = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items() if isinstance(v, (str, int, float))}
        sous = {ExifTags.TAGS.get(k, k): v for k, v in ex.get_ifd(0x8769).items() if isinstance(v, (str, int, float))}
        gps = ex.get_ifd(0x8825)
        xmp = im.info.get("xmp") or b""
    xmp = xmp.decode("utf-8", "ignore") if isinstance(xmp, bytes) else str(xmp)
    dji = dict(re.findall(r'drone-dji:(\w+)="([^"]*)"', xmp))
    clean = lambda s: str(s).replace("\x00", "").strip()   # noqa: E731
    p.exif = {k: clean(tags[k]) for k in ("Make", "Model", "Software") if k in tags}
    if gps:
        p.exif["GPS_prise_de_vue"] = "présent"
    for k in ("RelativeAltitude", "GimbalPitchDegree", "FlightYawDegree", "RtkFlag"):
        if k in dji:
            p.exif[k] = dji[k]
    if sous.get("DateTimeOriginal"):
        p.date_acquisition, p.source_date = clean(sous["DateTimeOriginal"]), "exif"
    elif tags.get("DateTime"):
        p.date_fichier = clean(tags["DateTime"])
    cap = " ".join(x for x in (p.exif.get("Make"), p.exif.get("Model")) if x)
    if cap:
        p.capteur, p.source_capteur = cap, "exif"
    modele = p.exif.get("Model", "")
    if "RelativeAltitude" in p.exif and modele in CAMERAS:
        sw, f = CAMERAS[modele]
        p.resolution_native_m = round(sw * abs(float(p.exif["RelativeAltitude"])) / (f * p.taille_px[0]), 4)
        p.source_resolution = "exif_estimation"
    p.georeference = False      # une position GPS de prise de vue n'est pas un géoréférencement des pixels


def profiler(chemin, type_declare: str | None = None, capteur: str | None = None, date: str | None = None,
             bandes: list | None = None) -> Profil:
    """Profil d'un fichier, confronté aux déclarations de l'utilisateur (type, capteur, date, rôles des bandes)."""
    path = Path(chemin)
    if not path.is_file():
        raise EntreeIllisible(f"Fichier introuvable : {chemin}")
    if type_declare is not None and type_declare not in TYPES:
        raise ValueError(f"type déclaré inconnu : {type_declare} (types : {', '.join(TYPES)})")
    p = Profil(chemin=str(path), type_declare=type_declare)
    (_profil_raster if path.suffix.lower() in EXT_RASTER else _profil_photo)(p, path)
    _declarations(p, capteur, date, bandes)
    _detecter_type(p)
    _confronter_type(p)
    if p.date_acquisition is None:
        p.avertissements.append("Date d'acquisition non renseignée (ni métadonnée, ni déclaration)."
                                + (f" La date du fichier ({p.date_fichier}) n'est pas une date d'acquisition." if p.date_fichier else ""))
    if p.capteur is None:
        p.avertissements.append("Capteur non renseigné (ni métadonnée, ni déclaration).")
    return p


def _declarations(p: Profil, capteur, date, bandes):
    if bandes is not None:
        bandes = [str(b).upper() for b in bandes]
        if len(bandes) != p.n_bandes or any(b not in ROLES_VALIDES for b in bandes):
            p.contradictions.append(f"Rôles déclarés {bandes} incompatibles avec {p.n_bandes} bande(s) "
                                    f"(rôles admis : {', '.join(ROLES_VALIDES)}).")
        elif p.source_roles in ("descriptions", "colorinterp") and indices_rgb(p.roles_bandes) is not None \
                and indices_rgb(bandes) != indices_rgb(p.roles_bandes):
            p.contradictions.append(f"Rôles déclarés {bandes} contredits par les métadonnées {p.roles_bandes} ({p.source_roles}).")
        elif p.source_roles not in ("descriptions", "colorinterp") or indices_rgb(p.roles_bandes) is None:
            p.roles_bandes, p.source_roles = bandes, "declaration"
            p.avertissements.append("Rôles des bandes fournis par l'utilisateur (non vérifiables dans le fichier).")
    if capteur:
        if p.capteur and _norm_capteur(p.capteur) != _norm_capteur(capteur):
            p.contradictions.append(f"Capteur déclaré « {capteur} » différent du capteur des métadonnées « {p.capteur} ».")
        elif not p.capteur:
            p.capteur, p.source_capteur = capteur, "declaration"
    if date:
        if p.date_acquisition and str(p.date_acquisition)[:10].replace(":", "-") != str(date)[:10]:
            p.avertissements.append(f"Date déclarée {date} différente de la date des métadonnées {p.date_acquisition} : "
                                    "la date des métadonnées est conservée.")
        elif not p.date_acquisition:
            p.date_acquisition, p.source_date = str(date), "declaration"


# ----------------------------------------------------------------------------------------------- type
def _detecter_type(p: Profil):
    pr = p.preuves
    roles = {r for r in p.roles_bandes if r}
    multi = bool({"NIR", "RE"} & roles) or p.n_bandes > 4
    nom = Path(p.chemin).stem.lower()
    if p.georeference:
        pr.append(f"géoréférencé ({p.crs}), résolution native {p.resolution_native_m} m")
        n, npx = p.couleurs_distinctes_echantillon, p.pixels_echantillon or 0
        if p.dtype == "uint8" and n is not None and npx >= 10000 and n < 5000 and n / npx < 0.02:
            pr.append(f"palette : {n} couleurs distinctes pour {npx} pixels valides échantillonnés")
            if any(t in nom for t in ("dem", "dsm", "dtm", "mnt", "mns", "hillshade", "relief", "carte", "map")):
                pr.append(f"nom de fichier de produit dérivé (« {Path(p.chemin).name} »)")
            p.type_detecte = "rendu_cartographique"
            return
        r = p.resolution_native_m or 99
        if r <= 0.15:
            p.type_detecte = "drone_orthomosaique_multispectrale" if multi else "drone_orthomosaique_rgb"
            pr.append("résolution ≤ 15 cm : drone (ou avion très bas)")
        elif r < 0.3:
            p.type_detecte = "aerien_ou_satellite_tres_fin"
            pr.append("résolution 15-30 cm : drone haut, avion ou satellite 30 cm (déclaration requise)")
        else:
            p.type_detecte = "satellite_multispectrale" if multi else "satellite_rgb"
            pr.append("résolution ≥ 30 cm : satellite (ou orthophoto aérienne dégradée)")
        return
    if p.exif.get("RelativeAltitude") or "dji" in p.exif.get("Make", "").lower():
        p.type_detecte = "drone_image_brute"
        pr.append(f"EXIF/XMP de vol : {p.capteur}, altitude relative {p.exif.get('RelativeAltitude')} m, "
                  f"tangage nacelle {p.exif.get('GimbalPitchDegree')}°")
        return
    p.type_detecte = "photo_non_georeferencee"
    pr.append("ni géoréférence ni métadonnées de vol : arbre ou feuille non distinguables sans modèle de scène")


_COMPATIBLES = {
    "satellite_rgb": {"satellite_rgb", "aerien_ou_satellite_tres_fin"},
    "satellite_multispectrale": {"satellite_multispectrale", "aerien_ou_satellite_tres_fin"},
    "aerien_ou_satellite_tres_fin": {"aerien_ou_satellite_tres_fin"},
    "drone_orthomosaique_rgb": {"drone_orthomosaique_rgb", "aerien_ou_satellite_tres_fin"},
    "drone_orthomosaique_multispectrale": {"drone_orthomosaique_multispectrale", "aerien_ou_satellite_tres_fin"},
    "drone_image_brute": {"drone_image_brute"},
    "photo_sol_arbre": {"photo_non_georeferencee"},
    "photo_feuille_branche": {"photo_non_georeferencee"},
    "photo_non_georeferencee": {"photo_non_georeferencee"},
}


def _confronter_type(p: Profil):
    d = p.type_declare
    if not d:
        p.coherence_declaration, p.type_retenu = "non_declare", p.type_detecte
    elif d == p.type_detecte:
        p.coherence_declaration, p.type_retenu = "confirmee", d
    elif p.type_detecte in _COMPATIBLES.get(d, set()):
        p.coherence_declaration = "non_verifiable" if p.type_detecte == "photo_non_georeferencee" else "compatible"
        p.type_retenu = d
    else:
        p.coherence_declaration, p.type_retenu = "contradictoire", "inconnu"
        p.contradictions.append(f"Type déclaré « {d} » contredit par les métadonnées (détecté : « {p.type_detecte} »).")


# ----------------------------------------------------------------------------------------------- compatibilité
def controles_image(p: Profil) -> dict:
    """Contrat d'entrée du Siamese v2, image par image : ok | a_pretraiter | bloquant (| a_confirmer pour C7)."""
    t = p.type_retenu
    c = {"C0_type": ("bloquant" if t in ("rendu_cartographique", "drone_image_brute", "photo_sol_arbre", "photo_feuille_branche",
                                         "photo_non_georeferencee", "inconnu")
                     else "ok" if t == "satellite_rgb" else "a_pretraiter"),
         "C1_georeference": "ok" if p.georeference and p.crs_projete else ("a_pretraiter" if p.georeference else "bloquant")}
    idx = indices_rgb(p.roles_bandes)
    c["C2_bandes_rgb"] = ("bloquant" if idx is None else
                          "ok" if idx == (1, 2, 3) and p.n_bandes == 3 else "a_pretraiter")
    r = p.resolution_native_m
    c["C3_resolution"] = ("bloquant" if r is None or r > RES_MAX_NATIVE
                          else "ok" if abs(r - RES_CIBLE) <= TOL_DOMAINE else "a_pretraiter")
    c["C4_radiometrie"] = ("ok" if p.radiometrie == "uint8" else
                           "a_pretraiter" if p.radiometrie in ("reflectance_flottante", "entier_16_bits") else "bloquant")
    c["C5_couverture"] = "ok" if (p.part_invalide or 0) < 0.9 else "bloquant"
    c["C6_declarations"] = "bloquant" if p.contradictions else "ok"
    c["C7_plausibilite_spectrale"] = {"plausible": "ok", "a_confirmer": "a_confirmer"}.get(
        p.plausibilite_spectrale.get("statut"), "non_verifiable")
    return c


def _domaine_capteur(p: Profil) -> str:
    if not p.capteur:
        return "inconnu"
    return "ok" if _norm_capteur(p.capteur) == "WORLDVIEW-2" else "hors_domaine"


def controles_paire(a: Profil, b: Profil) -> dict:
    c = {"P1_meme_type": "ok" if a.type_retenu == b.type_retenu else "bloquant"}
    c["P2_meme_capteur"] = ("non_verifiable" if not (a.capteur and b.capteur)
                            else "ok" if _norm_capteur(a.capteur) == _norm_capteur(b.capteur) else "bloquant")
    ra, rb = a.resolution_native_m, b.resolution_native_m
    c["P3_resolutions_proches"] = "ok" if ra and rb and max(ra, rb) / min(ra, rb) <= RAPPORT_RES_MAX else "bloquant"
    c["P4_meme_radiometrie"] = "ok" if a.radiometrie == b.radiometrie else "bloquant"
    da, db = (str(x.date_acquisition)[:10].replace(":", "-") if x.date_acquisition else None for x in (a, b))
    c["P5_ordre_des_dates"] = "non_verifiable" if not (da and db) else ("ok" if da < db else "bloquant")
    return c


_SPECIALISE = {"drone_image_brute": "orthomosaïque (photogrammétrie) préalable, ou futur modèle photo drone",
               "photo_sol_arbre": "futur modèle « photo d'arbre au sol »",
               "photo_feuille_branche": "futur modèle « maladies foliaires »",
               "photo_non_georeferencee": "déclarer le type (photo_sol_arbre ou photo_feuille_branche) ; modèle spécialisé"}


def evaluer(profils: list[Profil]) -> dict:
    """Route d'une demande. 2 images = détection de changement (Siamese v2) ; toute autre cardinalité → modèle requis."""
    ctrl = [controles_image(p) for p in profils]
    paire = controles_paire(*profils) if len(profils) == 2 else {}
    avert = [f"image {i + 1} : {a}" for i, p in enumerate(profils) for a in p.avertissements]
    base = {"controles": ctrl, "paire": paire, "avertissements": avert, "bandes_rgb": [indices_rgb(p.roles_bandes) for p in profils],
            "modele_requis": None, "inference_autorisee": False, "raison_inference": None, "pretraitements": [],
            "mode_entree": MODE_STANDARD}

    def sortie(route, codes, motifs, **k):
        return base | {"route": route, "description_route": ROUTES[route], "codes": codes, "motifs": motifs} | k

    # 1. rejets : contradictions, rendus, illisibilité des bandes
    codes, motifs = [], []
    for i, p in enumerate(profils):
        if p.contradictions:
            codes.append("DECLARATION_CONTREDITE"); motifs += [f"image {i + 1} : {m}" for m in p.contradictions]
        if p.type_detecte == "rendu_cartographique":
            codes.append("RENDU_CARTOGRAPHIQUE"); motifs.append(f"image {i + 1} : {'; '.join(p.preuves[1:])}")
    if codes:
        return sortie(REJECTED, sorted(set(codes)), motifs)
    # 2. types sans modèle validé
    for i, p in enumerate(profils):
        if p.type_retenu in _SPECIALISE:
            return sortie(SPECIALIZED, ["TYPE_SANS_MODELE"], [f"image {i + 1} : type {p.type_retenu}"],
                          modele_requis=_SPECIALISE[p.type_retenu])
    if len(profils) != 2:
        return sortie(SPECIALIZED, ["IMAGE_SEULE"], ["Le Siamese v2 compare deux dates : aucune analyse mono-date validée."],
                      modele_requis="aucun modèle mono-date validé")
    for i, p in enumerate(profils):
        c = ctrl[i]
        if c["C1_georeference"] == "bloquant":
            codes.append("GEOREFERENCE_ABSENTE"); motifs.append(f"image {i + 1} : pas de géoréférence")
        if c["C2_bandes_rgb"] == "bloquant":
            if any(r in ("R", "G", "B") for r in p.roles_bandes) or p.source_roles == "inconnue":
                codes.append("BANDES_NON_IDENTIFIEES")
                motifs.append(f"image {i + 1} : rôles R, G, B non identifiés dans les métadonnées ({p.roles_bandes}) ; "
                              "les déclarer (champ bandes) si l'ordre est connu")
        if c["C4_radiometrie"] == "bloquant":
            codes.append("RADIOMETRIE_INCONNUE"); motifs.append(f"image {i + 1} : radiométrie {p.radiometrie}")
        if c["C5_couverture"] == "bloquant":
            codes.append("COUVERTURE_INSUFFISANTE"); motifs.append(f"image {i + 1} : {p.part_invalide:.0%} de pixels invalides")
    for k, code in (("P1_meme_type", "TYPES_DIFFERENTS"), ("P2_meme_capteur", "CAPTEURS_DIFFERENTS"),
                    ("P3_resolutions_proches", "RESOLUTIONS_INCOMPATIBLES"), ("P4_meme_radiometrie", "RADIOMETRIES_DIFFERENTES"),
                    ("P5_ordre_des_dates", "ORDRE_DES_DATES")):
        if paire[k] == "bloquant":
            codes.append(code); motifs.append(f"paire : {k}")
    if codes:
        return sortie(REJECTED, sorted(set(codes)), motifs)
    # 3. aucun modèle pour ces bandes ou cette résolution
    sans_rgb = [i for i, c in enumerate(ctrl) if c["C2_bandes_rgb"] == "bloquant"]
    trop_grossier = [i for i, c in enumerate(ctrl) if c["C3_resolution"] == "bloquant"]
    if sans_rgb or trop_grossier:
        m = [f"image {i + 1} : pas de bandes R, G, B ({profils[i].roles_bandes})" for i in sans_rgb]
        m += [f"image {i + 1} : résolution native {profils[i].resolution_native_m} m > {RES_MAX_NATIVE} m (pas de sur-échantillonnage)"
              for i in trop_grossier]
        return sortie(SPECIALIZED, (["SANS_BANDES_RGB"] if sans_rgb else []) + (["RESOLUTION_INSUFFISANTE"] if trop_grossier else []),
                      m, modele_requis="aucun modèle validé pour ces bandes ou cette résolution")
    # 4. domaine ou exploratoire
    pretr = [f"image {i + 1} {k}" for i, c in enumerate(ctrl) for k, v in c.items() if v == "a_pretraiter"]
    capteurs = [_domaine_capteur(p) for p in profils]
    spectral = [f"image {i + 1} : bandes à confirmer ({', '.join(p.plausibilite_spectrale.get('anomalies', []))})"
                for i, p in enumerate(profils) if p.plausibilite_spectrale.get("statut") == "a_confirmer"]
    declares = [i for i, p in enumerate(profils) if p.source_roles == "declaration"]
    # Capteur inconnu : IN_DOMAIN seulement en mode de compatibilité historique (extraits exacts de la grille OQDS, appels
    # antérieurs à la phase 2). Pour toute autre image, un capteur inconnu ne prouve pas l'appartenance au domaine.
    inconnus = [i for i, c in enumerate(capteurs) if c == "inconnu"]
    historique = bool(inconnus) and all(profils[i].grille_oqds_historique for i in inconnus)
    if not pretr and not spectral and "hors_domaine" not in capteurs and all(p.type_retenu == "satellite_rgb" for p in profils) \
            and (not inconnus or historique):
        av = list(avert)
        if historique:
            av.append("MODE DE COMPATIBILITÉ HISTORIQUE OQDS : capteur non renseigné, image reconnue comme extrait de la grille "
                      "des rasters d'entraînement OQDS (EPSG:32633, 0,5 m, origine alignée). Capteur NON vérifié ; aucune "
                      "valeur de capteur n'est attribuée.")
        if declares:
            av.append("Ordre des bandes déclaré par l'utilisateur, non vérifiable dans le fichier.")
        return sortie(IN_DOMAIN, [], [], avertissements=av, inference_autorisee=True,
                      raison_inference="contrat d'entrée satisfait sans prétraitement",
                      capteur_verifie=not inconnus, mode_entree=MODE_HISTORIQUE if historique else MODE_STANDARD)
    codes = []
    if "hors_domaine" in capteurs:
        codes.append("CAPTEUR_HORS_DOMAINE")
    if inconnus and not historique:
        codes.append("CAPTEUR_INCONNU")
        pretr = pretr + [f"image {i + 1} capteur non renseigné (hors grille OQDS historique)" for i in inconnus
                         if not profils[i].grille_oqds_historique]
    if pretr:
        codes.append("PRETRAITEMENT_REQUIS")
    if spectral:
        codes.append("BANDES_A_CONFIRMER")
    # Exécutable en phase 1 ? Seulement si le chemin historique s'applique après simple sélection explicite des bandes.
    bloque = []
    for i, p in enumerate(profils):
        if p.radiometrie != "uint8":
            bloque.append(f"image {i + 1} : conversion radiométrique {p.radiometrie} → 8 bits non validée (aucune normalisation arbitraire)")
        if p.type_retenu.startswith("drone_") or p.type_retenu == "aerien_ou_satellite_tres_fin":
            bloque.append(f"image {i + 1} : agrégation spatiale ×{(RES_CIBLE / (p.resolution_native_m or RES_CIBLE)):.0f} "
                          "préparée mais inférence non validée (phase 1)")
        elif ctrl[i]["C3_resolution"] == "a_pretraiter":
            bloque.append(f"image {i + 1} : rééchantillonnage depuis {p.resolution_native_m} m non validé")
        if ctrl[i]["C1_georeference"] == "a_pretraiter":
            bloque.append(f"image {i + 1} : CRS géographique (reprojection non validée)")
    if spectral:
        bloque += spectral
    return sortie(EXPLORATORY, codes, [f"hors domaine de validation : {', '.join(pretr) or 'capteur'}"] + spectral,
                  pretraitements=pretr, inference_autorisee=not bloque,
                  raison_inference="; ".join(bloque) if bloque else
                  "paire 8 bits à 0,5 m : chemin historique applicable après sélection explicite des bandes",
                  capteur_verifie="inconnu" not in capteurs)


# ----------------------------------------------------------------------------------------------- prétraitement préparé
def _valides(bloc, nodata, fond_valeur):
    """Masque des pixels source valides : ni NaN, ni nodata déclaré, ni valeur de remplissage non déclarée."""
    ok = np.isfinite(bloc).all(0)
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        ok &= ~(bloc == nodata).all(0)
    if fond_valeur is not None:
        ok &= ~(bloc == fond_valeur).all(0)
    return ok


def agreger_moyenne(path, profil: Profil, transform, width, height, lignes_par_bloc: int = 16):
    """Agrégation spatiale EXACTE vers une grille plus grossière du MÊME CRS : chaque pixel cible reçoit la moyenne des
    pixels source valides dont le centre tombe dedans (NaN, nodata et remplissage exclus, jamais moyennés avec eux).

    Traitement par bandes de lignes cibles : la mémoire ne dépend pas de la taille de l'orthomosaïque.
    Renvoie (float32 [3, h, w] en unités d'origine, NaN sans donnée ; nombre de pixels source par pixel cible).
    """
    import rasterio
    from rasterio.windows import Window, from_bounds
    idx = indices_rgb(profil.roles_bandes)
    if idx is None:
        raise ValueError("Rôles R, G, B non identifiés : aucune lecture par indice supposé.")
    out = np.full((3, height, width), np.nan, np.float32)
    n_src = np.zeros((height, width), np.int32)
    with rasterio.open(path) as s:
        if not s.crs or s.crs.to_string() != profil.crs:
            raise ValueError("CRS du fichier différent du profil.")
        toutes = list(range(1, s.count + 1))
        nd = s.nodata
        for r0 in range(0, height, lignes_par_bloc):
            r1 = min(height, r0 + lignes_par_bloc)
            gauche, haut = transform * (0, r0)
            droite, bas = transform * (width, r1)
            f = from_bounds(gauche, bas, droite, haut, s.transform)
            c0, l0 = max(0, math.floor(f.col_off)), max(0, math.floor(f.row_off))
            c1, l1 = min(s.width, math.ceil(f.col_off + f.width)), min(s.height, math.ceil(f.row_off + f.height))
            if c1 <= c0 or l1 <= l0:
                continue
            w = Window(c0, l0, c1 - c0, l1 - l0)
            bloc = s.read(toutes, window=w).astype(np.float64)
            ok = _valides(bloc, nd, profil.fond_valeur)
            rr, cc = np.nonzero(ok)
            # centres des pixels source → indices de pixel cible
            xs, ys = s.window_transform(w) * (cc + 0.5, rr + 0.5)
            ci, ri = ~transform * (xs, ys)
            ci, ri = np.floor(ci).astype(np.int64), np.floor(ri).astype(np.int64)
            dedans = (ci >= 0) & (ci < width) & (ri >= r0) & (ri < r1)
            ri, ci, rr, cc = ri[dedans], ci[dedans], rr[dedans], cc[dedans]
            lin = (ri - r0) * width + ci
            taille = (r1 - r0) * width
            cnt = np.bincount(lin, minlength=taille)
            n_src[r0:r1] = cnt.reshape(r1 - r0, width)
            for k, b in enumerate(idx):
                som = np.bincount(lin, weights=bloc[b - 1][rr, cc], minlength=taille)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[k, r0:r1] = np.where(cnt > 0, som / np.maximum(cnt, 1), np.nan).reshape(r1 - r0, width)
    return out, n_src


def grille_reflectance(path, profil: Profil, crs, transform, width, height) -> tuple[np.ndarray, np.ndarray]:
    """Bandes R, G, B choisies par rôle, ramenées sur la grille demandée, en unités d'origine (aucune normalisation).

    - Réduction ≥ ×2 (orthomosaïques drone) : agrégation exacte par moyenne (agreger_moyenne), même CRS exigé.
    - Sinon : WarpedVRT bilinéaire, NaN source ignorés (une valeur de remplissage non déclarée est refusée ici).
    Renvoie (float32 [3, h, w], NaN sans donnée ; masque des pixels valides).
    PRÉPARÉ pour la phase 2 : n'alimente aucun modèle en phase 1.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    idx = indices_rgb(profil.roles_bandes)
    if idx is None:
        raise ValueError("Rôles R, G, B non identifiés : aucune lecture par indice supposé.")
    facteur = abs(transform.a) / (profil.resolution_native_m or abs(transform.a))
    if facteur >= 2:
        if str(crs) != profil.crs and getattr(crs, "to_string", lambda: crs)() != profil.crs:
            raise ValueError("Agrégation drone : la grille cible doit être dans le CRS de l'orthomosaïque (reprojection en phase 2).")
        arr, n = agreger_moyenne(path, profil, transform, width, height)
        return arr, n > 0
    if profil.fond_valeur is not None:
        raise ValueError("Valeur de remplissage non déclarée : rééchantillonnage bilinéaire refusé (contamination des bords).")
    with rasterio.open(path) as s:
        src_nd = s.nodata if s.nodata is not None else (np.nan if s.dtypes[0].startswith("float") else None)
        with WarpedVRT(s, crs=crs, transform=transform, width=width, height=height, resampling=Resampling.bilinear,
                       src_nodata=src_nd, nodata=np.nan, dtype="float32") as v:
            arr = v.read(list(idx)).astype(np.float32)
    masque = np.isfinite(arr).all(0)
    arr[:, ~masque] = np.nan
    return arr, masque
