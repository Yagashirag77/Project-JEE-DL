"""OliveSmart OLV-6 — prototype du « guichet multi-source » : profilage, type d'image, compatibilité, routage.

PROTOTYPE D'ARCHITECTURE. Il n'est branché ni sur FastAPI ni sur Spring Boot. Il ne charge aucun modèle et ne produit
aucune prédiction. Il répond seulement à trois questions sur un fichier :
  1. Qu'est-ce que c'est ? Type détecté à partir de preuves, confronté au type déclaré par l'utilisateur.
  2. Que contient-il ? Bandes et rôles, résolution native, CRS, radiométrie, date, capteur, EXIF.
  3. Quel traitement lui convient ? Siamese CNN v2 dans son domaine, Siamese v2 à titre exploratoire,
     modèle spécialisé nécessaire, ou rejet.

Le contrat d'entrée du Siamese v2 vient du modèle (scripts/olv6_inference.py) : RGB, 0,5 m, patch 32 px,
normalisation OQDS calculée sur des GeoTIFF WorldView-2 8 bits.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------------------------- vocabulaire
TYPES = {
    "satellite_rgb": "Image satellite couleur (3 bandes R, G, B)",
    "satellite_multispectrale": "Image satellite multispectrale (contient au moins R, G, B et souvent PIR)",
    "aerien_ou_satellite_tres_fin": "Raster géoréférencé entre 15 et 30 cm : orthophoto aérienne ou satellite (déclaration requise)",
    "drone_orthomosaique_rgb": "Orthomosaïque drone RGB (géoréférencée, ≤ 15 cm)",
    "drone_orthomosaique_multispectrale": "Orthomosaïque drone multispectrale (géoréférencée, ≤ 15 cm, PIR / RedEdge)",
    "drone_image_brute": "Photo drone individuelle non orthorectifiée (EXIF/XMP de vol)",
    "photo_sol_arbre": "Photographie d'un olivier prise au sol",
    "photo_feuille_branche": "Photographie rapprochée de feuilles ou de branches",
    "photo_non_georeferencee": "Photo sans géoréférencement ni métadonnées de vol (type à déclarer)",
    "rendu_cartographique": "Rendu coloré (MNT, carte, capture) et non une image de réflectance",
    "inconnu": "Type indéterminé",
}
ROUTES = {
    "SIAMESE_V2_DOMAINE": "Siamese CNN v2 dans son domaine de validation (WV-2-like, RGB 8 bits, 0,5 m natif, même capteur)",
    "SIAMESE_V2_EXPLORATOIRE": "Siamese CNN v2 exécutable après prétraitement, mais HORS domaine validé : résultats non validés",
    "MODELE_SPECIALISE_NECESSAIRE": "Aucun modèle validé disponible : l'image est conservée, aucune prédiction n'est produite",
    "REJET": "Entrée invalide ou contradictoire : correction demandée à l'utilisateur",
}
RES_CIBLE, RES_MAX_NATIVE = 0.5, 0.6      # pas de sur-échantillonnage : au-delà de 0,6 m, le Siamese v2 est exclu

# Capteurs d'appareils photo connus : (largeur capteur mm, focale mm), pour estimer le GSD d'une photo drone nadir.
CAMERAS = {"FC6310": (13.2, 8.8), "FC6310R": (13.2, 8.8), "FC6310S": (13.2, 8.8), "FC6360": (4.96, 5.74),
           "FC220": (6.17, 4.73), "FC330": (6.17, 3.61)}

ROLES_REGEX = [("R", r"^(red|rouge|r|b04|band ?4 ?- ?red)$"), ("G", r"^(green|vert|g|b03)$"), ("B", r"^(blue|bleu|b|b02)$"),
               ("NIR", r"^(nir|pir|near.?infrared|b08|nir1)$"), ("RE", r"^(red.?edge|rededge|re|b05)$")]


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
    roles_bandes: list = field(default_factory=list)
    source_roles: str = ""                 # descriptions | colorinterp | hypothese | aucune
    radiometrie: str = ""                  # 8 bits affichage | 16 bits | reflectance float | ...
    plage_valeurs_p2_p98: list = field(default_factory=list)
    part_nodata: float | None = None
    couleurs_distinctes_echantillon: int | None = None
    exif: dict = field(default_factory=dict)
    date: str | None = None
    capteur: str | None = None
    type_detecte: str = "inconnu"
    preuves: list = field(default_factory=list)
    type_declare: str | None = None
    coherence_declaration: str = "non_declare"   # confirmee | compatible | contradictoire | non_verifiable | non_declare
    type_retenu: str = "inconnu"
    plausibilite_spectrale: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- 1-2. profilage
def _roles(descs, colorinterp, n):
    roles = []
    for d in descs:
        d = (d or "").strip().lower()
        roles.append(next((r for r, rx in ROLES_REGEX if d and re.match(rx, d)), None))
    if any(roles):
        return roles, "descriptions"
    ci = [c.lower() for c in colorinterp]
    m = {"red": "R", "green": "G", "blue": "B"}
    if {"red", "green", "blue"} <= set(ci):
        return [m.get(c) for c in ci], "colorinterp"
    if n == 3:
        return ["R?", "G?", "B?"], "hypothese"       # ordre supposé : à confirmer par l'utilisateur
    return [None] * n, "aucune"


def _profil_raster(p: Profil, path: Path):
    import rasterio
    with rasterio.open(path) as s:
        p.format, p.taille_px, p.n_bandes, p.dtype = s.driver, [s.width, s.height], s.count, s.dtypes[0]
        p.nodata = None if s.nodata is None else str(s.nodata)
        p.georeference = s.crs is not None and not s.transform.is_identity
        if p.georeference:
            p.crs = s.crs.to_string()
            p.crs_projete = bool(s.crs.is_projected)
            if s.crs.is_projected:
                p.resolution_native_m = round(float(max(abs(s.res[0]), abs(s.res[1]))) * float(s.crs.linear_units_factor[1]), 4)
            else:                           # degrés → mètres à la latitude du centre
                lat = (s.bounds.top + s.bounds.bottom) / 2
                p.resolution_native_m = round(max(s.res[0] * 111320 * math.cos(math.radians(lat)), s.res[1] * 110540), 4)
        p.roles_bandes, p.source_roles = _roles(s.descriptions, [c.name for c in s.colorinterp], s.count)
        tags = {**s.tags(), **{k: v for k, v in s.tags(ns="IMAGE_STRUCTURE").items()}}
        p.date = tags.get("TIFFTAG_DATETIME") or tags.get("ACQUISITION_DATE")
        p.capteur = tags.get("SENSOR") or tags.get("TIFFTAG_IMAGEDESCRIPTION")
        h, w = min(s.height, 1024), min(s.width, 1024)
        a = s.read(out_shape=(s.count, h, w)).astype(np.float64)
    vide = ~np.isfinite(a).all(0) | (a == 0).all(0)
    if p.nodata not in (None, "nan"):
        vide |= (a == float(p.nodata)).all(0)
    p.part_nodata = round(float(vide.mean()), 3)
    v = a[:, ~vide]
    if v.size:
        p.plage_valeurs_p2_p98 = [round(float(x), 4) for x in np.percentile(v, [2, 98])]
        if p.n_bandes >= 3:
            px = v[:3].T.astype(np.int64) if p.dtype == "uint8" else None
            if px is not None:
                p.couleurs_distinctes_echantillon = int(len(np.unique(px[:, 0] * 65536 + px[:, 1] * 256 + px[:, 2])))
    p.plausibilite_spectrale = _plausibilite(a, ~vide, p.roles_bandes)
    hi = p.plage_valeurs_p2_p98[1] if p.plage_valeurs_p2_p98 else None
    if p.dtype == "uint8":
        p.radiometrie = "8 bits (produit d'affichage)"
    elif p.dtype in ("uint16", "int16"):
        p.radiometrie = "16 bits (comptes numériques ou réflectance ×10 000)"
    elif p.dtype.startswith("float"):
        p.radiometrie = "réflectance flottante (0-1)" if hi is not None and hi <= 1.5 else "flottant (unité inconnue)"


def _plausibilite(a, ok, roles):
    """Contrôle physique des rôles de bandes (avertissement, jamais une correction automatique).
    Sur la végétation dense (NDVI dans le décile supérieur), on attend NDVI > 0,3 et Vert ≥ Bleu ; sur le sol nu,
    PIR ≥ Rouge. Un échec signale un étiquetage de bandes ou une calibration à faire confirmer par le fournisseur."""
    if not {"R", "G", "B", "NIR"} <= set(roles):
        return {"statut": "non_verifiable", "raison": "PIR absent : pas de contrôle spectral automatique"}
    i = {r: roles.index(r) for r in ("R", "G", "B", "NIR")}
    ok = ok & (a > 0.005).all(0)
    if ok.sum() < 1000:
        return {"statut": "non_verifiable", "raison": "trop peu de pixels valides"}
    nd = (a[i["NIR"]] - a[i["R"]]) / (a[i["NIR"]] + a[i["R"]] + 1e-9)
    veg, sol = ok & (nd >= np.percentile(nd[ok], 90)), ok & (nd <= np.percentile(nd[ok], 20))
    m = lambda b, z: round(float(a[i[b]][z].mean()), 4)
    r = {"ndvi_vegetation": round(float(nd[veg].mean()), 3), "ndvi_sol": round(float(nd[sol].mean()), 3),
         "vegetation_B_G_R_NIR": [m("B", veg), m("G", veg), m("R", veg), m("NIR", veg)],
         "sol_B_G_R_NIR": [m("B", sol), m("G", sol), m("R", sol), m("NIR", sol)]}
    anomalies = []
    if r["ndvi_vegetation"] < 0.3:
        anomalies.append("NDVI de la végétation dense < 0,3")
    if r["vegetation_B_G_R_NIR"][0] > r["vegetation_B_G_R_NIR"][1]:
        anomalies.append("Bleu > Vert sur la végétation")
    if r["ndvi_sol"] < -0.05:
        anomalies.append("PIR < Rouge sur le sol nu (NDVI négatif)")
    r["anomalies"] = anomalies
    r["statut"] = "a_confirmer" if anomalies else "plausible"
    return r


def _profil_photo(p: Profil, path: Path):
    from PIL import ExifTags, Image
    with Image.open(path) as im:
        p.format, p.taille_px, p.n_bandes, p.dtype = im.format, list(im.size), len(im.getbands()), "uint8"
        p.radiometrie = "8 bits (photo)"
        p.roles_bandes, p.source_roles = (["R", "G", "B"], "mode PIL RGB") if im.mode == "RGB" else ([None] * p.n_bandes, "aucune")
        ex = im.getexif()
        tags = {ExifTags.TAGS.get(k, k): v for k, v in ex.items() if k not in (37500, 40092, 40094, 0x9c9c, 0x9c9e)}
        gps = {ExifTags.GPSTAGS.get(k, k): v for k, v in ex.get_ifd(0x8825).items()} if 0x8825 in ex else {}
        xmp = im.info.get("xmp") or b""
    xmp = xmp.decode("utf-8", "ignore") if isinstance(xmp, bytes) else str(xmp)
    dji = dict(re.findall(r'drone-dji:(\w+)="([^"]*)"', xmp))
    clean = lambda s: str(s).replace("\x00", "").strip()
    p.exif = {k: clean(tags[k]) for k in ("Make", "Model", "DateTime", "Software") if k in tags}
    if gps:
        p.exif["GPS"] = "présent"
    for k in ("RelativeAltitude", "GimbalPitchDegree", "FlightYawDegree", "RtkFlag", "GpsLatitude", "GpsLongtitude"):
        if k in dji:
            p.exif[k] = dji[k]
    p.date = p.exif.get("DateTime")
    p.capteur = " ".join(x for x in (p.exif.get("Make"), p.exif.get("Model")) if x) or None
    p.georeference = False                     # une position GPS de prise de vue n'est pas un géoréférencement de pixels
    modele = p.exif.get("Model", "")
    if "RelativeAltitude" in p.exif and modele in CAMERAS:
        sw, f = CAMERAS[modele]
        h = abs(float(p.exif["RelativeAltitude"]))
        p.resolution_native_m = round(sw * h / (f * p.taille_px[0]), 4)    # GSD nadir estimé, terrain plat


def profiler(chemin, type_declare: str | None = None, capteur_declare: str | None = None,
             date_declaree: str | None = None) -> Profil:
    path = Path(chemin)
    p = Profil(chemin=str(path), type_declare=type_declare)
    if path.suffix.lower() in (".tif", ".tiff", ".vrt", ".img", ".jp2"):
        _profil_raster(p, path)
    else:
        _profil_photo(p, path)
    if capteur_declare and not p.capteur:          # métadonnée absente du fichier : la déclaration est tracée comme telle
        p.capteur = capteur_declare
        p.preuves.append(f"capteur déclaré (absent des métadonnées) : {capteur_declare}")
    if date_declaree and not p.date:
        p.date = date_declaree
        p.preuves.append(f"date déclarée (absente des métadonnées) : {date_declaree}")
    _detecter_type(p)
    _confronter_declaration(p)
    return p


# ----------------------------------------------------------------------------------------------- 1. détection du type
def _detecter_type(p: Profil):
    pr = p.preuves = list(p.preuves)
    roles = {r for r in p.roles_bandes if r}
    a_rgb = {"R", "G", "B"} <= roles
    multi = bool({"NIR", "RE"} & roles) or p.n_bandes > 4
    nom = Path(p.chemin).stem.lower()
    if p.georeference:
        pr.append(f"géoréférencé ({p.crs}), résolution native {p.resolution_native_m} m")
        if p.dtype == "uint8" and p.couleurs_distinctes_echantillon is not None and p.couleurs_distinctes_echantillon < 5000:   # OQDS : > 100 000 couleurs sur le même échantillon
            pr.append(f"seulement {p.couleurs_distinctes_echantillon} couleurs distinctes sur l'échantillon (palette)")
            if any(t in nom for t in ("dem", "dsm", "mnt", "hillshade", "carte", "map")):
                pr.append(f"nom de fichier évocateur d'un produit dérivé (« {Path(p.chemin).name} »)")
            p.type_detecte = "rendu_cartographique"
            return
        r = p.resolution_native_m or 99
        if r <= 0.15:
            p.type_detecte = "drone_orthomosaique_multispectrale" if multi else "drone_orthomosaique_rgb"
            pr.append("résolution ≤ 15 cm : hors de portée des satellites civils, donc drone (ou avion très bas)")
        elif r < 0.3:
            p.type_detecte = "aerien_ou_satellite_tres_fin"
            pr.append("résolution 15-30 cm : drone haut, avion ou satellite 30 cm rééchantillonné (déclaration requise)")
        else:
            p.type_detecte = "satellite_multispectrale" if multi else "satellite_rgb"
            pr.append("résolution ≥ 30 cm : satellite (ou orthophoto aérienne dégradée)")
        if multi:
            pr.append(f"bandes {p.roles_bandes} ({p.source_roles})")
        return
    if p.exif.get("RelativeAltitude") or "dji" in p.exif.get("Make", "").lower():
        p.type_detecte = "drone_image_brute"
        pr.append(f"EXIF/XMP de vol : {p.exif.get('Make', '')} {p.exif.get('Model', '')}, altitude relative {p.exif.get('RelativeAltitude')} m, "
                  f"tangage nacelle {p.exif.get('GimbalPitchDegree')}°")
        if p.resolution_native_m:
            pr.append(f"GSD nadir estimé {p.resolution_native_m * 100:.2f} cm (non orthorectifiée)")
        return
    p.type_detecte = "photo_non_georeferencee"
    pr.append("aucune géoréférence ni métadonnée de vol : arbre entier ou feuille non distinguables sans modèle de scène")


COMPATIBLES = {   # déclaration → types détectés qui la confirment
    "satellite_rgb": {"satellite_rgb", "aerien_ou_satellite_tres_fin"},
    "satellite_multispectrale": {"satellite_multispectrale", "aerien_ou_satellite_tres_fin"},
    "drone_orthomosaique_rgb": {"drone_orthomosaique_rgb", "aerien_ou_satellite_tres_fin"},
    "drone_orthomosaique_multispectrale": {"drone_orthomosaique_multispectrale"},
    "drone_image_brute": {"drone_image_brute"},
    "photo_sol_arbre": {"photo_non_georeferencee"},
    "photo_feuille_branche": {"photo_non_georeferencee"},
}


def _confronter_declaration(p: Profil):
    d = p.type_declare
    if not d:
        p.coherence_declaration = "non_declare"
        p.type_retenu = p.type_detecte
        return
    if d == p.type_detecte:
        p.coherence_declaration, p.type_retenu = "confirmee", d
    elif p.type_detecte in COMPATIBLES.get(d, set()):
        # la déclaration précise ce que les métadonnées ne peuvent pas trancher (arbre vs feuille, aérien vs satellite)
        p.coherence_declaration, p.type_retenu = ("non_verifiable" if p.type_detecte == "photo_non_georeferencee" else "compatible"), d
    else:
        p.coherence_declaration, p.type_retenu = "contradictoire", "inconnu"
        p.preuves.append(f"CONTRADICTION : déclaré « {d} », détecté « {p.type_detecte} »")


# ----------------------------------------------------------------------------------------------- 4. compatibilité
def verifier_siamese_v2(p: Profil) -> dict:
    """Contrôles du contrat d'entrée du Siamese v2 sur UNE image. Chaque contrôle : ok | a_pretraiter | bloquant."""
    c = {}
    t = p.type_retenu
    c["C0_type"] = ("bloquant" if t in ("rendu_cartographique", "drone_image_brute", "photo_sol_arbre", "photo_feuille_branche",
                                        "photo_non_georeferencee", "inconnu")
                    else "ok" if t.startswith("satellite") else "a_pretraiter")
    c["C1_georeference"] = "ok" if p.georeference and p.crs_projete else ("a_pretraiter" if p.georeference else "bloquant")
    roles = p.roles_bandes
    if all(r in roles for r in ("R", "G", "B")):
        c["C2_bandes_rgb"] = "ok" if roles[:3] == ["R", "G", "B"] else "a_pretraiter"   # réordonnancement explicite
    elif p.source_roles == "hypothese":
        c["C2_bandes_rgb"] = "a_pretraiter"       # ordre supposé R,G,B : à confirmer
    else:
        c["C2_bandes_rgb"] = "bloquant"
    r = p.resolution_native_m
    c["C3_resolution"] = ("bloquant" if r is None or r > RES_MAX_NATIVE
                          else "ok" if abs(r - RES_CIBLE) <= 0.05 else "a_pretraiter")   # < 0,45 m : agrégation par moyenne
    c["C4_radiometrie"] = "ok" if p.dtype == "uint8" else ("a_pretraiter" if p.radiometrie.startswith(("réflectance", "16 bits")) else "bloquant")
    c["C5_couverture"] = "ok" if (p.part_nodata or 0) < 0.9 else "bloquant"
    c["C6_declaration"] = "bloquant" if p.coherence_declaration == "contradictoire" else "ok"
    c["C7_plausibilite_spectrale"] = {"plausible": "ok", "a_confirmer": "a_confirmer"}.get(p.plausibilite_spectrale.get("statut"), "non_verifiable")
    return c


def verifier_paire(a: Profil, b: Profil) -> dict:
    """Contrôles propres à une paire avant / après. Le Siamese v2 a été validé avec un seul capteur aux deux dates."""
    c = {}
    c["P1_meme_type"] = "ok" if a.type_retenu == b.type_retenu else "bloquant"
    if a.capteur and b.capteur:
        c["P2_meme_capteur"] = "ok" if a.capteur == b.capteur else "bloquant"
    else:
        c["P2_meme_capteur"] = "non_verifiable"
    ra, rb = a.resolution_native_m or 0, b.resolution_native_m or 0
    c["P3_resolutions_proches"] = "ok" if ra and rb and max(ra, rb) / min(ra, rb) <= 1.25 else "bloquant"
    c["P4_meme_radiometrie"] = "ok" if a.radiometrie == b.radiometrie else "bloquant"
    c["P5_dates_connues"] = "ok" if a.date and b.date and a.date < b.date else "non_verifiable"
    return c


DOMAINE_SIAMESE = "WorldView-2 RGB 8 bits, 0,5 m natif (OQDS, Pouilles)"


def router(profils: list[Profil]) -> dict:
    """Décision de routage d'une demande (1 image = analyse mono-date ; 2 images = détection de changement)."""
    ctrl = [verifier_siamese_v2(p) for p in profils]
    paire = verifier_paire(*profils) if len(profils) == 2 else {}
    motifs = []
    types = {p.type_retenu for p in profils}
    if any(p.coherence_declaration == "contradictoire" for p in profils):
        return {"route": "REJET", "motifs": ["déclaration contradictoire avec les métadonnées"], "controles": ctrl, "paire": paire}
    if "rendu_cartographique" in types:
        return {"route": "REJET", "motifs": ["rendu cartographique, pas une image de réflectance"], "controles": ctrl, "paire": paire}
    specialise = {"drone_image_brute": "photogrammétrie (orthomosaïque) préalable, ou modèle photo drone",
                  "photo_sol_arbre": "futur modèle « photo d'arbre au sol » (état visuel de l'arbre)",
                  "photo_feuille_branche": "futur modèle « maladies foliaires »",
                  "photo_non_georeferencee": "déclarer s'il s'agit d'un arbre ou d'une feuille ; modèle spécialisé",
                  "inconnu": "type à préciser"}
    for p in profils:
        if p.type_retenu in specialise:
            return {"route": "MODELE_SPECIALISE_NECESSAIRE", "modele_requis": specialise[p.type_retenu],
                    "motifs": [f"{Path(p.chemin).name} : type {p.type_retenu}"], "controles": ctrl, "paire": paire}
    if len(profils) != 2:
        return {"route": "MODELE_SPECIALISE_NECESSAIRE", "modele_requis": "le Siamese v2 compare deux dates ; aucune analyse mono-date validée",
                "motifs": ["une seule image fournie"], "controles": ctrl, "paire": paire}
    for i, c in enumerate(ctrl):
        motifs += [f"image {i + 1} {k} : {v}" for k, v in c.items() if v == "bloquant"]
    motifs += [f"paire {k} : {v}" for k, v in paire.items() if v == "bloquant"]
    if motifs:
        # résolution trop grossière ou bandes introuvables : aucun modèle actuel ; changement de capteur : paire refusée
        return {"route": "MODELE_SPECIALISE_NECESSAIRE" if any("C3" in m or "C2" in m for m in motifs) else "REJET",
                "modele_requis": "aucun modèle validé pour cette résolution / ces bandes" if any("C3" in m for m in motifs) else None,
                "motifs": motifs, "controles": ctrl, "paire": paire}
    a_pretraiter = [f"image {i + 1} {k}" for i, c in enumerate(ctrl) for k, v in c.items() if v == "a_pretraiter"]
    dans_domaine = (not a_pretraiter and all(p.type_retenu == "satellite_rgb" for p in profils)
                    and paire.get("P2_meme_capteur") == "ok"
                    and (profils[0].capteur or "").upper().replace("-", "").startswith(("WV2", "WORLDVIEW2", "WV02")))
    avert = [f"image {i + 1} : bandes à confirmer ({', '.join(p.plausibilite_spectrale.get('anomalies', []))})"
             for i, p in enumerate(profils) if p.plausibilite_spectrale.get("statut") == "a_confirmer"]
    return {"route": "SIAMESE_V2_DOMAINE" if dans_domaine and not avert else "SIAMESE_V2_EXPLORATOIRE",
            "pretraitements": a_pretraiter, "avertissements": avert,
            "motifs": ([] if dans_domaine else [f"hors domaine de validation ({DOMAINE_SIAMESE}) : "
                                                 + (", ".join(a_pretraiter) or "capteur non confirmé WorldView-2")]),
            "controles": ctrl, "paire": paire}


def en_dict(p: Profil) -> dict:
    return asdict(p)
