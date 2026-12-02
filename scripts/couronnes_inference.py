"""OliveSmart — détection de couronnes d'olivier (YOLO11n ONNX) : cœur UNIQUE partagé par l'API FastAPI et la CLI.

    python scripts/couronnes_inference.py IMAGE [--sortie DOSSIER] [--gsd-cm 1.7] [--chevauchement 320]

Contrat (outputs/detection_couronnes/fiche_modele.md, export_onnx/export.json) :
  * tâche : LOCALISATION de couronnes, une classe. Aucun diagnostic de santé, de maladie ou de disparition.
  * prétraitement identique à l'évaluation : tuiles de 912 × 608 px à la résolution native (≈ 1,66 cm/px), letterbox
    Ultralytics vers 640 × 640 (cv2.INTER_LINEAR, remplissage 114, centré), RGB / 255, NCHW float32 ;
  * sortie [1, 5, 8400] (cx, cy, w, h, score) ; NMS IoU 0,6, ≤ 100 détections par tuile (comme lors de l'évaluation) ;
  * seuil de décision 0,39451 (F1 maximal sur la Validation, fixé avant la lecture du Test).
Grandes images : tuiles chevauchantes (320 px par défaut), lecture fenêtrée des GeoTIFF, fusion inter-tuiles
(voir fusionner()). Performances connues : un seul vol drone marocain (OliveTreeCrownsDb, avril 2021) ; AUCUNE
performance n'est connue pour d'autres vergers, capteurs ou orthomosaïques (ex. OLEA-PRED).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOSSIER_MODELE = ROOT / "outputs" / "detection_couronnes" / "export_onnx"
ONNX = DOSSIER_MODELE / "couronnes_yolo11n.onnx"
EXPORT_JSON = DOSSIER_MODELE / "export.json"

# ---- contrat d'inférence (valeurs de l'évaluation ; ne pas modifier sans nouvelle évaluation)
TUILE_L, TUILE_H = 912, 608          # tuile 6×6 d'OliveTreeCrownsDb
ENTREE = 640                          # côté de l'entrée ONNX
PAD = 114
IOU_NMS = 0.6
MAX_DET_TUILE = 100
CONF_MIN = 0.001                      # filtre avant NMS (identique à la prédiction d'évaluation)
GSD_REFERENCE_CM = 1.66               # vol d'entraînement (altitude relative EXIF ≈ 61 m)
GSD_VALIDE_CM = (1.50, 1.85)          # ±10 % : conditions effectivement évaluées
GSD_COUVERT_CM = (1.30, 2.30)         # couvert par l'augmentation d'échelle ±30 % de l'entraînement, NON validé
FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG", ".tif": "TIFF", ".tiff": "TIFF"}
COTE_MIN = 256

# ---- limites mémoire et temps (variables d'environnement)
MAX_MPX_NON_TUILE = float(os.environ.get("OLIVESMART_COURONNES_MAX_MPX", "150"))         # JPEG/PNG : image entière en mémoire
MAX_MPX_GEOTIFF = float(os.environ.get("OLIVESMART_COURONNES_MAX_MPX_GEOTIFF", "1500"))  # GeoTIFF : lecture fenêtrée
MAX_TUILES = int(os.environ.get("OLIVESMART_COURONNES_MAX_TUILES", "20000"))
CHEVAUCHEMENT_DEFAUT = int(os.environ.get("OLIVESMART_COURONNES_CHEVAUCHEMENT", "320"))
APERCU_COTE = 1600

AVERTISSEMENT = ("Détection de couronnes d'olivier (localisation uniquement). Ce n'est pas un diagnostic de santé ni de maladie. "
                 "Performances mesurées sur un seul vol drone marocain (OliveTreeCrownsDb, avril 2021, ≈ 1,7 cm/px) : "
                 "non validées sur d'autres vergers, capteurs, saisons ou orthomosaïques.")
LICENCE = ("Poids dérivés d'Ultralytics YOLO11 (AGPL-3.0) : toute exposition à des utilisateurs externes impose la publication du "
           "code sous AGPL-3.0 ou une licence commerciale Ultralytics. Données d'entraînement : OliveTreeCrownsDb (CC BY 4.0).")


class ImageIncompatible(ValueError):
    """Image refusée par le contrôle d'entrée : aucune prédiction n'est produite."""

    def __init__(self, code: str, message: str, profil: dict | None = None):
        super().__init__(message)
        self.code, self.profil = code, profil


class LimiteDepassee(ImageIncompatible):
    pass


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# =============================================================================================== modèle
@dataclass
class ModeleCouronnes:
    session: object
    seuil: float
    info: dict = field(default_factory=dict)

    @property
    def nom_entree(self):
        return self.session.get_inputs()[0].name


def charger_modele(threads: int = 4, onnx_path: Path = ONNX, export_json: Path = EXPORT_JSON) -> ModeleCouronnes:
    """Charge l'ONNX et vérifie qu'il est EXACTEMENT celui évalué (sha256 de export.json) ; seuil lu dans export.json."""
    import onnxruntime as ort
    exp = json.loads(Path(export_json).read_text(encoding="utf-8"))
    empreinte = sha256(onnx_path)
    if empreinte != exp["sha256"]:
        raise RuntimeError(f"ONNX différent du modèle évalué (sha256 {empreinte[:12]}… ≠ {exp['sha256'][:12]}…)")
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    entree = sess.get_inputs()[0]
    sortie = sess.get_outputs()[0]
    if list(entree.shape) != [1, 3, ENTREE, ENTREE] or list(sortie.shape) != [1, 5, 8400]:
        raise RuntimeError(f"Interface ONNX inattendue : {entree.shape} → {sortie.shape}")
    info = {"nom": "couronnes_yolo11n", "architecture": "YOLO11n (Ultralytics 8.4.219), affiné sur OliveTreeCrownsDb 6×6",
            "onnx": str(Path(onnx_path).relative_to(ROOT)).replace("\\", "/"), "onnx_sha256": empreinte,
            "seuil_score": float(exp["seuil_score_valide"]), "regle_seuil": "F1 maximal (IoU ≥ 0,5) sur la Validation",
            "entree": {"nom": entree.name, "forme": [1, 3, ENTREE, ENTREE], "format": "RGB float32 / 255, letterbox centré, remplissage 114"},
            "sortie": {"nom": sortie.name, "forme": [1, 5, 8400], "format": "cx, cy, w, h, score (pixels de l'entrée 640)"},
            "tuile_px": [TUILE_L, TUILE_H], "nms_iou": IOU_NMS, "max_detections_par_tuile": MAX_DET_TUILE,
            "gsd_reference_cm": GSD_REFERENCE_CM, "gsd_valide_cm": list(GSD_VALIDE_CM), "gsd_couvert_cm": list(GSD_COUVERT_CM),
            "formats": sorted(set(FORMATS.values())), "chevauchement_defaut_px": CHEVAUCHEMENT_DEFAUT,
            "performances_test": {"jeu": "OliveTreeCrownsDb, tuiles 6×6, bande Test géographique (233 tuiles, 679 couronnes)",
                                  "map50": 0.839, "map50_95": 0.545, "precision": 0.908, "rappel": 0.753, "f1": 0.823,
                                  "remarque": "un seul vol drone marocain ; pas une validation sur les vergers du Maroc"},
            "concordance_pytorch": exp.get("controle_equivalence_pt_onnx", {}).get("validation_complete"),
            "fiche_modele": "outputs/detection_couronnes/fiche_modele.md", "licence": LICENCE, "avertissement": AVERTISSEMENT}
    return ModeleCouronnes(sess, float(exp["seuil_score_valide"]), info)


# =============================================================================================== lecture et profil
def _gsd_exif_drone(path: Path) -> tuple[float | None, dict]:
    """GSD (cm/px) d'une photo drone au nadir : altitude relative XMP DJI × 36 mm / (focale équivalente 35 mm × largeur).
    Renvoie (None, détails) si une information manque : rien n'est supposé."""
    from PIL import Image
    d = {}
    with Image.open(path) as im:
        ex = im.getexif()
        sub = ex.get_ifd(0x8769)
        d["appareil"] = (str(ex.get(0x0110) or "").replace("\x00", "").strip() or None)
        d["date_prise_de_vue"] = sub.get(0x9003)
        f35 = sub.get(0xA405)
        largeur = im.size[0]
    with open(path, "rb") as f:
        tete = f.read(400_000)
    m = re.search(rb'RelativeAltitude="([+-]?[0-9.]+)"', tete)
    alt = float(m.group(1)) if m else None
    t = re.search(rb'GimbalPitchDegree="([+-]?[0-9.]+)"', tete)
    d.update({"altitude_relative_m": alt, "focale_35mm": f35, "tangage_nacelle_deg": float(t.group(1)) if t else None})
    if alt and f35:
        return round(alt * 36.0 / (float(f35) * largeur) * 100, 3), d
    return None, d


class Source:
    """Accès uniforme aux pixels (RGB uint8, H × W × 3) : JPEG/PNG en mémoire (décodage OpenCV, comme Ultralytics),
    GeoTIFF par fenêtres (rasterio)."""

    def __init__(self, path: Path, profil: dict):
        self.path, self.profil = path, profil
        self.W, self.H = profil["largeur_px"], profil["hauteur_px"]
        self._arr, self._ds = None, None
        if profil["format"] == "TIFF":
            import rasterio
            self._ds = rasterio.open(path)
            self._bandes = profil["bandes_rgb"]
            self._alpha = profil.get("bande_alpha")
        else:
            import cv2
            buf = np.fromfile(str(path), dtype=np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ImageIncompatible("FICHIER_ILLISIBLE", "Décodage impossible de l'image.", profil)
            self._arr = bgr[..., ::-1]           # RGB

    def lire(self, x0, y0, w, h):
        """Renvoie (rgb uint8 h×w×3, part de pixels valides)."""
        if self._arr is not None:
            return self._arr[y0:y0 + h, x0:x0 + w], 1.0
        from rasterio.windows import Window
        win = Window(x0, y0, w, h)
        a = self._ds.read(self._bandes, window=win)
        valide = None
        if self._alpha:
            valide = self._ds.read(self._alpha, window=win) > 0
        elif self._ds.nodata is not None:
            valide = ~np.all(a == self._ds.nodata, axis=0)
        rgb = np.ascontiguousarray(np.moveaxis(a, 0, -1))
        return rgb, (1.0 if valide is None else float(valide.mean()))

    def apercu(self, cote=APERCU_COTE):
        f = min(1.0, cote / max(self.W, self.H))
        w, h = max(1, round(self.W * f)), max(1, round(self.H * f))
        if self._arr is not None:
            import cv2
            return cv2.resize(np.ascontiguousarray(self._arr), (w, h), interpolation=cv2.INTER_AREA), f
        from rasterio.enums import Resampling
        a = self._ds.read(self._bandes, out_shape=(3, h, w), resampling=Resampling.average)
        return np.ascontiguousarray(np.moveaxis(a, 0, -1)), f

    def fermer(self):
        if self._ds is not None:
            self._ds.close()


def profiler(path, gsd_cm_declaree: float | None = None) -> dict:
    """Contrôle d'entrée : format, bandes, radiométrie, dimensions, géoréférencement, échelle. Lève ImageIncompatible
    (avec le profil) si l'image ne peut pas être traitée ; sinon renvoie le profil et le statut de compatibilité :
      DOMAINE_VALIDE           : échelle connue dans ±10 % de 1,66 cm/px (conditions évaluées) ;
      HORS_DOMAINE_VALIDE      : échelle connue dans 1,3–2,3 cm/px (vue par augmentation, NON validée) ;
      ECHELLE_NON_VERIFIEE     : échelle inconnue (pas d'EXIF drone ni de géoréférencement métrique) et non déclarée.
    """
    path = Path(path)
    ext = path.suffix.lower()
    p = {"fichier": path.name, "taille_octets": path.stat().st_size if path.exists() else None, "format": FORMATS.get(ext),
         "codes": [], "avertissements": []}
    if p["format"] is None:
        raise ImageIncompatible("FORMAT_NON_SUPPORTE", f"Extension {ext or '(aucune)'} non acceptée ; formats : JPEG, PNG, TIFF/GeoTIFF.", p)
    if p["format"] == "TIFF":
        _profil_tiff(path, p)
    else:
        _profil_raster_simple(path, p)
    W, H = p["largeur_px"], p["hauteur_px"]
    if min(W, H) < COTE_MIN:
        raise ImageIncompatible("IMAGE_TROP_PETITE", f"Image de {W} × {H} px : au moins {COTE_MIN} px de côté sont requis.", p)
    mpx = W * H / 1e6
    lim = MAX_MPX_GEOTIFF if p["format"] == "TIFF" else MAX_MPX_NON_TUILE
    if mpx > lim:
        raise LimiteDepassee("IMAGE_TROP_GRANDE", f"Image de {mpx:.0f} Mpx : limite de {lim:.0f} Mpx pour le format {p['format']}"
                             + (" (convertir en GeoTIFF tuilé pour une lecture fenêtrée)." if p["format"] != "TIFF" else "."), p)
    # ---- échelle
    if gsd_cm_declaree is not None:
        if not (0.1 <= gsd_cm_declaree <= 100):
            raise ImageIncompatible("ECHELLE_ILLISIBLE", f"Résolution déclarée invraisemblable : {gsd_cm_declaree} cm/px.", p)
        if p.get("gsd_cm") is not None and abs(p["gsd_cm"] - gsd_cm_declaree) / p["gsd_cm"] > 0.15:
            raise ImageIncompatible("DECLARATION_CONTREDITE", f"Résolution déclarée {gsd_cm_declaree} cm/px ≠ résolution lue "
                                    f"{p['gsd_cm']} cm/px ({p['source_gsd']}).", p)
        if p.get("gsd_cm") is None:
            p["gsd_cm"], p["source_gsd"] = float(gsd_cm_declaree), "declaree"
    g = p.get("gsd_cm")
    if g is None:
        p["statut_compatibilite"] = "ECHELLE_NON_VERIFIEE"
        p["avertissements"].append("Résolution au sol inconnue : la compatibilité d'échelle avec le modèle (≈ 1,7 cm/px) n'est pas "
                                   "vérifiée. Déclarer gsd_cm si elle est connue.")
    elif GSD_VALIDE_CM[0] <= g <= GSD_VALIDE_CM[1]:
        p["statut_compatibilite"] = "DOMAINE_VALIDE"
    elif GSD_COUVERT_CM[0] <= g <= GSD_COUVERT_CM[1]:
        p["statut_compatibilite"] = "HORS_DOMAINE_VALIDE"
        p["avertissements"].append(f"Résolution {g} cm/px hors des conditions évaluées ({GSD_VALIDE_CM[0]}–{GSD_VALIDE_CM[1]} cm/px) : "
                                   "résultats NON validés.")
    else:
        raise ImageIncompatible("ECHELLE_INCOMPATIBLE", f"Résolution {g} cm/px ({p['source_gsd']}) hors de la plage d'utilisation "
                                f"{GSD_COUVERT_CM[0]}–{GSD_COUVERT_CM[1]} cm/px : le modèle n'a pas vu de couronnes à cette échelle "
                                "(aucun rééchantillonnage n'est appliqué).", p)
    if p.get("tangage_nacelle_deg") is not None and abs(p["tangage_nacelle_deg"] + 90) > 10:
        raise ImageIncompatible("VUE_NON_NADIRALE", f"Nacelle inclinée à {p['tangage_nacelle_deg']}° : le modèle est appris sur des "
                                "vues au nadir (−90°).", p)
    return p


def _profil_raster_simple(path: Path, p: dict):
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            p.update(largeur_px=im.size[0], hauteur_px=im.size[1], mode=im.mode)
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        raise ImageIncompatible("FICHIER_ILLISIBLE", f"Image illisible : {type(e).__name__}.", p)
    if p["mode"] not in ("RGB", "RGBA"):
        code = "RADIOMETRIE_INCOMPATIBLE" if p["mode"] in ("I;16", "I", "F") else "BANDES_INCOMPATIBLES"
        raise ImageIncompatible(code, f"Mode {p['mode']} : une image couleur RGB 8 bits est requise.", p)
    if p["mode"] == "RGBA":
        p["avertissements"].append("Canal alpha ignoré (image JPEG/PNG).")
    p.update(bandes="RGB", dtype="uint8", georeference=False, crs=None)
    if p["format"] == "JPEG":
        gsd, d = _gsd_exif_drone(path)
        p.update(d)
        if gsd is not None:
            p["gsd_cm"], p["source_gsd"] = gsd, "exif_drone (altitude relative XMP, focale 35 mm)"


def _profil_tiff(path: Path, p: dict):
    import rasterio
    from rasterio.enums import ColorInterp
    try:
        ds = rasterio.open(path)
    except Exception as e:  # noqa: BLE001
        raise ImageIncompatible("FICHIER_ILLISIBLE", f"TIFF illisible : {type(e).__name__}.", p)
    with ds:
        p.update(largeur_px=ds.width, hauteur_px=ds.height, n_bandes=ds.count, dtype=ds.dtypes[0],
                 crs=ds.crs.to_string() if ds.crs else None, nodata=ds.nodata,
                 interpretation=[c.name for c in ds.colorinterp], descriptions=list(ds.descriptions))
        if ds.dtypes[0] != "uint8":
            raise ImageIncompatible("RADIOMETRIE_INCOMPATIBLE", f"Valeurs {ds.dtypes[0]} : le modèle attend du RGB 8 bits (photos "
                                    "JPEG). Les réflectances ou rasters 16 bits ne sont pas convertis (aucune conversion validée).", p)
        ci = list(ds.colorinterp)
        if {ColorInterp.red, ColorInterp.green, ColorInterp.blue} <= set(ci):     # rôles lus dans le fichier, jamais l'ordre seul
            p["bandes_rgb"] = [ci.index(ColorInterp.red) + 1, ci.index(ColorInterp.green) + 1, ci.index(ColorInterp.blue) + 1]
        else:
            raise ImageIncompatible("BANDES_INCOMPATIBLES", f"{ds.count} bande(s), interprétation {p['interpretation']} : trois bandes "
                                    "rouge, vert, bleu déclarées sont requises (l'ordre seul ne suffit pas).", p)
        if ColorInterp.alpha in ci:
            p["bande_alpha"] = ci.index(ColorInterp.alpha) + 1
        p["georeference"] = ds.crs is not None and not ds.transform.is_identity
        if p["georeference"]:
            rx, ry = abs(ds.transform.a), abs(ds.transform.e)
            if ds.crs.is_projected:
                u = ds.crs.linear_units_factor[1] if ds.crs.linear_units_factor else 1.0
                p["gsd_cm"] = round(float(np.sqrt(rx * ry)) * u * 100, 3)
            else:                                                       # degrés → mètres au centre de l'image
                lat = (ds.bounds.top + ds.bounds.bottom) / 2
                p["gsd_cm"] = round(float(np.sqrt(rx * 111_320 * math.cos(math.radians(lat)) * ry * 110_540)) * 100, 3)
            p["source_gsd"] = "geotiff (transformation et CRS)"
            p["bornes"] = list(ds.bounds)
    p["bandes"] = "RGB"


# =============================================================================================== tuiles
def grille_tuiles(W: int, H: int, chevauchement: int, tw: int = TUILE_L, th: int = TUILE_H) -> list[tuple[int, int, int, int]]:
    """Tuiles (x0, y0, w, h) de tw × th couvrant l'image, avec au moins `chevauchement` px de recouvrement ; la dernière
    tuile de chaque ligne/colonne est alignée sur le bord (jamais de remplissage hors image). Image plus petite qu'une
    tuile dans une dimension : une seule tuile de la taille de l'image dans cette dimension."""
    if chevauchement < 0 or chevauchement >= min(tw, th):
        raise ValueError(f"chevauchement doit être dans [0, {min(tw, th) - 1}]")

    def axe(n, t):
        if n <= t:
            return [(0, n)]
        pas = t - chevauchement
        k = math.ceil((n - t) / pas) + 1
        starts = sorted({min(round(i * (n - t) / (k - 1)), n - t) for i in range(k)})
        return [(s, t) for s in starts]
    return [(x, y, w, h) for (y, h) in axe(H, th) for (x, w) in axe(W, tw)]


def pretraiter(rgb: np.ndarray):
    """Letterbox Ultralytics (auto=False, center=True, INTER_LINEAR, 114) → tenseur [1, 3, 640, 640] float32."""
    import cv2
    h, w = rgb.shape[:2]
    r = min(ENTREE / h, ENTREE / w)
    nw, nh = max(round(w * r), 1), max(round(h * r), 1)
    dw, dh = (ENTREE - nw) / 2, (ENTREE - nh) / 2
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    im = rgb if (w, h) == (nw, nh) else cv2.resize(np.ascontiguousarray(rgb), (nw, nh), interpolation=cv2.INTER_LINEAR)
    im = cv2.copyMakeBorder(np.ascontiguousarray(im), top, bottom, left, right, cv2.BORDER_CONSTANT, value=(PAD, PAD, PAD))
    x = np.ascontiguousarray(im.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, (h, w)


def iou_matrice(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9), inter, aa, ab


def nms(boites, scores, seuil_iou):
    """NMS glouton (sémantique torchvision.ops.nms : suppression si IoU > seuil)."""
    ordre = np.argsort(-scores, kind="stable")
    garde = []
    while len(ordre):
        i = ordre[0]
        garde.append(i)
        if len(ordre) == 1:
            break
        m, _, _, _ = iou_matrice(boites[i:i + 1], boites[ordre[1:]])
        ordre = ordre[1:][m[0] <= seuil_iou]
    return np.array(garde, dtype=int)


def postraiter(sortie: np.ndarray, forme_tuile):
    """Sortie ONNX [1, 5, 8400] → (boîtes xyxy en px de la tuile, scores), comme ultralytics non_max_suppression + scale_boxes."""
    p = sortie[0].T                                       # 8400 × 5
    p = p[p[:, 4] > CONF_MIN]
    if not len(p):
        return np.zeros((0, 4)), np.zeros(0)
    b = np.c_[p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 0] + p[:, 2] / 2, p[:, 1] + p[:, 3] / 2]
    s = p[:, 4]
    k = nms(b, s, IOU_NMS)[:MAX_DET_TUILE]
    b, s = b[k], s[k]
    h, w = forme_tuile
    gain = min(ENTREE / h, ENTREE / w)                       # ultralytics.utils.ops.scale_boxes (8.4.219) : gain par axe
    nh, nw = max(round(h * gain), 1), max(round(w * gain), 1)   # sur les côtés arrondis du letterbox
    gx, gy = nw / w, nh / h
    padx, pady = round((ENTREE - nw) / 2 - 0.1), round((ENTREE - nh) / 2 - 0.1)
    b = (b - [padx, pady, padx, pady]) / [gx, gy, gx, gy]
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, w); b[:, [1, 3]] = b[:, [1, 3]].clip(0, h)
    return b.astype(np.float64), s.astype(np.float64)


def detecter_tuile(modele: ModeleCouronnes, rgb: np.ndarray):
    x, forme = pretraiter(rgb)
    sortie = modele.session.run(None, {modele.nom_entree: x})[0]
    return postraiter(sortie, forme)


def fusionner(boites, scores, tuiles_id, tronquees, seuil_iou=0.5, seuil_ios=0.6):
    """Fusion inter-tuiles : les détections d'une même tuile sont déjà passées par la NMS du modèle ; entre tuiles
    DIFFÉRENTES, une détection est supprimée si elle recouvre une détection déjà retenue (IoU ≥ 0,5, ou intersection
    ≥ 60 % de la plus petite des deux : couronne coupée par un bord de tuile, revue entière dans la tuile voisine).
    Dans une MÊME tuile, seuls deux fragments coupés par un bord intérieur et emboîtés (intersection ≥ 60 % du plus
    petit) sont réunis ; les détections entières d'une même tuile restent régies par la NMS du modèle (comme à l'évaluation).
    Priorité : détections non coupées par un bord intérieur de tuile, puis score décroissant."""
    if not len(boites):
        return np.zeros(0, dtype=int)
    ordre = np.lexsort((-scores, tronquees.astype(int)))
    garde = []
    for i in ordre:
        if garde:
            g = np.array(garde)
            m, inter, ai, ag = iou_matrice(boites[i:i + 1], boites[g])
            ios = inter[0] / np.maximum(np.minimum(ai[0], ag), 1e-9)
            autre = tuiles_id[g] != tuiles_id[i]
            fragments = (tuiles_id[g] == tuiles_id[i]) & tronquees[g] & tronquees[i]
            if (autre & ((m[0] >= seuil_iou) | (ios >= seuil_ios))).any() or (fragments & (ios >= seuil_ios)).any():
                continue
        garde.append(i)
    return np.array(sorted(garde), dtype=int)


# =============================================================================================== détection
def detecter(modele: ModeleCouronnes, path, chevauchement: int = CHEVAUCHEMENT_DEFAUT, gsd_cm_declaree: float | None = None,
             progression=None, profil: dict | None = None) -> dict:
    t0 = time.perf_counter()
    path = Path(path)
    p = profil or profiler(path, gsd_cm_declaree)
    tuiles = grille_tuiles(p["largeur_px"], p["hauteur_px"], chevauchement)
    if len(tuiles) > MAX_TUILES:
        raise LimiteDepassee("IMAGE_TROP_GRANDE", f"{len(tuiles)} tuiles nécessaires : limite de {MAX_TUILES}.", p)
    src = Source(path, p)
    W, H = src.W, src.H
    B, S, T, TR = [], [], [], []
    vides = 0
    try:
        for k, (x0, y0, w, h) in enumerate(tuiles):
            rgb, part_valide = src.lire(x0, y0, w, h)
            if part_valide < 0.05:                       # tuile (quasi) entièrement hors données : non analysée
                vides += 1
                continue
            b, s = detecter_tuile(modele, rgb)
            if len(b):
                bord = 2.0                               # bords INTÉRIEURS de la tuile (pas ceux de l'image)
                tr = np.zeros(len(b), bool)
                if x0 > 0: tr |= b[:, 0] <= bord
                if y0 > 0: tr |= b[:, 1] <= bord
                if x0 + w < W: tr |= b[:, 2] >= w - bord
                if y0 + h < H: tr |= b[:, 3] >= h - bord
                B.append(b + [x0, y0, x0, y0]); S.append(s); T.append(np.full(len(b), k)); TR.append(tr)
            if progression and (k % 25 == 0 or k == len(tuiles) - 1):
                progression(f"tuile {k + 1}/{len(tuiles)}")
        boites = np.concatenate(B) if B else np.zeros((0, 4)); scores = np.concatenate(S) if S else np.zeros(0)
        tid = np.concatenate(T) if T else np.zeros(0, int); tronq = np.concatenate(TR) if TR else np.zeros(0, bool)
        brutes = len(boites)
        k = scores >= modele.seuil                       # seuil de décision AVANT la fusion inter-tuiles
        boites, scores, tid, tronq = boites[k], scores[k], tid[k], tronq[k]
        g = fusionner(boites, scores, tid, tronq)
        boites, scores, tronq = boites[g], scores[g], tronq[g]
        apercu, facteur = src.apercu()
    finally:
        src.fermer()
    dets = _decrire(boites, scores, tronq, p, path)
    res = {"modele": {"nom": modele.info["nom"], "onnx_sha256": modele.info["onnx_sha256"]}, "seuil_score": modele.seuil,
           "image": {k: p.get(k) for k in ("fichier", "format", "largeur_px", "hauteur_px", "gsd_cm", "source_gsd", "crs",
                                           "georeference", "appareil", "date_prise_de_vue", "altitude_relative_m")},
           "statut_compatibilite": p["statut_compatibilite"], "avertissements": p["avertissements"],
           "tuiles": {"nombre": len(tuiles), "taille_px": [TUILE_L, TUILE_H], "chevauchement_px": chevauchement,
                      "non_analysees_hors_donnees": vides},
           "nb_detections_brutes_toutes_tuiles": int(brutes), "nb_couronnes": len(dets),
           "confiance": ({"moyenne": round(float(scores.mean()), 4), "mediane": round(float(np.median(scores)), 4),
                          "min": round(float(scores.min()), 4), "max": round(float(scores.max()), 4)} if len(dets) else None),
           "apercu": {"facteur": facteur, "largeur_px": int(apercu.shape[1]), "hauteur_px": int(apercu.shape[0])},
           "duree_s": round(time.perf_counter() - t0, 2), "avertissement": AVERTISSEMENT, "couronnes": dets}
    if p["statut_compatibilite"] != "DOMAINE_VALIDE":
        res["message"] = "Résultats NON validés : " + " ".join(p["avertissements"])
    else:
        res["message"] = "Image dans les conditions évaluées (≈ 1,7 cm/px). Les détections restent à vérifier visuellement."
    return res | {"_apercu": apercu}


def _decrire(boites, scores, tronq, p, path):
    out = []
    geo = None
    if p.get("georeference"):
        import rasterio
        from rasterio.warp import transform as reproj
        with rasterio.open(path) as ds:
            tr, crs = ds.transform, ds.crs
        cx = (boites[:, 0] + boites[:, 2]) / 2; cy = (boites[:, 1] + boites[:, 3]) / 2
        X, Y = tr * (cx, cy)
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        if len(X):
            lon, lat = reproj(crs, "EPSG:4326", X.tolist(), Y.tolist())
            coins = []
            for (x1, y1, x2, y2) in boites:
                xs, ys = zip(*[tr * c for c in ((x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1))])
                coins.append(reproj(crs, "EPSG:4326", list(xs), list(ys)))
            geo = (X, Y, lon, lat, coins, crs.to_string())
    g = p.get("gsd_cm")
    for i, (b, s) in enumerate(zip(boites, scores)):
        d = {"id": i + 1, "x1": round(float(b[0]), 1), "y1": round(float(b[1]), 1), "x2": round(float(b[2]), 1), "y2": round(float(b[3]), 1),
             "score": round(float(s), 4), "coupee_bord_tuile": bool(tronq[i]),
             "diametre_m": round(float((b[2] - b[0] + b[3] - b[1]) / 2 * g / 100), 2) if g else None}
        if geo:
            d.update(x_crs=round(float(geo[0][i]), 3), y_crs=round(float(geo[1][i]), 3), lon=round(float(geo[2][i]), 8),
                     lat=round(float(geo[3][i]), 8), contour_wgs84=[[round(a, 8), round(c, 8)] for a, c in zip(*geo[4][i])])
        out.append(d)
    return out


def ecrire_sorties(res: dict, dossier) -> dict:
    """resultats.json, couronnes.csv, couronnes.geojson (si géoréférencée) et apercu.jpg."""
    import csv
    import cv2
    d = Path(dossier); d.mkdir(parents=True, exist_ok=True)
    apercu = res.pop("_apercu", None)
    if apercu is not None:
        cv2.imwrite(str(d / "apercu.jpg"), np.ascontiguousarray(apercu[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (d / "resultats.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    cols = ["id", "x1", "y1", "x2", "y2", "score", "coupee_bord_tuile", "diametre_m", "x_crs", "y_crs", "lon", "lat"]
    with open(d / "couronnes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", delimiter=";")
        w.writeheader(); w.writerows(res["couronnes"])
    if res["image"].get("georeference"):
        fc = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {k: c[k] for k in ("id", "score", "diametre_m", "coupee_bord_tuile")},
             "geometry": {"type": "Polygon", "coordinates": [c["contour_wgs84"]]}} for c in res["couronnes"]]}
        (d / "couronnes.geojson").write_text(json.dumps(fc), encoding="utf-8")
    return res


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image"); ap.add_argument("--sortie", default=None)
    ap.add_argument("--gsd-cm", type=float, default=None); ap.add_argument("--chevauchement", type=int, default=CHEVAUCHEMENT_DEFAUT)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    m = charger_modele(a.threads)
    try:
        res = detecter(m, a.image, a.chevauchement, a.gsd_cm, progression=lambda s: print(s, flush=True))
    except ImageIncompatible as e:
        print(json.dumps({"code": e.code, "message": str(e), "profil": e.profil}, ensure_ascii=False, indent=1, default=str))
        return 2
    sortie = Path(a.sortie or Path(a.image).with_suffix("")).resolve()
    ecrire_sorties(res, sortie)
    print(json.dumps({k: v for k, v in res.items() if k != "couronnes"}, ensure_ascii=False, indent=1, default=str))
    print("sorties :", sortie)
    return 0


if __name__ == "__main__":
    sys.exit(main())
