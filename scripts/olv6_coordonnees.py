"""OLV-6 — Phase 2 : précision des coordonnées des arbres et attribution d'un pixel.

Constat (phase 1) : 65 % des arbres OQDS sont posés à moins de 0,01 px d'un bord de pixel (positions dérivées de la
grille). Le chemin historique attribue le pixel par floor(position + 1e-4 px) : un point exactement sur un bord va au
pixel inférieur-droit. Des coordonnées arrondies (ex. WGS84 à 8 décimales, ≈ 1 mm) déplacent certains points de
l'autre côté du bord : le patch est décalé d'un pixel et le score change.

Correction ISOLÉE, réservée aux nouveaux imports (le chemin de reproduction historique garde 1e-4 px) :
  - la tolérance de bord devient la demi-erreur d'arrondi des coordonnées (en pixels), plus la tolérance historique ;
    elle n'est admise que si elle reste petite (≤ 0,05 px = 2,5 cm à 0,5 m) ; au-delà, la précision est insuffisante ;
  - tout arbre à moins de cette demi-erreur d'un bord est signalé « position_ambigue » : son pixel dépend d'une
    convention, pas d'une mesure.
Aucune coordonnée n'est modifiée ; seule la règle d'attribution du pixel change, et seulement si elle est demandée.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

TOL_BORD_HISTORIQUE = 1e-4      # px : valeur du chemin historique (olv6_inference.load_trees), inchangée
TOL_BORD_MAX = 0.05             # px : au-delà, l'arrondi des coordonnées est trop grossier pour attribuer un pixel
M_PAR_DEGRE_LAT = 110_574.0
M_PAR_DEGRE_LON_EQUATEUR = 111_320.0


class PrecisionInsuffisante(ValueError):
    pass





def _decimales(txt: str) -> int:
    m = re.fullmatch(r"\s*-?\d+(?:\.(\d*))?(?:[eE][-+]?\d+)?\s*", txt)
    if not m:
        raise ValueError(txt)
    if re.search(r"[eE]", txt):          # notation scientifique : précision non lisible simplement
        mant, exp = re.split(r"[eE]", txt.strip())
        d = len(mant.split(".")[1]) if "." in mant else 0
        return max(0, d - int(exp))
    return len(m.group(1) or "")


def decimales_coordonnees(path) -> dict:
    """Nombre de décimales des coordonnées TELLES QU'ÉCRITES dans le fichier (CSV x/y ou lon/lat, GeoJSON).
    C'est la seule trace de l'arrondi subi : une fois lues en double, elle est perdue."""
    p = Path(path)
    txt = p.read_text(encoding="utf-8-sig")
    vals = []
    if p.suffix.lower() == ".csv":
        import csv
        lignes = list(csv.DictReader(txt.splitlines()))
        cols = next(((a, b) for a, b in (("x", "y"), ("lon", "lat"), ("longitude", "latitude"))
                     if lignes and a in lignes[0] and b in lignes[0]), None)
        if cols is None:
            raise ValueError("CSV sans colonnes x/y, lon/lat ou longitude/latitude.")
        vals = [_decimales(l[c]) for l in lignes for c in cols if l[c] not in (None, "")]
    else:
        gj = json.loads(txt)
        # relire le TEXTE des coordonnées (json.loads les a déjà converties en double)
        for m in re.finditer(r'"coordinates"\s*:', txt):
            fin = min([i for i in (txt.find("}", m.end()), txt.find('"', m.end())) if i > 0] or [len(txt)])
            vals += [_decimales(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", txt[m.end():fin])]
        if not vals and gj.get("features"):
            raise ValueError("coordonnées non lisibles dans le GeoJSON")
    if not vals:
        raise ValueError("aucune coordonnée")
    v = np.asarray(vals)
    return {"min": int(v.min()), "median": float(np.median(v)), "max": int(v.max()), "n": int(v.size)}


def quantum_metres(decimales: int, geographique: bool, latitude_deg: float | None = None) -> float:
    """Pas d'arrondi des coordonnées, en mètres (le plus grand des deux axes)."""
    pas = 10.0 ** (-decimales)
    if not geographique:
        return pas
    if latitude_deg is None:
        raise ValueError("latitude requise pour des coordonnées géographiques")
    return pas * max(M_PAR_DEGRE_LAT, M_PAR_DEGRE_LON_EQUATEUR * math.cos(math.radians(latitude_deg)))


def tolerance_bord(quantum_m: float | None, res_m: float = 0.5) -> float:
    """Tolérance d'attribution du pixel (px) pour des coordonnées arrondies au pas `quantum_m`.
    Demi-diagonale de la cellule d'arrondi (erreur maximale après reprojection), plus la tolérance historique."""
    if quantum_m is None:
        return TOL_BORD_HISTORIQUE
    t = 0.5 * math.sqrt(2) * quantum_m / res_m + TOL_BORD_HISTORIQUE
    if t > TOL_BORD_MAX:
        raise PrecisionInsuffisante(f"Coordonnées arrondies à {quantum_m:.3g} m : incertitude {t:.3f} px > {TOL_BORD_MAX} px ; "
                                    "fournir des coordonnées plus précises (projetées au cm, ou WGS84 ≥ 7 décimales).")
    return t


def indices_pixels(cols_f, rows_f, tolerance_px: float = TOL_BORD_HISTORIQUE):
    """Pixel (ligne, colonne) d'un point de coordonnées pixel fractionnaires. Même règle que le chemin historique
    (floor(x + tolérance)), avec une tolérance paramétrable."""
    return (np.floor(np.asarray(rows_f) + tolerance_px).astype(int), np.floor(np.asarray(cols_f) + tolerance_px).astype(int))


def positions_ambigues(cols_f, rows_f, demi_incertitude_px: float):
    """Vrai si le point est à moins de `demi_incertitude_px` d'un bord de pixel (ligne ou colonne)."""
    d = lambda v: np.abs(np.asarray(v) - np.round(v))   # noqa: E731
    return (d(cols_f) < demi_incertitude_px) | (d(rows_f) < demi_incertitude_px)


def precision_depuis_fichier(path, ref_crs) -> dict:
    """Estime le pas d'arrondi (m) d'un fichier d'arbres et la tolérance de bord correspondante sur une grille à 0,5 m."""
    import geopandas as gpd
    d = decimales_coordonnees(path)
    p = Path(path)
    if p.suffix.lower() == ".csv":
        import pandas as pd
        df = pd.read_csv(p)
        geo = not {"x", "y"} <= set(df.columns)
        lat = float(df[[c for c in ("lat", "latitude") if c in df][0]].median()) if geo else None
    else:
        g = gpd.read_file(p)
        geo = g.crs is None or g.crs.is_geographic
        lat = float(g.geometry.y.median()) if geo else None
    q = quantum_metres(d["min"], geo, lat)
    return {"decimales": d, "geographique": geo, "quantum_m": q}
