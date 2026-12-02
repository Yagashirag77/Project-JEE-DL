"""OLV-6 — cœur de l'inférence du Siamese CNN v2 (implémentation unique).

Utilisé par :
  - scripts/inferer_nouvelle_zone.py (ligne de commande) ;
  - services/inference_api (FastAPI) ;
  - scripts/recalage.py (fonctions gray / windows / phase_shift).
Le choix des bandes R, G, B s'appuie sur scripts/olv6_multisource.py (rôles lus dans les métadonnées).
Ne pas dupliquer cette logique ailleurs : toute modification doit être vérifiée contre la référence
(scores du test OQDS retrouvés à 1e-7 près).

Modèle : ensemble de 5 Siamese v2 exportés en ONNX (équivalents au checkpoint
outputs/runs/improved_v1/models/siamese_ensemble_best.pt), patches RGB 32×32 à 0,5 m, normalisation OQDS lue dans
le checkpoint, score = moyenne des 5 sigmoïdes, seuil et garde-fous lus dans garde_fous_resume.json.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "runs" / "improved_v1"
ONNX_DIR = RUN / "experiments" / "onnx"
CALIB = RUN / "experiments" / "fiche" / "garde_fous_resume.json"
CKPT = RUN / "models" / "siamese_ensemble_best.pt"
RES, PATCH, BLOCK_M, REG_WIN, PEAK_MIN = 0.5, 32, 250.0, 512, 0.08
N_MODELS = 5
SEUIL_ATTENDU = 0.718514   # garde-fou de cohérence : le seuil ne doit pas changer
NOTE_G4 = ("G4 suppose un taux de disparition proche d'OQDS (2,3 %) ; une zone réellement plus touchée "
           "est suspendue à tort : consulter decision_hors_G4 et vérifier un échantillon.")


class ErreurDonnees(ValueError):
    """Données d'entrée invalides (CRS, emprise, format) : erreur de l'utilisateur, pas du service."""


# --------------------------------------------------------------------------- utilitaires d'image
def gray(rgb):
    return (0.299 * rgb[..., 0, :, :] + 0.587 * rgb[..., 1, :, :] + 0.114 * rgb[..., 2, :, :]).astype(np.float32)


def windows(rgb, rows, cols, size, dr=None, dc=None):
    h, w = rgb.shape[1:]
    half = size // 2
    off = np.arange(-half, half)
    dr = np.zeros(len(rows), int) if dr is None else dr
    dc = np.zeros(len(rows), int) if dc is None else dc
    out = np.empty((len(rows), 3, size, size), np.uint8)
    for lo in range(0, len(rows), 4096):
        sl = slice(lo, lo + 4096)
        r = np.clip((rows[sl] + dr[sl])[:, None, None] + off[None, :, None], 0, h - 1)
        c = np.clip((cols[sl] + dc[sl])[:, None, None] + off[None, None, :], 0, w - 1)
        out[sl] = rgb[:, r, c].transpose(1, 0, 2, 3)
    return out


def phase_shift(a, b):
    """Décalage (dy, dx) à appliquer à la position de b (date finale) pour la superposer à a (date initiale)."""
    han = np.outer(np.hanning(a.shape[-1]), np.hanning(a.shape[-1])).astype(np.float32)
    A = np.fft.fft2((a - a.mean((1, 2), keepdims=True)) * han)
    B = np.fft.fft2((b - b.mean((1, 2), keepdims=True)) * han)
    R = A * np.conj(B); R /= np.abs(R) + 1e-9
    c = np.fft.ifft2(R).real
    n = c.shape[-1]
    flat = c.reshape(len(c), -1).argmax(1)
    py, px = np.unravel_index(flat, (n, n))

    def sub(p, axis):
        i = np.arange(len(c))
        if axis == 0:
            l, m, r = c[i, (p - 1) % n, px], c[i, p, px], c[i, (p + 1) % n, px]
        else:
            l, m, r = c[i, py, (p - 1) % n], c[i, py, p], c[i, py, (p + 1) % n]
        den = l - 2 * m + r
        return np.where(np.abs(den) > 1e-9, 0.5 * (l - r) / den, 0.0)
    dy = py + sub(py, 0); dx = px + sub(px, 1)
    dy = np.where(dy > n / 2, dy - n, dy); dx = np.where(dx > n / 2, dx - n, dx)
    peak = c.reshape(len(c), -1).max(1)
    return -dy, -dx, peak


# --------------------------------------------------------------------------- lecture des données
def read_aligned(path, ref, win, bandes=(1, 2, 3)):
    """Lit les bandes `bandes` (indices GDAL de R, G, B, choisis par bandes_rgb) de `path` sur la grille `ref`
    (CRS, transform, taille, 0,5 m), dans la fenêtre `win` (lignes, colonnes) qui couvre les arbres.

    Seuls les rasters 8 bits sont acceptés : le modèle a été entraîné sur des produits WorldView-2 8 bits et aucune
    conversion d'une réflectance ou de comptes 16 bits vers 8 bits n'a été validée. L'ancien étirement 2-98 % par
    bande et par date (plancher de dénominateur à 1, NaN non masqués) est supprimé (phase 1 multi-source)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window
    (r0, r1), (c0, c1) = win
    with rasterio.open(path) as src:
        if len(bandes) != 3 or max(bandes) > src.count or min(bandes) < 1:
            raise ErreurDonnees(f"{Path(path).name} : bandes {list(bandes)} demandées, {src.count} présente(s).")
        if src.dtypes[0] != "uint8":
            raise ErreurDonnees(f"{Path(path).name} : type {src.dtypes[0]} ; le Siamese v2 n'accepte que des rasters 8 bits "
                                "(aucune conversion radiométrique validée).")
        with WarpedVRT(src, crs=ref["crs"], transform=ref["transform"], width=ref["width"],
                       height=ref["height"], resampling=Resampling.bilinear) as vrt:
            arr = vrt.read(list(bandes), window=Window(c0, r0, c1 - c0, r1 - r0))
    return arr


def bandes_rgb(path, declarees=None):
    """Indices GDAL (1-based) des bandes R, G, B : déclarés explicitement, sinon lus dans les métadonnées du fichier
    (descriptions ou interprétation couleur). Jamais supposés d'après la position des bandes."""
    if declarees is not None:
        b = tuple(int(x) for x in declarees)
        if len(b) != 3:
            raise ErreurDonnees(f"{Path(path).name} : 3 indices de bandes (R, G, B) attendus, reçu {list(declarees)}.")
        return b
    from olv6_multisource import bandes_rgb_fichier
    b = bandes_rgb_fichier(path)
    if b is None:
        raise ErreurDonnees(f"{Path(path).name} : rôles des bandes R, G, B absents des métadonnées (descriptions ou "
                            "interprétation couleur) ; préciser l'ordre des bandes.")
    return b


def reference_grid(path):
    import rasterio
    from rasterio.transform import Affine
    with rasterio.open(path) as src:
        if src.crs is None or not src.crs.is_projected:
            raise ErreurDonnees("Le raster « avant » doit être dans un CRS projeté en mètres (par ex. UTM).")
        b = src.bounds
        w, h = int(np.ceil((b.right - b.left) / RES)), int(np.ceil((b.top - b.bottom) / RES))
        return {"crs": src.crs, "transform": Affine(RES, 0, b.left, 0, -RES, b.top), "width": w, "height": h,
                "res_origine": src.res}


def load_trees(path, crs_csv, ref, tolerance_bord_px: float = 1e-4):
    """tolerance_bord_px : 1e-4 = règle historique (chemin de reproduction). Une autre valeur n'est passée que par la
    correction de précision des nouveaux imports (scripts/olv6_coordonnees.py) ; elle ajoute la colonne position_ambigue."""
    import geopandas as gpd
    p = Path(path)
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p)
        if not {"x", "y"} <= set(df.columns):
            raise ErreurDonnees("Le CSV d'arbres doit contenir les colonnes x et y.")
        g = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.x, df.y), crs=crs_csv)
    else:
        g = gpd.read_file(p)
    if g.crs is None:
        raise ErreurDonnees("Le fichier d'arbres n'a pas de CRS ; préciser crs_csv ou corriger le fichier.")
    g = g.to_crs(ref["crs"])
    g["geometry"] = g.geometry.centroid
    if "tree_id" not in g:
        g["tree_id"] = np.arange(len(g))
    inv = ~ref["transform"]
    cols, rows = inv * (g.geometry.x.to_numpy(), g.geometry.y.to_numpy())
    g["row"], g["col"] = np.floor(rows + tolerance_bord_px).astype(int), np.floor(cols + tolerance_bord_px).astype(int)  # tolérance : points posés sur un bord de pixel
    if tolerance_bord_px != 1e-4:
        d = lambda v: np.abs(v - np.round(v))  # noqa: E731
        g["position_ambigue"] = (d(cols) < tolerance_bord_px - 1e-4) | (d(rows) < tolerance_bord_px - 1e-4)
    inside = (g.row >= PATCH // 2) & (g.col >= PATCH // 2) & (g.row < ref["height"] - PATCH // 2) & (g.col < ref["width"] - PATCH // 2)
    return g[inside].reset_index(drop=True), int((~inside).sum())


# --------------------------------------------------------------------------- modèle
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Modele:
    sessions: list
    mean: np.ndarray
    std: np.ndarray
    calib: dict
    info: dict = field(default_factory=dict)

    @property
    def seuil(self) -> float:
        return float(self.calib["seuil"])


def charger_modele(threads: int = 8) -> Modele:
    """Charge les 5 modèles ONNX, la normalisation (checkpoint) et la calibration des garde-fous."""
    import onnxruntime as ort
    import torch
    manquants = [str(p) for p in [CKPT, CALIB, *(ONNX_DIR / f"siamese_v2_seed{k}.onnx" for k in range(N_MODELS))] if not p.exists()]
    if manquants:
        raise FileNotFoundError("Fichiers du modèle introuvables : " + ", ".join(manquants))
    cal = json.loads(CALIB.read_text(encoding="utf-8"))
    ck = torch.load(CKPT, weights_only=False, map_location="cpu")
    if abs(float(cal["seuil"]) - float(ck["thresholds"]["f1_opt"])) > 1e-9 or abs(float(cal["seuil"]) - SEUIL_ATTENDU) > 1e-6:
        raise RuntimeError("Seuil incohérent entre le checkpoint et la calibration des garde-fous.")
    mean = ck["rgb_mean"].reshape(1, 3, 1, 1).astype(np.float32)
    std = ck["rgb_std"].reshape(1, 3, 1, 1).astype(np.float32)
    so = ort.SessionOptions(); so.intra_op_num_threads = threads
    sessions = [ort.InferenceSession(str(ONNX_DIR / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"])
                for k in range(N_MODELS)]
    info = {
        "nom": "Siamese CNN v2 (ensemble de 5 graines)",
        "cible": "disparition apparente d'une couronne d'olivier entre deux dates (pas un diagnostic sanitaire)",
        "checkpoint": str(CKPT.relative_to(ROOT)).replace("\\", "/"), "checkpoint_sha256": _sha256(CKPT),
        "onnx": [{"fichier": f"siamese_v2_seed{k}.onnx", "sha256": _sha256(ONNX_DIR / f"siamese_v2_seed{k}.onnx")}
                 for k in range(N_MODELS)],
        "config": ck["config"], "patch_px": PATCH, "resolution_m": RES,
        "normalisation": {"mean": ck["rgb_mean"].tolist(), "std": ck["rgb_std"].tolist(), "source": "entraînement OQDS"},
        "seuil": float(cal["seuil"]), "bande_incertitude_G3": cal["G3_bande"],
        "garde_fous": {"G1_noir_max": cal["G1_noir_max"], "G2_dlum_bloc": cal["G2_dlum_bloc"],
                       "G4_taux_alerte_lot": cal["G4_taux_alerte_lot"],
                       "G5": {"fenetre_px": REG_WIN, "pic_min": PEAK_MIN, "decalage_max_px": 1.0}},
        "calibration": str(CALIB.relative_to(ROOT)).replace("\\", "/"),
        "domaine_entrainement": "OQDS, WorldView-2 RGB 0,5 m, Pouilles (Italie), 2019→2021",
    }
    return Modele(sessions, mean, std, cal, info)


def scorer(modele: Modele, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """Score moyen des 5 modèles pour des patches uint8 (n, 3, 32, 32)."""
    sc = []
    for lo in range(0, len(p0), 2048):
        u = ((p0[lo:lo + 2048].astype(np.float32) / 255 - modele.mean) / modele.std).astype(np.float32)
        v = ((p1[lo:lo + 2048].astype(np.float32) / 255 - modele.mean) / modele.std).astype(np.float32)
        sc.append(np.mean([1 / (1 + np.exp(-s.run(None, {"patch_2019": u, "patch_2021": v})[0])) for s in modele.sessions], 0))
    return np.concatenate(sc) if sc else np.empty(0, np.float32)


# --------------------------------------------------------------------------- analyse complète
def analyser(modele: Modele, avant, apres, arbres, crs_csv=None, corriger_recalage=False,
             progression: Callable[[str], None] | None = None, bandes_avant=None, bandes_apres=None,
             tolerance_bord_px: float | None = None):
    """Retourne (arbres : GeoDataFrame dans le CRS de l'image avant, resume : dict).

    bandes_avant / bandes_apres : indices GDAL (R, G, B) explicites ; par défaut lus dans les métadonnées des fichiers.
    tolerance_bord_px : None = règle historique (1e-4 px) ; sinon correction de précision des coordonnées (phase 2)."""
    log = progression or (lambda m: None)
    for p, nom in ((avant, "image avant"), (apres, "image après"), (arbres, "fichier d'arbres")):
        if not Path(p).exists():
            raise ErreurDonnees(f"{nom} introuvable : {p}")
    cal, thr = modele.calib, modele.seuil
    band_hi = cal["G3_bande"][1]

    b0, b1 = bandes_rgb(avant, bandes_avant), bandes_rgb(apres, bandes_apres)
    log("lecture des arbres")
    ref = reference_grid(avant)
    trees, outside = (load_trees(arbres, crs_csv, ref) if tolerance_bord_px is None
                      else load_trees(arbres, crs_csv, ref, tolerance_bord_px))
    if trees.empty:
        raise ErreurDonnees("Aucun arbre dans l'emprise des rasters.")
    m = REG_WIN // 2 + 8
    win = ((max(0, trees.row.min() - m), min(ref["height"], trees.row.max() + m)),
           (max(0, trees["col"].min() - m), min(ref["width"], trees["col"].max() + m)))
    log("lecture des images")
    r0 = read_aligned(avant, ref, win, b0); r1 = read_aligned(apres, ref, win, b1)
    rr, cc = trees.row.to_numpy() - win[0][0], trees["col"].to_numpy() - win[1][0]
    x, y = trees.geometry.x.to_numpy(), trees.geometry.y.to_numpy()
    if tolerance_bord_px is None:          # règle historique
        trees["bloc"] = (np.floor(x / BLOCK_M).astype(int).astype(str) + "_" + np.floor(y / BLOCK_M).astype(int).astype(str))
    else:                                  # correction de précision : même tolérance (en mètres) aux limites de blocs
        tm = tolerance_bord_px * RES
        trees["bloc"] = (np.floor((x + tm) / BLOCK_M).astype(int).astype(str) + "_"
                         + np.floor((y + tm) / BLOCK_M).astype(int).astype(str))

    log("contrôle du recalage (G5)")
    reg = []
    for b, d in trees.groupby("bloc"):
        cx, cy = d.geometry.x.mean(), d.geometry.y.mean()
        i = d.index[np.argmin((d.geometry.x - cx) ** 2 + (d.geometry.y - cy) ** 2)]
        dy, dx, pk = phase_shift(gray(windows(r0, rr[[i]], cc[[i]], REG_WIN)), gray(windows(r1, rr[[i]], cc[[i]], REG_WIN)))
        reg.append({"bloc": b, "dy": float(dy[0]), "dx": float(dx[0]), "pic": float(pk[0])})
    reg = pd.DataFrame(reg).set_index("bloc")
    trees = trees.join(reg, on="bloc")
    fiable = trees.pic >= PEAK_MIN
    trees["decalage_px"] = np.hypot(trees.dy, trees.dx)
    trees["G5"] = fiable & (trees.decalage_px > 1)
    trees["recalage_verifiable"] = fiable
    dr = np.where(corriger_recalage & trees.G5, np.rint(trees.dy), 0).astype(int)
    dc = np.where(corriger_recalage & trees.G5, np.rint(trees.dx), 0).astype(int)

    log("inférence (5 modèles ONNX)")
    p0, p1 = windows(r0, rr, cc, PATCH), windows(r1, rr, cc, PATCH, dr, dc)
    del r0, r1
    trees["score"] = scorer(modele, p0, p1)

    log("garde-fous")
    w = np.array([0.299, 0.587, 0.114], np.float32).reshape(1, 3, 1, 1)
    trees["dlum"] = (p1 * w).sum(1).mean((1, 2)) - (p0 * w).sum(1).mean((1, 2))
    trees["noir_max"] = np.maximum((p0.sum(1) == 0).mean((1, 2)), (p1.sum(1) == 0).mean((1, 2)))
    trees["G1"] = trees.noir_max > cal["G1_noir_max"]
    g2_lo, g2_hi = cal["G2_dlum_bloc"]
    bmed = trees.groupby("bloc").dlum.median()
    trees["G2"] = trees.bloc.map((bmed < g2_lo) | (bmed > g2_hi))
    rate = float((trees.score >= thr).mean())
    g4 = not (cal["G4_taux_alerte_lot"][0] <= rate <= cal["G4_taux_alerte_lot"][1])

    dec = np.where(trees.score >= band_hi, "alerte_forte", np.where(trees.score >= thr, "alerte_a_verifier", "pas_d_alerte"))
    dec = np.where(trees.G5 & (not corriger_recalage), "recalage_douteux", dec)
    dec = np.where(trees.G2, "bloc_atypique", dec)
    dec = np.where(trees.G1, "image_non_exploitable", dec)
    trees["decision_hors_G4"] = dec   # consultable même si le lot est suspendu
    trees["decision"] = "lot_suspendu" if g4 else dec

    resume = {"arbres": len(trees), "hors_emprise": outside, "crs": str(ref["crs"]), "resolution_origine_m": list(ref["res_origine"]),
              "seuil": thr, "taux_alerte_lot": rate, "G4_lot_suspendu": g4, "blocs": int(trees.bloc.nunique()),
              "blocs_G2": int(trees.groupby("bloc").G2.first().sum()), "blocs_recalage_douteux": int(trees.groupby("bloc").G5.first().sum()),
              "blocs_recalage_non_verifiable": int((~trees.groupby("bloc").recalage_verifiable.first()).sum()),
              "correction_recalage": bool(corriger_recalage),
              "bandes_rgb_lues": {"avant": list(b0), "apres": list(b1)},
              "decisions": trees.decision.value_counts().to_dict(),
              "decisions_hors_G4": trees.decision_hors_G4.value_counts().to_dict(),
              "note_G4": NOTE_G4}
    if tolerance_bord_px is not None:      # correction de précision (nouveaux imports) : tracée ; absente du chemin historique
        resume["precision_coordonnees"] = {"tolerance_bord_px": tolerance_bord_px,
                                           "arbres_position_ambigue": int(trees.position_ambigue.sum())}
    return trees, resume


COLONNES = ["tree_id", "score", "decision", "decision_hors_G4", "G1", "G2", "G5", "recalage_verifiable", "decalage_px",
            "dlum", "noir_max", "bloc"]


def ecrire_sorties(trees, resume, sortie: Path):
    """Écrit alertes.geojson (WGS84), alertes.csv et resume.json (format historique du script)."""
    sortie = Path(sortie); sortie.mkdir(parents=True, exist_ok=True)
    x, y = trees.geometry.x.to_numpy(), trees.geometry.y.to_numpy()
    trees[COLONNES + ["geometry"]].to_crs(4326).to_file(sortie / "alertes.geojson", driver="GeoJSON")
    trees.assign(x=x, y=y)[COLONNES + ["x", "y"]].to_csv(sortie / "alertes.csv", index=False)
    (sortie / "resume.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
