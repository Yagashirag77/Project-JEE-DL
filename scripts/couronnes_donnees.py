"""OLV-6 — Détection de couronnes : audit d'OliveTreeCrownsDb et partition géographique sans fuite.

    python scripts/couronnes_donnees.py audit       # lisibilité, dimensions, annotations, doublons, géométrie des tuiles
    python scripts/couronnes_donnees.py partition   # emprises au sol (GPS RTK + cap + altitude), blocs, tampon, empreintes

Lecture seule sur data/crownsdb ; sorties dans outputs/detection_couronnes/{audit,partitions}/.
Tâche : localiser des couronnes d'olivier (boîtes, classe unique). Aucune information sanitaire.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DB = next((ROOT / "data" / "crownsdb").glob("*/OliveTreeCrownsDb"))
OUT = ROOT / "outputs" / "detection_couronnes"
AUD, PART = OUT / "audit", OUT / "partitions"
ECHELLES = ("1x1", "3x3", "6x6", "9x9")
FOCALE_PX = 3666.666504          # drone-dji:CalibratedFocalLength (image 5472 × 3648, DewarpFlag=1)
W0, H0 = 5472, 3648
GRAINE = 20261126
BLOC_M = 40.0                    # côté des blocs géographiques
TAMPON_M = 6.0                   # aucune tuile dont l'emprise approche à moins de 6 m d'un bloc d'une autre partition
ECHELLE_ENTRAINEMENT = sys.argv[2] if len(sys.argv) > 2 else "6x6"   # tuiles 912 × 608 en résolution native
RE_TUILE = re.compile(r"^(DJI_\d{4})(?:_(\d)x\d_(\d+)_(\d+))?$")
for p in (AUD, PART):
    p.mkdir(parents=True, exist_ok=True)


def sha256(path, bloc=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bloc), b""):
            h.update(b)
    return h.hexdigest()


def lire_yolo(p):
    if not p.exists():
        return None
    rows = [l.split() for l in p.read_text().splitlines() if l.strip()]
    return np.array([[float(v) for v in r] for r in rows]).reshape(-1, 5)


def lire_voc(p):
    if not p.exists():
        return None
    r = ET.parse(p).getroot()
    b = [[float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")] for o in r.iter("object")]
    noms = sorted({o.find("name").text for o in r.iter("object")})
    return np.array(b).reshape(-1, 4), noms, r.findtext("filename")


def iou_matrice(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def meta_photo(path):
    im = Image.open(path)
    x = im.info.get("xmp", b"").decode("utf8", "ignore")
    g = lambda k: float(re.search(k + r'="([^"]+)"', x).group(1))
    return {"lat": g("drone-dji:GpsLatitude"), "lon": g("drone-dji:GpsLongtitude"), "alt_rel_m": g("drone-dji:RelativeAltitude"),
            "lacet_deg": g("drone-dji:GimbalYawDegree"), "tangage_deg": g("drone-dji:GimbalPitchDegree"),
            "rtk_std_m": max(g("drone-dji:RtkStdLon"), g("drone-dji:RtkStdLat")), "date": im.getexif().get(0x0132)}


# ============================================================================ audit
def audit():
    lignes, boites = [], []
    sha_vus = {}
    for ech in ECHELLES:
        d = DB / ech
        for img in sorted((d / "Images").iterdir()):
            stem = img.stem
            r = {"echelle": ech, "fichier": img.name, "stem": stem, "avec_couronnes": True}
            try:
                with Image.open(img) as im:
                    r.update(largeur=im.width, hauteur=im.height, mode=im.mode)
                    im.verify()
                r["lisible"] = True
            except Exception as e:  # noqa: BLE001
                r.update(lisible=False, erreur=str(e))
            r["sha256"] = sha256(img)
            r["doublon_de"] = sha_vus.get(r["sha256"], "")
            sha_vus.setdefault(r["sha256"], f"{ech}/{img.name}")
            m = RE_TUILE.match(stem)
            r["photo_source"] = m.group(1) if m else None
            r["ligne_tuile"], r["col_tuile"] = (int(m.group(3)), int(m.group(4))) if m and m.group(2) else (0, 0)
            y = lire_yolo(d / "Labels" / f"{stem}.txt")
            v = lire_voc(d / "Labels_voc" / f"{stem}.xml")
            r["yolo_present"], r["voc_present"] = y is not None, v is not None
            r["n_yolo"] = 0 if y is None else len(y)
            r["n_voc"] = 0 if v is None else len(v[0])
            r["classes_yolo"] = "" if y is None or not len(y) else ",".join(sorted({str(int(c)) for c in y[:, 0]}))
            r["classes_voc"] = "" if v is None else ",".join(v[1])
            r["voc_filename_coherent"] = None if v is None else (v[2] == img.name)
            if y is not None and len(y) and r.get("lisible"):
                W, H = r["largeur"], r["hauteur"]
                xyxy = np.c_[(y[:, 1] - y[:, 3] / 2) * W, (y[:, 2] - y[:, 4] / 2) * H, (y[:, 1] + y[:, 3] / 2) * W, (y[:, 2] + y[:, 4] / 2) * H]
                r["yolo_hors_image"] = int(((y[:, 1:3] < 0) | (y[:, 1:3] > 1)).any(1).sum() + ((xyxy < -1) | (xyxy[:, [2]] > W + 1) | (xyxy[:, [3]] > H + 1)).any(1).sum())
                r["yolo_taille_nulle"] = int(((y[:, 3] <= 0) | (y[:, 4] <= 0)).sum())
                iu = iou_matrice(xyxy, xyxy); np.fill_diagonal(iu, 0)
                r["paires_quasi_doublons_iou_0_9"] = int((np.triu(iu) > 0.9).sum())
                if v is not None and len(v[0]) == len(y):
                    iv = iou_matrice(xyxy, v[0])
                    r["concordance_yolo_voc_iou_min"] = round(float(iv.max(1).min()), 3)
                for b in xyxy:
                    boites.append({"echelle": ech, "stem": stem, "largeur_px": b[2] - b[0], "hauteur_px": b[3] - b[1],
                                   "aire_relative": (b[2] - b[0]) * (b[3] - b[1]) / (W * H),
                                   "touche_bord": bool(b[0] <= 1 or b[1] <= 1 or b[2] >= W - 1 or b[3] >= H - 1)})
            lignes.append(r)
        orphelins = {p.stem for p in (d / "Labels_voc").glob("*.xml")} - {p.stem for p in (d / "Images").iterdir()}
        orphelins |= {p.stem for p in (d / "Labels").glob("*.txt")} - {p.stem for p in (d / "Images").iterdir()}
        for o in sorted(orphelins):
            lignes.append({"echelle": ech, "fichier": "", "stem": o, "annotation_orpheline": True})
    for ech_dir in sorted((DB / "Images Without Crowns").iterdir()):
        for img in sorted(ech_dir.iterdir()):
            r = {"echelle": ech_dir.name, "fichier": img.name, "stem": img.stem, "avec_couronnes": False}
            try:
                with Image.open(img) as im:
                    r.update(largeur=im.width, hauteur=im.height, mode=im.mode); im.verify()
                r["lisible"] = True
            except Exception as e:  # noqa: BLE001
                r.update(lisible=False, erreur=str(e))
            r["sha256"] = sha256(img)
            r["doublon_de"] = sha_vus.get(r["sha256"], "")
            sha_vus.setdefault(r["sha256"], f"sans/{ech_dir.name}/{img.name}")
            m = RE_TUILE.match(img.stem)
            r["photo_source"] = m.group(1) if m else None
            r["ligne_tuile"], r["col_tuile"] = (int(m.group(3)), int(m.group(4))) if m and m.group(2) else (0, 0)
            r["chevauche_tuile_annotee_meme_nom"] = (DB / ech_dir.name / "Images" / img.name).exists()
            lignes.append(r)
    T = pd.DataFrame(lignes)
    T.to_csv(AUD / "inventaire_images.csv", index=False)
    B = pd.DataFrame(boites)
    B.to_csv(AUD / "boites.csv", index=False)

    # géométrie des tuiles : une tuile k×k (r, c) est-elle le recadrage exact de la photo source ? (échantillon)
    geo = []
    rng = np.random.default_rng(GRAINE)
    for ech in ("3x3", "6x6", "9x9"):
        k = int(ech[0])
        sub = T[(T.echelle == ech) & T.avec_couronnes & T.lisible.fillna(False)]
        for _, t in sub.iloc[rng.choice(len(sub), size=min(6, len(sub)), replace=False)].iterrows():
            src = np.asarray(Image.open(DB / "1x1" / "Images" / f"{t.photo_source}.JPG").convert("RGB"), dtype=np.int16)
            til = np.asarray(Image.open(DB / ech / "Images" / t.fichier).convert("RGB"), dtype=np.int16)
            h, w = til.shape[:2]
            best = None
            lt, ct = int(t.ligne_tuile), int(t.col_tuile)
            for nom, (r0, c0) in {"ligne_col": (lt * (H0 // k), ct * (W0 // k)),
                                  "col_ligne": (ct * (H0 // k), lt * (W0 // k))}.items():
                crop = src[r0:r0 + h, c0:c0 + w]
                if crop.shape == til.shape:
                    e = float(np.abs(crop - til).mean())
                    if best is None or e < best[1]:
                        best = (nom, e)
            geo.append({"echelle": ech, "tuile": t.fichier, "taille": f"{w}x{h}", "convention": best[0] if best else None,
                        "ecart_moyen_niveaux_gris": round(best[1], 2) if best else None})
    G = pd.DataFrame(geo)
    G.to_csv(AUD / "geometrie_tuiles.csv", index=False)

    # métadonnées des photos sources
    M = pd.DataFrame([{"photo_source": p.stem, **meta_photo(p)} for p in sorted((DB / "1x1" / "Images").glob("*.JPG"))])
    M["gsd_cm"] = (M.alt_rel_m / FOCALE_PX * 100).round(3)
    M.to_csv(AUD / "photos_sources.csv", index=False)

    a = T[T.avec_couronnes & (T.fichier != "")]
    resume = {
        "racine": str(DB.relative_to(ROOT)),
        "images_avec_couronnes_par_echelle": a.groupby("echelle").size().to_dict(),
        "images_sans_couronne_par_echelle": T[~T.avec_couronnes.astype(bool)].groupby("echelle").size().to_dict(),
        "illisibles": int((T.lisible == False).sum()),  # noqa: E712
        "dimensions_par_echelle": a.groupby("echelle").apply(lambda g: g.groupby(["largeur", "hauteur", "mode"]).size().to_dict()).astype(str).to_dict(),
        "boites_yolo_par_echelle": a.groupby("echelle").n_yolo.sum().astype(int).to_dict(),
        "boites_voc_par_echelle": a.groupby("echelle").n_voc.sum().astype(int).to_dict(),
        "images_sans_yolo": int((~a.yolo_present.astype(bool)).sum()), "images_sans_voc": int((~a.voc_present.astype(bool)).sum()),
        "images_avec_0_boite": int((a.n_yolo == 0).sum()),
        "ecarts_nombre_yolo_voc": int((a.n_yolo != a.n_voc).sum()),
        "concordance_yolo_voc_iou_min_global": float(a.concordance_yolo_voc_iou_min.min()) if "concordance_yolo_voc_iou_min" in a else None,
        "annotations_orphelines": T.get("annotation_orpheline", pd.Series(dtype=bool)).fillna(False).astype(bool).sum().item(),
        "classes_yolo": sorted({c for s in a.classes_yolo.dropna() for c in str(s).split(",") if c}),
        "classes_voc": sorted({c for s in a.classes_voc.dropna() for c in str(s).split(",") if c}),
        "boites_hors_image": int(a.get("yolo_hors_image", pd.Series([0])).fillna(0).sum()),
        "boites_taille_nulle": int(a.get("yolo_taille_nulle", pd.Series([0])).fillna(0).sum()),
        "paires_quasi_doublons_iou_0_9": int(a.get("paires_quasi_doublons_iou_0_9", pd.Series([0])).fillna(0).sum()),
        "fichiers_images_identiques_sha256": int((T.doublon_de.fillna("") != "").sum()),
        "voc_filename_incoherent": int((a.voc_filename_coherent == False).sum()),  # noqa: E712
        "photos_sources": int(a.photo_source.nunique()),
        "vol": {"date": str(M.date.min()) + " → " + str(M.date.max()), "altitude_relative_m": [float(M.alt_rel_m.min()), float(M.alt_rel_m.max())],
                "gsd_cm": [float(M.gsd_cm.min()), float(M.gsd_cm.max())], "tangage_deg": sorted(M.tangage_deg.unique().tolist()),
                "rtk_std_max_m": float(M.rtk_std_m.max())},
        "taille_boites_px_mediane_par_echelle": B.groupby("echelle")[["largeur_px", "hauteur_px"]].median().round(1).to_dict(orient="index"),
        "part_boites_touchant_un_bord_par_echelle": B.groupby("echelle").touche_bord.mean().round(3).to_dict(),
        "geometrie_tuiles": G.to_dict(orient="records"),
    }
    (AUD / "resume_audit.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(resume, indent=1, ensure_ascii=False, default=str))


# ============================================================================ géométrie au sol
def enu(lat, lon, lat0, lon0):
    R = 6378137.0
    return (np.radians(lon - lon0) * R * math.cos(math.radians(lat0)), np.radians(lat - lat0) * R)


def pixel_vers_sol(m, u, v, e0, n0):
    """Projection nadir (tangage −90°) : pixel (u, v) de la photo 5472 × 3648 → (E, N) en mètres locaux."""
    gsd = m.alt_rel_m / FOCALE_PX
    dx, dy = (np.asarray(u) - W0 / 2) * gsd, (np.asarray(v) - H0 / 2) * gsd
    psi = math.radians(m.lacet_deg)
    fE, fN = math.sin(psi), math.cos(psi)          # haut de l'image
    rE, rN = math.cos(psi), -math.sin(psi)         # droite de l'image
    return e0 + dx * rE - dy * fE, n0 + dx * rN - dy * fN


def partition():
    T = pd.read_csv(AUD / "inventaire_images.csv")
    M = pd.read_csv(AUD / "photos_sources.csv").set_index("photo_source")
    lat0, lon0 = M.lat.mean(), M.lon.mean()
    M["E"], M["N"] = enu(M.lat.to_numpy(), M.lon.to_numpy(), lat0, lon0)
    G = pd.read_csv(AUD / "geometrie_tuiles.csv")
    conv = G[G.echelle == ECHELLE_ENTRAINEMENT].convention.mode().iloc[0]
    k = int(ECHELLE_ENTRAINEMENT[0])
    th, tw = H0 // k, W0 // k

    # 1) contrôle de la projection : un même arbre vu sur deux photos voisines doit tomber au même endroit
    ctrl = []
    for a, b in zip(M.index[:-1], M.index[1:]):
        pts = {}
        for ph in (a, b):
            y = lire_yolo(DB / "1x1" / "Labels" / f"{ph}.txt")
            pts[ph] = np.c_[pixel_vers_sol(M.loc[ph], y[:, 1] * W0, y[:, 2] * H0, M.loc[ph].E, M.loc[ph].N)]
        d = np.sqrt(((pts[a][:, None, :] - pts[b][None, :, :]) ** 2).sum(-1)).min(1)
        ctrl.append({"photo_a": a, "photo_b": b, "couronnes_a": len(d), "dist_mediane_m": round(float(np.median(d)), 2),
                     "part_inf_1m": round(float((d < 1).mean()), 3), "part_inf_2m": round(float((d < 2).mean()), 3)})
    C = pd.DataFrame(ctrl)
    C.to_csv(PART / "controle_projection_paires_consecutives.csv", index=False)

    # 2) emprise au sol de chaque tuile (avec ou sans couronnes) de l'échelle d'entraînement
    t = T[(T.echelle == ECHELLE_ENTRAINEMENT) & (T.fichier.fillna("") != "") & T.lisible.fillna(False)].copy()
    rows, cols = (t.ligne_tuile, t.col_tuile) if conv == "ligne_col" else (t.col_tuile, t.ligne_tuile)
    t["r0"], t["c0"] = rows.to_numpy() * th, cols.to_numpy() * tw
    coins, centres = [], []
    for _, x in t.iterrows():
        m = M.loc[x.photo_source]
        u = np.array([x.c0, x.c0 + x.largeur, x.c0 + x.largeur, x.c0]); v = np.array([x.r0, x.r0, x.r0 + x.hauteur, x.r0 + x.hauteur])
        E, N = pixel_vers_sol(m, u, v, m.E, m.N)
        coins.append(np.c_[E, N]); centres.append((E.mean(), N.mean()))
    t["E_centre"], t["N_centre"] = np.array(centres).T
    coins = np.array(coins)

    # 3) trois bandes CONTIGUËS le long de l'axe principal de la zone survolée (règle fixée avant tout entraînement) :
    #    test = extrémité « basse » (15 % des couronnes), val = extrémité « haute » (15 %), train = centre.
    #    Une tuile n'est gardée que si TOUTE son emprise est à plus de TAMPON_M/2 de la limite de sa bande :
    #    deux tuiles de bandes différentes sont donc séparées d'au moins TAMPON_M au sol.
    ctr = t[["E_centre", "N_centre"]].to_numpy()
    _, _, vt = np.linalg.svd(ctr - ctr.mean(0), full_matrices=False)
    axe = vt[0] if vt[0][0] >= 0 else -vt[0]
    s_coins = (coins - ctr.mean(0)) @ axe                     # (n, 4)
    s_ctr = (ctr - ctr.mean(0)) @ axe
    w = t.n_yolo.fillna(0).to_numpy() + 1e-3
    o = np.argsort(s_ctr); cw = np.cumsum(w[o]) / w.sum()
    s_test, s_val = s_ctr[o][np.searchsorted(cw, 0.15)], s_ctr[o][np.searchsorted(cw, 0.85)]
    h = TAMPON_M / 2
    lo, hi = s_coins.min(1), s_coins.max(1)
    split = np.full(len(t), "exclu_tampon", dtype=object)
    split[hi <= s_test - h] = "test"
    split[(lo >= s_test + h) & (hi <= s_val - h)] = "train"
    split[lo >= s_val + h] = "val"
    # contrainte supplémentaire : une photo source n'alimente qu'UNE partition (celle de la bande où tombe son centre)
    s_photo = (M.loc[t.photo_source, ["E", "N"]].to_numpy() - ctr.mean(0)) @ axe
    bande_photo = np.where(s_photo < s_test, "test", np.where(s_photo < s_val, "train", "val"))
    split = np.where(split == bande_photo, split, "exclu_tampon").astype(object)
    t["bande_photo"] = bande_photo
    t["bloc"] = np.where(s_ctr < s_test, "bande_test", np.where(s_ctr < s_val, "bande_train", "bande_val"))
    t["split_bloc"] = t.bloc
    t["split"] = split
    bbox = np.c_[coins[..., 0].min(1), coins[..., 1].min(1), coins[..., 0].max(1), coins[..., 1].max(1)]
    from matplotlib.path import Path as MPath

    def proches(i, j):
        if bbox[i, 0] > bbox[j, 2] + TAMPON_M or bbox[j, 0] > bbox[i, 2] + TAMPON_M or bbox[i, 1] > bbox[j, 3] + TAMPON_M or bbox[j, 1] > bbox[i, 3] + TAMPON_M:
            return False
        ci, cj = coins[i], coins[j]
        di = np.concatenate([np.linspace(ci[q], ci[(q + 1) % 4], 40) for q in range(4)])
        dj = np.concatenate([np.linspace(cj[q], cj[(q + 1) % 4], 40) for q in range(4)])
        if MPath(cj).contains_points(di).any() or MPath(ci).contains_points(dj).any():
            return True
        return np.sqrt(((di[:, None] - dj[None]) ** 2).sum(-1)).min() < TAMPON_M - 1e-6

    kept = t.split.to_numpy()
    viol = sum(proches(i, j) for i in np.flatnonzero(kept == "train") for j in np.flatnonzero((kept == "val") | (kept == "test")))
    viol += sum(proches(i, j) for i in np.flatnonzero(kept == "val") for j in np.flatnonzero(kept == "test"))
    t[["fichier", "photo_source", "avec_couronnes", "n_yolo", "ligne_tuile", "col_tuile", "E_centre", "N_centre", "bloc", "split_bloc", "split"]].to_csv(
        PART / f"partition_{ECHELLE_ENTRAINEMENT}.csv", index=False)
    res = t.groupby("split").agg(tuiles=("fichier", "size"), tuiles_sans_couronne=("avec_couronnes", lambda s: int((~s.astype(bool)).sum())),
                                 couronnes=("n_yolo", "sum"), photos_sources=("photo_source", "nunique"), blocs=("bloc", "nunique")).reset_index()
    resume = {"echelle": ECHELLE_ENTRAINEMENT, "convention_tuiles": conv, "methode": "3 bandes contiguës le long de l'axe principal, quantiles 15/85 % des couronnes", "tampon_m": TAMPON_M, "graine": GRAINE,
              "controle_projection": {"paires": int(len(C)), "dist_mediane_m_mediane": float(C.dist_mediane_m.median()),
                                      "part_inf_1m_mediane": float(C.part_inf_1m.median())},
              "paires_de_partitions_differentes_a_moins_du_tampon": int(viol),
              "photos_sources_partagees_entre_partitions": int(t[t.split.isin(["train", "val", "test"])].groupby("photo_source").split.nunique().gt(1).sum()),
              "repartition": res.to_dict(orient="records"),
              "sha256_partition": sha256(PART / f"partition_{ECHELLE_ENTRAINEMENT}.csv")}
    (PART / "resume_partition.json").write_text(json.dumps(resume, indent=1, ensure_ascii=False, default=int), encoding="utf-8")
    carte(t, coins)
    print(json.dumps(resume, indent=1, ensure_ascii=False, default=int))


def carte(t, coins):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    col = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green", "exclu_tampon": "lightgrey"}
    fig, ax = plt.subplots(figsize=(10, 9))
    for j, s in enumerate(t.split):
        ax.add_patch(Polygon(coins[j], closed=True, fc=col[s], ec="k", lw=0.1, alpha=0.25 if s == "train" else 0.45))
    for s, c in col.items():
        ax.plot([], [], "s", color=c, label=f"{s} ({int((t.split == s).sum())} tuiles)")
    ax.autoscale(); ax.set_aspect("equal"); ax.legend(loc="best", fontsize=8)
    ax.set(xlabel="Est (m, local)", ylabel="Nord (m, local)", title=f"Emprises au sol des tuiles {ECHELLE_ENTRAINEMENT} et partition (3 bandes, tampon {TAMPON_M:g} m)")
    (OUT / "figures").mkdir(exist_ok=True)
    plt.tight_layout(); plt.savefig(OUT / "figures" / "partition_emprises_au_sol.png", dpi=120); plt.close()


if __name__ == "__main__":
    {"audit": audit, "partition": partition}[sys.argv[1]]()
