"""OLV-6 — Détection de couronnes d'olivier (OliveTreeCrownsDb, tuiles 6×6) : entraînement et évaluation comparables.

    python scripts/couronnes_entrainement.py preparer     # jeu YOLO (liens physiques) + annotations communes
    python scripts/couronnes_entrainement.py reference    # détecteur de référence non appris (indice de végétation + maxima)
    python scripts/couronnes_entrainement.py yolo         # YOLO11n pré-entraîné COCO, affiné (Ultralytics)
    python scripts/couronnes_entrainement.py frcnn        # Faster R-CNN MobileNetV3-Large FPN pré-entraîné COCO (torchvision)
    python scripts/couronnes_entrainement.py evaluer      # MÊME évaluateur pour tous : seuils figés sur Validation, puis Test
    python scripts/couronnes_entrainement.py exporter     # ONNX du meilleur modèle (choisi sur Validation) + contrôle d'équivalence

Règles : mêmes partitions (outputs/detection_couronnes/partitions/partition_6x6.csv), mêmes annotations YOLO,
classe unique « couronne d'olivier ». Sélection (époque, paramètres, seuil de score) sur la Validation seulement.
Le Test n'est lu que par « evaluer », après écriture de seuils_valides.json.
Tâche de LOCALISATION uniquement : aucune information de santé, de maladie ni de disparition.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DB = next((ROOT / "data" / "crownsdb").glob("*/OliveTreeCrownsDb"))
OUT = ROOT / "outputs" / "detection_couronnes"
PART = OUT / "partitions" / "partition_6x6.csv"
DS = ROOT / "data" / "processed" / "runs" / "couronnes_6x6"
MOD, RES, FIG, CFG = OUT / "modeles", OUT / "resultats", OUT / "figures", OUT / "configurations"
POIDS = OUT / "poids_coco"
GRAINE = 20261126
IOUS = np.round(np.arange(0.5, 0.96, 0.05), 2)
MAX_DET = 100
for p in (MOD, RES, FIG, CFG, POIDS):
    p.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TORCH_HOME", str(POIDS / "torch"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def partition():
    p = pd.read_csv(PART)
    return p[p.split.isin(["train", "val", "test"])].reset_index(drop=True)


def chemin_image(r):
    return DB / "6x6" / "Images" / r.fichier if r.avec_couronnes else DB / "Images Without Crowns" / "6x6" / r.fichier


def verite(r, W=912, H=608):
    """Boîtes de vérité (x1, y1, x2, y2) en pixels de la tuile ; vide pour une tuile sans couronne."""
    if not r.avec_couronnes:
        return np.zeros((0, 4))
    y = np.loadtxt(DB / "6x6" / "Labels" / f"{Path(r.fichier).stem}.txt", ndmin=2)
    return np.c_[(y[:, 1] - y[:, 3] / 2) * W, (y[:, 2] - y[:, 4] / 2) * H, (y[:, 1] + y[:, 3] / 2) * W, (y[:, 2] + y[:, 4] / 2) * H]


# ============================================================================ préparation
def preparer():
    p = partition()
    for s in ("train", "val", "test"):
        for sub in ("images", "labels"):
            (DS / sub / s).mkdir(parents=True, exist_ok=True)
    for _, r in p.iterrows():
        src = chemin_image(r)
        dst = DS / "images" / r.split / r.fichier
        if not dst.exists():
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        lab = DS / "labels" / r.split / f"{Path(r.fichier).stem}.txt"
        if r.avec_couronnes:
            shutil.copy2(DB / "6x6" / "Labels" / f"{Path(r.fichier).stem}.txt", lab)
        else:
            lab.write_text("")
    (CFG / "donnees_yolo.yaml").write_text(
        f"path: {DS.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: couronne_olivier\n", encoding="utf-8")
    manif = p.assign(sha256=[sha256(chemin_image(r)) for _, r in p.iterrows()])
    manif.to_csv(OUT / "partitions" / "manifeste_6x6_avec_empreintes.csv", index=False)
    print(p.groupby("split").agg(tuiles=("fichier", "size"), boites=("n_yolo", "sum")))


# ============================================================================ évaluateur commun
def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def apparier(pred, scores, gt, seuil_iou):
    """Appariement glouton par score décroissant (règle COCO) : renvoie vp (bool par prédiction triée), ordre, iou max."""
    o = np.argsort(-scores, kind="stable")
    pred = pred[o]
    M = iou(pred, gt)
    pris = np.zeros(len(gt), bool)
    vp = np.zeros(len(pred), bool)
    for i in range(len(pred)):
        if not len(gt):
            break
        cand = np.where(~pris, M[i], -1)
        j = int(cand.argmax())
        if cand[j] >= seuil_iou:
            pris[j] = True; vp[i] = True
    return vp, o, M


def ap_101(vp, scores, n_gt):
    if n_gt == 0:
        return float("nan")
    o = np.argsort(-scores, kind="stable")
    tp = np.cumsum(vp[o]); fp = np.cumsum(~vp[o])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1] if len(prec) else prec
    r = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, r, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def evaluer_predictions(P, G):
    """P : {fichier: (boites, scores)} ; G : {fichier: boites}. mAP@0.5, mAP@0.5:0.95 (101 points, ≤ 100 détections/tuile)."""
    n_gt = sum(len(g) for g in G.values())
    res = {}
    for t in IOUS:
        vps, scs = [], []
        for f, g in G.items():
            b, s = P.get(f, (np.zeros((0, 4)), np.zeros(0)))
            if len(s) > MAX_DET:
                k = np.argsort(-s)[:MAX_DET]; b, s = b[k], s[k]
            vp, o, _ = apparier(b, s, g, t)
            vps.append(vp); scs.append(s[o])
        res[float(t)] = ap_101(np.concatenate(vps) if vps else np.zeros(0, bool), np.concatenate(scs) if scs else np.zeros(0), n_gt)
    return {"map50": res[0.5], "map50_95": float(np.mean(list(res.values()))), "map75": res[0.75], "n_gt": int(n_gt)}


def prf_au_seuil(P, G, seuil, seuil_iou=0.5):
    tp = fp = fn = 0
    for f, g in G.items():
        b, s = P.get(f, (np.zeros((0, 4)), np.zeros(0)))
        k = s >= seuil
        vp, _, _ = apparier(b[k], s[k], g, seuil_iou)
        tp += int(vp.sum()); fp += int((~vp).sum()); fn += int(len(g) - vp.sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"precision": p, "rappel": r, "f1": 2 * p * r / max(p + r, 1e-9), "vp": tp, "fp": fp, "fn": fn, "seuil_score": float(seuil)}


def meilleur_seuil_f1(P, G):
    s_all = np.unique(np.round(np.concatenate([v[1] for v in P.values() if len(v[1])] + [np.zeros(0)]), 3))
    grille = np.unique(np.quantile(s_all, np.linspace(0, 1, 101))) if len(s_all) else [0.5]
    best = max((prf_au_seuil(P, G, t) for t in grille), key=lambda d: (d["f1"], -d["seuil_score"]))
    return best


def verites(split):
    p = partition()
    return {r.fichier: verite(r) for _, r in p[p.split == split].iterrows()}, p[p.split == split]


def sauver_predictions(nom, split, P):
    rows = [{"fichier": f, "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3], "score": s} for f, (bb, ss) in P.items() for b, s in zip(bb, ss)]
    pd.DataFrame(rows, columns=["fichier", "x1", "y1", "x2", "y2", "score"]).to_csv(RES / f"predictions_{nom}_{split}.csv", index=False)


def charger_predictions(nom, split, fichiers):
    d = pd.read_csv(RES / f"predictions_{nom}_{split}.csv")
    g = {f: x for f, x in d.groupby("fichier")}
    return {f: ((g[f][["x1", "y1", "x2", "y2"]].to_numpy(), g[f].score.to_numpy()) if f in g else (np.zeros((0, 4)), np.zeros(0))) for f in fichiers}


# ============================================================================ 1. référence non apprise
def _otsu(x):
    h, e = np.histogram(x, 256)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def indice(img, nom):
    """Carte « couronne » : le feuillage d'olivier est gris argenté, moins vert et moins saturé que la culture environnante.
    'desaturation' = 1 − S (HSV) pondéré par la luminosité ; 'anti_exg' = −(2g − r − b)/(r + g + b)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)[::2, ::2] / 255.0            # demi-résolution (456 × 304)
    if nom == "desaturation":
        mx, mn = a.max(2), a.min(2)
        return (1 - (mx - mn) / np.maximum(mx, 1e-6)) * mx
    s = a.sum(2) + 1e-6
    return -(2 * a[..., 1] - a[..., 0] - a[..., 2]) / s


def reference_detecter(img, sigma, dmin, k_box, seuil_global, nom_indice):
    from scipy import ndimage as ndi
    x = ndi.gaussian_filter(indice(img, nom_indice), sigma)
    masque = ndi.binary_opening(x > seuil_global, iterations=2)
    dist = ndi.distance_transform_edt(masque)
    pic = (dist == ndi.maximum_filter(dist, size=int(dmin))) & (dist >= 6)
    yy, xx = np.nonzero(pic)
    r = dist[yy, xx] * k_box
    sc = dist[yy, xx] / 40.0
    b = np.c_[xx - r, yy - r, xx + r, yy + r] * 2.0                                   # retour pleine résolution
    return np.clip(b, 0, [912, 608, 912, 608]), sc


def reference():
    t0 = time.perf_counter()
    imgs = {}
    for split in ("train", "val"):
        _, p = verites(split)
        for _, r in p.iterrows():
            imgs[r.fichier] = Image.open(chemin_image(r)).copy()
    _, ptr = verites("train")
    seuils = {}
    for nom in ("desaturation", "anti_exg"):     # seuil d'Otsu par indice, sur un échantillon de tuiles TRAIN (aucune boîte utilisée)
        seuils[nom] = float(_otsu(np.concatenate([indice(imgs[f], nom)[::2, ::2].ravel() for f in ptr.sample(min(150, len(ptr)), random_state=GRAINE).fichier])))
    Gv, pv = verites("val")
    grille = [(ni, sg, dm, kb) for ni in seuils for sg in (1.5, 3.0) for dm in (30, 45, 60) for kb in (1.0, 1.4)]
    lignes = []
    for ni, sg, dm, kb in grille:
        P = {f: reference_detecter(imgs[f], sg, dm, kb, seuils[ni], ni) for f in pv.fichier}
        m = evaluer_predictions(P, Gv)
        lignes.append({"indice": ni, "sigma": sg, "dmin_demi_px": dm, "k_boite": kb, **{f"val_{k}": v for k, v in m.items()}})
        print(lignes[-1], flush=True)
    L = pd.DataFrame(lignes).sort_values("val_map50_95", ascending=False)
    L.to_csv(RES / "reference_recherche_validation.csv", index=False)
    best = L.iloc[0]
    cfg = {"modele": "reference_indice_couronne", "indice": best.indice, "seuil_otsu_train": seuils[best.indice], "seuils_otsu_train": seuils,
           "sigma": float(best.sigma), "dmin_demi_px": int(best.dmin_demi_px), "k_boite": float(best.k_boite), "grille": len(grille),
           "critere": "mAP@0.5:0.95 Validation", "duree_s": time.perf_counter() - t0}
    (CFG / "reference.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    for split in ("val", "test"):
        _, p = verites(split)
        P = {r.fichier: reference_detecter(Image.open(chemin_image(r)), cfg["sigma"], cfg["dmin_demi_px"], cfg["k_boite"], cfg["seuil_otsu_train"], cfg["indice"])
             for _, r in p.iterrows()}
        sauver_predictions("reference", split, P)   # le Test n'est PAS évalué ici
    print(cfg)


# ============================================================================ 2. YOLO11n (Ultralytics)
YOLO_CFG = {"model": "yolo11n.pt", "imgsz": 640, "epochs": 40, "patience": 10, "batch": 16, "optimizer": "AdamW", "lr0": 0.002, "cos_lr": True,
            "seed": 0, "deterministic": True, "workers": 4, "device": "cpu", "flipud": 0.5, "fliplr": 0.5, "degrees": 0.0, "mosaic": 1.0,
            "hsv_h": 0.015, "hsv_s": 0.5, "hsv_v": 0.3, "scale": 0.3, "translate": 0.1, "close_mosaic": 5, "max_det": MAX_DET,
            "plots": True, "val": True}


def yolo():
    from ultralytics import YOLO
    poids = POIDS / "yolo11n.pt"
    if not poids.exists():
        cwd = os.getcwd(); os.chdir(POIDS)
        try:
            YOLO("yolo11n.pt")          # téléchargement des poids COCO officiels dans poids_coco/
        finally:
            os.chdir(cwd)
    cfg = dict(YOLO_CFG, model=str(poids))
    (CFG / "yolo11n.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    m = YOLO(str(poids))
    m.train(data=str(CFG / "donnees_yolo.yaml"), project=str(MOD), name="yolo11n", exist_ok=False,
            **{k: v for k, v in cfg.items() if k != "model"})
    duree = time.perf_counter() - t0
    best = MOD / "yolo11n" / "weights" / "best.pt"           # meilleure époque selon la fitness Validation d'Ultralytics
    (CFG / "yolo11n_duree.json").write_text(json.dumps({"duree_entrainement_s": duree, "best": str(best)}), encoding="utf-8")
    predire_yolo(best, "yolo11n")


def predire_yolo(best, nom):
    from ultralytics import YOLO
    m = YOLO(str(best))
    for split in ("val", "test"):
        _, p = verites(split)
        P = {}
        for _, r in p.iterrows():
            out = m.predict(str(chemin_image(r)), imgsz=YOLO_CFG["imgsz"], conf=0.001, iou=0.6, max_det=MAX_DET, device="cpu", verbose=False)[0]
            P[r.fichier] = (out.boxes.xyxy.numpy().astype(float), out.boxes.conf.numpy().astype(float))
        sauver_predictions(nom, split, P)


# ============================================================================ 3. Faster R-CNN MobileNetV3-Large FPN (torchvision)
FRCNN_CFG = {"architecture": "fasterrcnn_mobilenet_v3_large_fpn", "poids": "COCO_V1 (torchvision)", "min_size": 608, "max_size": 912,
             "epochs": 24, "patience": 6, "batch": 4, "optimizer": "SGD", "lr": 0.01, "momentum": 0.9, "weight_decay": 1e-4,
             "warmup_iters": 200, "lr_schedule": "cosinus", "augmentation": "flips horizontal/vertical p=0,5 + gain/biais radiométrique ±10 %",
             "box_detections_per_img": MAX_DET, "box_score_thresh": 0.001, "seed": GRAINE, "threads": 12}


class Tuiles:
    def __init__(self, split, augment):
        import torch
        _, self.p = verites(split)
        self.augment = augment
        self.g = torch.Generator().manual_seed(GRAINE)

    def __len__(self):
        return len(self.p)

    def item(self, i):
        import torch
        r = self.p.iloc[i]
        x = torch.from_numpy(np.asarray(Image.open(chemin_image(r)).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
        b = torch.tensor(verite(r), dtype=torch.float32).reshape(-1, 4)
        if self.augment:
            H, W = x.shape[1:]
            if torch.rand(1, generator=self.g) < 0.5:
                x = x.flip(-1); b = b[:, [2, 1, 0, 3]] * torch.tensor([-1, 1, -1, 1]) + torch.tensor([W, 0, W, 0])
            if torch.rand(1, generator=self.g) < 0.5:
                x = x.flip(-2); b = b[:, [0, 3, 2, 1]] * torch.tensor([1, -1, 1, -1]) + torch.tensor([0, H, 0, H])
            gain = 1 + 0.2 * (torch.rand(1, generator=self.g) - 0.5); biais = 0.2 * (torch.rand(1, generator=self.g) - 0.5)
            x = (x * gain + biais).clamp(0, 1)
        return x, {"boxes": b, "labels": torch.ones(len(b), dtype=torch.int64)}, r.fichier


def frcnn_modele(pretrained=True):
    import torchvision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if pretrained else None,
                                          min_size=FRCNN_CFG["min_size"], max_size=FRCNN_CFG["max_size"],
                                          box_detections_per_img=MAX_DET, box_score_thresh=FRCNN_CFG["box_score_thresh"])
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


def frcnn_predire(m, split):
    import torch
    ds = Tuiles(split, False)
    m.eval(); P = {}
    with torch.inference_mode():
        for i in range(len(ds)):
            x, _, f = ds.item(i)
            o = m([x])[0]
            P[f] = (o["boxes"].numpy().astype(float), o["scores"].numpy().astype(float))
    return P


def frcnn():
    import torch
    torch.manual_seed(GRAINE); np.random.seed(GRAINE)
    torch.set_num_threads(FRCNN_CFG["threads"])
    (CFG / "frcnn_mnv3.json").write_text(json.dumps(FRCNN_CFG, indent=1), encoding="utf-8")
    m = frcnn_modele(True)
    params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=FRCNN_CFG["lr"], momentum=FRCNN_CFG["momentum"], weight_decay=FRCNN_CFG["weight_decay"])
    tr = Tuiles("train", True)
    n_it = FRCNN_CFG["epochs"] * int(np.ceil(len(tr) / FRCNN_CFG["batch"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / FRCNN_CFG["warmup_iters"]) * 0.5 * (1 + np.cos(np.pi * it / n_it)))
    Gv, _ = verites("val")
    hist, best, best_ep, t0 = [], -1, 0, time.perf_counter()
    gen = torch.Generator().manual_seed(GRAINE)
    for ep in range(1, FRCNN_CFG["epochs"] + 1):
        m.train(); pertes = []
        ordre = torch.randperm(len(tr), generator=gen).tolist()
        for lo in range(0, len(ordre), FRCNN_CFG["batch"]):
            lot = [tr.item(i) for i in ordre[lo:lo + FRCNN_CFG["batch"]]]
            loss = sum(m([x for x, _, _ in lot], [y for _, y, _ in lot]).values())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); pertes.append(loss.item())
        Pv = frcnn_predire(m, "val")
        mv = evaluer_predictions(Pv, Gv)
        hist.append({"epoque": ep, "perte": float(np.mean(pertes)), **{f"val_{k}": v for k, v in mv.items()}, "duree_s": time.perf_counter() - t0})
        print(hist[-1], flush=True)
        pd.DataFrame(hist).to_csv(RES / "frcnn_historique.csv", index=False)
        if mv["map50_95"] > best:
            best, best_ep = mv["map50_95"], ep
            torch.save(m.state_dict(), MOD / "frcnn_mnv3_best.pt")
        elif ep - best_ep >= FRCNN_CFG["patience"]:
            break
    (CFG / "frcnn_mnv3_duree.json").write_text(json.dumps({"duree_entrainement_s": time.perf_counter() - t0, "meilleure_epoque": best_ep,
                                                           "val_map50_95": best}), encoding="utf-8")
    m.load_state_dict(torch.load(MOD / "frcnn_mnv3_best.pt", map_location="cpu", weights_only=True))
    for split in ("val", "test"):
        sauver_predictions("frcnn_mnv3", split, frcnn_predire(m, split))


# ============================================================================ 3 bis. entraînements POUSSÉS (reprise depuis le meilleur checkpoint)
def yolo_max():
    """YOLO11n : reprend les poids de la meilleure époque (40 époques) et continue avec un learning rate plus faible.
    OLV6_YOLO_EPOCHS époques supplémentaires (défaut 60, soit ≈ 100 au total), patience 20. Sorties : modeles/yolo11n_max/."""
    from ultralytics import YOLO
    ep = int(os.environ.get("OLV6_YOLO_EPOCHS", 60))
    depart = MOD / "yolo11n" / "weights" / "best.pt"
    cfg = dict(YOLO_CFG, model=str(depart), epochs=ep, patience=20, lr0=0.0005, warmup_epochs=1, close_mosaic=10)
    (CFG / "yolo11n_max.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    YOLO(str(depart)).train(data=str(CFG / "donnees_yolo.yaml"), project=str(MOD), name="yolo11n_max", exist_ok=True,
                            **{k: v for k, v in cfg.items() if k != "model"})
    best = MOD / "yolo11n_max" / "weights" / "best.pt"
    (CFG / "yolo11n_max_duree.json").write_text(json.dumps({"duree_entrainement_s": time.perf_counter() - t0, "best": str(best),
                                                            "depart": str(depart), "epoques_supplementaires": ep}), encoding="utf-8")
    predire_yolo(best, "yolo11n_max")


def frcnn_max():
    """Faster R-CNN : reprend le checkpoint de la meilleure époque (9, entraînement interrompu à 10/24) et continue
    OLV6_FRCNN_EPOCHS époques (défaut 15) en cosinus depuis lr=0,003. Point de reprise à chaque époque (si la mémoire sature,
    relancer la même commande reprend là où on s'est arrêté). Sorties : frcnn_mnv3_max_*."""
    import torch
    n_ep = int(os.environ.get("OLV6_FRCNN_EPOCHS", 15)); lr = 0.003; patience = 6
    torch.manual_seed(GRAINE + 1); np.random.seed(GRAINE + 1)
    torch.set_num_threads(int(os.environ.get("OLV6_THREADS", 8)))
    m = frcnn_modele(False)
    m.load_state_dict(torch.load(MOD / "frcnn_mnv3_best.pt", map_location="cpu", weights_only=True))
    params = [q for q in m.parameters() if q.requires_grad]
    opt = torch.optim.SGD(params, lr=lr, momentum=FRCNN_CFG["momentum"], weight_decay=FRCNN_CFG["weight_decay"])
    tr = Tuiles("train", True)
    n_it = n_ep * int(np.ceil(len(tr) / FRCNN_CFG["batch"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: min(1.0, (it + 1) / 100) * 0.5 * (1 + np.cos(np.pi * it / n_it)))
    Gv, _ = verites("val")
    h0 = pd.read_csv(RES / "frcnn_historique.csv")
    hist, best, best_ep, debut = [], float(h0.val_map50_95.max()), 0, 1     # à battre : la meilleure époque de l'entraînement initial
    reprise = MOD / "frcnn_mnv3_max_reprise.pt"
    if reprise.exists():
        ck = torch.load(reprise, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["modele"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        hist, best, best_ep, debut = ck["hist"], ck["best"], ck["best_ep"], ck["epoque"] + 1
        torch.set_rng_state(ck["rng"]); print("reprise à l'époque", debut, flush=True)
    gen = torch.Generator().manual_seed(GRAINE + debut)
    t0 = time.perf_counter()
    for ep in range(debut, n_ep + 1):
        m.train(); pertes = []
        ordre = torch.randperm(len(tr), generator=gen).tolist()
        for lo in range(0, len(ordre), FRCNN_CFG["batch"]):
            lot = [tr.item(i) for i in ordre[lo:lo + FRCNN_CFG["batch"]]]
            loss = sum(m([x for x, _, _ in lot], [y for _, y, _ in lot]).values())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); pertes.append(loss.item())
        mv = evaluer_predictions(frcnn_predire(m, "val"), Gv)
        hist.append({"epoque": 10 + ep, "perte": float(np.mean(pertes)), **{f"val_{k}": v for k, v in mv.items()},
                     "lr": opt.param_groups[0]["lr"], "duree_s": time.perf_counter() - t0})
        print(hist[-1], flush=True)
        pd.DataFrame(hist).to_csv(RES / "frcnn_max_historique.csv", index=False)
        if mv["map50_95"] > best:
            best, best_ep = mv["map50_95"], 10 + ep
            torch.save(m.state_dict(), MOD / "frcnn_mnv3_max_best.pt")
        torch.save({"modele": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "hist": hist, "best": best,
                    "best_ep": best_ep, "epoque": ep, "rng": torch.get_rng_state()}, reprise)
        if best_ep and 10 + ep - best_ep >= patience:
            break
    w = MOD / "frcnn_mnv3_max_best.pt"
    if not w.exists():                       # aucune époque n'a battu l'entraînement initial : on garde le checkpoint initial
        shutil.copy(MOD / "frcnn_mnv3_best.pt", w)
    (CFG / "frcnn_mnv3_max_duree.json").write_text(json.dumps({"meilleure_epoque": best_ep or 9, "val_map50_95": best,
                                                               "epoques_supplementaires": len(hist)}), encoding="utf-8")
    m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    for split in ("val", "test"):
        sauver_predictions("frcnn_mnv3_max", split, frcnn_predire(m, split))


# ============================================================================ 4. évaluation (Test une seule fois)
MODELES = ["reference", "yolo11n", "frcnn_mnv3", "yolo11n_max", "frcnn_mnv3_max"]


def evaluer():
    dispo = [n for n in MODELES if (RES / f"predictions_{n}_val.csv").exists() and (RES / f"predictions_{n}_test.csv").exists()]
    Gv, pv = verites("val")
    seuils = {}
    for n in dispo:
        Pv = charger_predictions(n, "val", list(Gv))
        seuils[n] = {"val": evaluer_predictions(Pv, Gv), "au_seuil_f1": meilleur_seuil_f1(Pv, Gv)}
    (RES / "seuils_valides.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "modeles": seuils,
                                                         "regle": "seuil de score maximisant le F1 (IoU ≥ 0,5) sur la Validation"}, indent=1), encoding="utf-8")
    Gt, pt = verites("test")
    lignes, erreurs = [], []
    for n in dispo:
        Pt = charger_predictions(n, "test", list(Gt))
        m = evaluer_predictions(Pt, Gt)
        s = seuils[n]["au_seuil_f1"]["seuil_score"]
        prf = prf_au_seuil(Pt, Gt, s)
        ic = bootstrap_photos(Pt, Gt, pt, s)
        lignes.append({"modele": n, "val_map50": seuils[n]["val"]["map50"], "val_map50_95": seuils[n]["val"]["map50_95"],
                       "test_map50": m["map50"], "test_map50_95": m["map50_95"], "test_map75": m["map75"], **{f"test_{k}": v for k, v in prf.items()}, **ic})
        erreurs.append({"modele": n, **analyser_erreurs(Pt, Gt, s)})
    T = pd.DataFrame(lignes)
    T = T.merge(pd.DataFrame(cout_modeles(dispo)), on="modele", how="left")
    T.to_csv(RES / "comparaison_test.csv", index=False)
    pd.DataFrame(erreurs).to_csv(RES / "erreurs_test.csv", index=False)
    print(T.round(4).to_string())
    print(pd.DataFrame(erreurs).to_string())


def bootstrap_photos(P, G, p, seuil, n=500):
    """IC95 par ré-échantillonnage des PHOTOS SOURCES (les tuiles d'une même photo et les arbres revus d'une photo à
    l'autre ne sont pas indépendants)."""
    rng = np.random.default_rng(GRAINE)
    groupes = {ph: g.fichier.tolist() for ph, g in p.groupby("photo_source")}
    cles = list(groupes)
    m50, m5095, f1 = [], [], []
    for _ in range(n):
        tir = rng.choice(cles, len(cles), replace=True)
        fich = [f for ph in tir for f in groupes[ph]]
        Gb = {f"{i}_{f}": G[f] for i, f in enumerate(fich)}
        Pb = {f"{i}_{f}": P[f] for i, f in enumerate(fich)}
        if sum(len(g) for g in Gb.values()) == 0:
            continue
        e = evaluer_predictions(Pb, Gb)
        m50.append(e["map50"]); m5095.append(e["map50_95"]); f1.append(prf_au_seuil(Pb, Gb, seuil)["f1"])
    q = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
    return {"ic95_map50": q(m50), "ic95_map50_95": q(m5095), "ic95_f1": q(f1), "photos_test": len(cles)}


def analyser_erreurs(P, G, seuil):
    """Au seuil figé : faux positifs « doublons » (IoU ≥ 0,5 avec une couronne déjà détectée), « localisation »
    (0,1 ≤ IoU < 0,5), « fond » (IoU < 0,1 : objet ressemblant à une couronne ou végétation) ; manqués dont coupés au bord."""
    d = {"fp_doublon": 0, "fp_localisation": 0, "fp_fond": 0, "fn_total": 0, "fn_touchant_bord": 0, "gt_touchant_bord": 0, "gt_total": 0}
    for f, g in G.items():
        b, s = P[f]
        k = s >= seuil
        b, s = b[k], s[k]
        vp, o, M = apparier(b, s, g, 0.5)
        bord = (g[:, 0] <= 2) | (g[:, 1] <= 2) | (g[:, 2] >= 910) | (g[:, 3] >= 606) if len(g) else np.zeros(0, bool)
        d["gt_total"] += len(g); d["gt_touchant_bord"] += int(bord.sum())
        for i in np.flatnonzero(~vp):
            mx = M[i].max() if M.shape[1] else 0
            d["fp_doublon" if mx >= 0.5 else ("fp_localisation" if mx >= 0.1 else "fp_fond")] += 1
        if len(g):
            trouve = np.zeros(len(g), bool)
            for i in np.flatnonzero(vp):
                cand = np.where(~trouve, M[i], -1); trouve[int(cand.argmax())] = True
            d["fn_total"] += int((~trouve).sum()); d["fn_touchant_bord"] += int((~trouve & bord).sum())
    return d


def cout_modeles(dispo):
    import torch
    out = []
    _, pt = verites("test")
    ech = [Image.open(chemin_image(r)).convert("RGB") for _, r in pt.head(30).iterrows()]
    for n in dispo:
        row = {"modele": n}
        if n == "reference":
            cfg = json.loads((CFG / "reference.json").read_text())
            t0 = time.perf_counter()
            for im in ech:
                reference_detecter(im, cfg["sigma"], cfg["dmin_demi_px"], cfg["k_boite"], cfg["seuil_otsu_train"], cfg["indice"])
            row.update(parametres=0, taille_mo=0.0)
        elif n == "yolo11n":
            from ultralytics import YOLO
            w = MOD / "yolo11n" / "weights" / "best.pt"; m = YOLO(str(w))
            row.update(parametres=int(sum(p.numel() for p in m.model.parameters())), taille_mo=round(w.stat().st_size / 2**20, 2))
            m.predict(ech[0], imgsz=YOLO_CFG["imgsz"], device="cpu", verbose=False)
            t0 = time.perf_counter()
            for im in ech:
                m.predict(im, imgsz=YOLO_CFG["imgsz"], conf=0.001, device="cpu", verbose=False)
        else:
            torch.set_num_threads(FRCNN_CFG["threads"])
            m = frcnn_modele(False); w = MOD / "frcnn_mnv3_best.pt"
            m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)); m.eval()
            row.update(parametres=int(sum(p.numel() for p in m.parameters())), taille_mo=round(w.stat().st_size / 2**20, 2))
            xs = [torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1) for im in ech]
            with torch.inference_mode():
                m([xs[0]]); t0 = time.perf_counter()
                for x in xs:
                    m([x])
        row["ms_par_tuile_cpu"] = round((time.perf_counter() - t0) / len(ech) * 1000, 1)
        out.append(row)
    return out


def frcnn_predire_checkpoint():
    """Prédictions Val/Test du checkpoint Faster R-CNN conservé (meilleure époque Validation), SANS entraînement.
    Utilisé après l'interruption de l'entraînement (manque de mémoire système vers l'époque 11)."""
    import torch
    torch.set_num_threads(FRCNN_CFG["threads"])
    w = MOD / "frcnn_mnv3_best.pt"
    h = pd.read_csv(RES / "frcnn_historique.csv")
    m = frcnn_modele(False); m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)); m.eval()
    Gv, _ = verites("val")
    Pv = frcnn_predire(m, "val")
    mv = evaluer_predictions(Pv, Gv)
    ep = int(h.loc[h.val_map50_95.idxmax(), "epoque"])
    assert abs(mv["map50_95"] - h.val_map50_95.max()) < 1e-6, (mv, h.val_map50_95.max())   # le checkpoint est bien celui de la meilleure époque
    sauver_predictions("frcnn_mnv3", "val", Pv)
    sauver_predictions("frcnn_mnv3", "test", frcnn_predire(m, "test"))
    (CFG / "frcnn_mnv3_duree.json").write_text(json.dumps({
        "duree_entrainement_s_jusqu_epoque_10": float(h.duree_s.max()), "epoques_journalisees": int(h.epoque.max()),
        "interruption": "processus arrêté vers l'époque 11 (mémoire système insuffisante), non relancé",
        "meilleure_epoque": ep, "val_map50_95": float(h.val_map50_95.max()), "sha256_checkpoint": sha256(w)}, indent=1, ensure_ascii=False), encoding="utf-8")
    print("checkpoint = époque", ep, mv)


# ============================================================================ 5. figures d'exemples (Test, seuil figé)
def meilleur_modele():
    sv = json.loads((RES / "seuils_valides.json").read_text(encoding="utf-8"))["modeles"]
    best = max((n for n in sv if n != "reference"), key=lambda n: sv[n]["val"]["map50_95"])   # choix sur Validation
    return best, sv[best]["au_seuil_f1"]["seuil_score"]


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import ImageDraw
    best, seuil = meilleur_modele()
    Gt, pt = verites("test")
    Pt = charger_predictions(best, "test", list(Gt))
    cat = {"bonnes_detections": [], "couronnes_manquees": [], "doubles_detections": [], "fausses_detections": []}
    for f, g in Gt.items():
        b, s = Pt[f]; k = s >= seuil; b, s = b[k], s[k]
        vp, o, M = apparier(b, s, g, 0.5)
        fp = np.flatnonzero(~vp)
        mx = M[fp].max(1) if len(fp) and M.shape[1] else np.zeros(len(fp))
        n_fn = len(g) - int(vp.sum())
        if (mx >= 0.5).any():
            cat["doubles_detections"].append((int((mx >= 0.5).sum()), f))
        if (mx < 0.1).any():
            cat["fausses_detections"].append((int((mx < 0.1).sum()), f))
        if n_fn:
            cat["couronnes_manquees"].append((n_fn, f))
        if len(g) >= 4 and n_fn == 0 and not len(fp):
            cat["bonnes_detections"].append((len(g), f))
    ligne = pt.set_index("fichier")
    for c, L in cat.items():
        L = sorted(L, reverse=True)[:6]
        if not L:
            continue
        fig, axs = plt.subplots(2, 3, figsize=(15, 7))
        for a in axs.ravel():
            a.axis("off")
        for a, (_, f) in zip(axs.ravel(), L):
            im = Image.open(chemin_image(ligne.loc[[f]].reset_index().iloc[0])).convert("RGB")
            d = ImageDraw.Draw(im)
            g = Gt[f]; b, s = Pt[f]; k = s >= seuil; b, s = b[k], s[k]
            vp, o, _ = apparier(b, s, g, 0.5)
            for x in g:
                d.rectangle(list(x), outline=(0, 255, 0), width=3)
            for x, ok in zip(b[o], vp):
                d.rectangle(list(x), outline=(0, 120, 255) if ok else (255, 0, 0), width=3)
            a.imshow(im); a.set_title(f, fontsize=7)
        fig.suptitle(f"{best} — Test — {c.replace('_', ' ')} (vert : vérité ; bleu : détection correcte ; rouge : erronée ; seuil {seuil:.3f})", fontsize=10)
        plt.tight_layout(); plt.savefig(FIG / f"exemples_{c}.png", dpi=90); plt.close()
    print(best, {c: len(L) for c, L in cat.items()})


# ============================================================================ 6. export ONNX du meilleur modèle (choisi sur Validation)
def exporter():
    import onnxruntime as ort
    best, seuil = meilleur_modele()
    dest = OUT / "export_onnx"; dest.mkdir(exist_ok=True)
    _, pv = verites("val")
    ech = [chemin_image(r) for _, r in pv.head(20).iterrows()]
    nb, ecarts = [], []
    if best == "yolo11n":
        from ultralytics import YOLO
        w = MOD / "yolo11n" / "weights" / "best.pt"
        src = Path(YOLO(str(w)).export(format="onnx", imgsz=YOLO_CFG["imgsz"], opset=17, dynamic=False, simplify=False, device="cpu"))
        cible = dest / "couronnes_yolo11n.onnx"; shutil.copy2(src, cible); src.unlink()
        mp, mo = YOLO(str(w)), YOLO(str(cible), task="detect")
        for f in ech:
            a = mp.predict(str(f), imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes.xyxy.numpy()
            b = mo.predict(str(f), imgsz=640, conf=0.25, device="cpu", verbose=False)[0].boxes.xyxy.numpy()
            nb.append((len(a), len(b)))
            if len(a) and len(b):
                ecarts.append(float(iou(a, b).max(1).min()))
    else:
        import torch
        m = frcnn_modele(False); m.load_state_dict(torch.load(MOD / "frcnn_mnv3_best.pt", map_location="cpu", weights_only=True)); m.eval()
        cible = dest / "couronnes_frcnn_mnv3.onnx"
        lire = lambda f: torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)
        torch.onnx.export(m, ([lire(ech[0])],), str(cible), opset_version=17, input_names=["image"], output_names=["boxes", "labels", "scores"], dynamo=False)
        sess0 = ort.InferenceSession(str(cible), providers=["CPUExecutionProvider"])
        for f in ech:
            x = lire(f)
            with torch.inference_mode():
                o = m([x])[0]
            r = sess0.run(None, {"image": x.numpy()})
            a = o["boxes"][o["scores"] >= 0.25].numpy(); b = r[0][r[2] >= 0.25]
            nb.append((len(a), len(b)))
            if len(a) and len(b):
                ecarts.append(float(iou(a, b).max(1).min()))
    sess = ort.InferenceSession(str(cible), providers=["CPUExecutionProvider"])
    info = {"modele": best, "fichier": str(cible.relative_to(ROOT)), "sha256": sha256(cible), "taille_mo": round(cible.stat().st_size / 2**20, 2),
            "seuil_score_valide": seuil,
            "interface_onnx": {"entrees": [(i.name, i.shape, i.type) for i in sess.get_inputs()], "sorties": [(o.name, o.shape, o.type) for o in sess.get_outputs()]},
            "controle_equivalence_pt_onnx": {"tuiles_validation": len(ech), "meme_nombre_boites": sum(x == y for x, y in nb),
                                             "iou_min_entre_boites_appariees": min(ecarts) if ecarts else None, "seuil_controle": 0.25}}
    (dest / "export.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    print(json.dumps(info, indent=1, default=str))


if __name__ == "__main__":
    {"preparer": preparer, "reference": reference, "yolo": yolo, "frcnn": frcnn, "yolo_max": yolo_max, "frcnn_max": frcnn_max, "evaluer": evaluer,
     "figures": figures, "exporter": exporter, "frcnn_predire": frcnn_predire_checkpoint}[sys.argv[1]]()
