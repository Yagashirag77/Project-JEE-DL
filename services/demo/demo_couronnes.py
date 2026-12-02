"""Démonstration bout en bout du parcours « Détection des oliviers » : navigateur simulé → Spring Boot → FastAPI → ONNX.

    python services/demo/demo_couronnes.py --api http://localhost:8080 [--sortie outputs/integration_yolo/demo_couronnes.json]

Utilise une photo drone ENTIÈRE d'OliveTreeCrownsDb (bande Validation, déjà vue lors de la sélection du modèle) :
c'est un test de FONCTIONNEMENT de la chaîne, pas une mesure de performance. Vérifie aussi qu'une image incompatible est
refusée sans couronne, et que l'analyse temporelle reste disponible.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
DB = next((ROOT / "data" / "crownsdb").glob("*/OliveTreeCrownsDb"))


def photo_validation():
    p = pd.read_csv(ROOT / "outputs/detection_couronnes/partitions/partition_6x6.csv")
    ph = p[p.split == "val"].photo_source.value_counts().index[0]
    img = next((DB / "1x1" / "Images").glob(f"{ph}.*"))
    y = np.loadtxt(next((DB / "1x1").rglob(f"{ph}.txt")), ndmin=2)
    W, H = 5472, 3648
    return img, np.c_[(y[:, 1] - y[:, 3] / 2) * W, (y[:, 2] - y[:, 4] / 2) * H, (y[:, 1] + y[:, 3] / 2) * W, (y[:, 2] + y[:, 4] / 2) * H]


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter)


def attendre(api, did, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        d = requests.get(f"{api}/api/detections-couronnes/{did}").json()
        if d["statut"] in ("TERMINEE", "ECHEC"):
            return d
        time.sleep(2)
    raise TimeoutError(did)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--sortie", default=str(ROOT / "outputs/integration_yolo/demo_couronnes.json"))
    a = ap.parse_args()
    bilan = {"mention": "Test de fonctionnement sur une photo déjà vue (bande Validation) : pas une mesure de performance."}
    img, G = photo_validation()
    t0 = time.time()
    with open(img, "rb") as f:
        r = requests.post(f"{a.api}/api/detections-couronnes", files={"fichier": (img.name, f, "image/jpeg")},
                          data={"libelle": "Démo bout en bout"})
    assert r.status_code == 202, r.text
    d = attendre(a.api, r.json()["id"])
    assert d["statut"] == "TERMINEE", d
    c = requests.get(f"{a.api}/api/detections-couronnes/{d['id']}/couronnes").json()
    B = np.array([[x["x1"], x["y1"], x["x2"], x["y2"]] for x in c["couronnes"]])
    M = iou(B, G)
    vp = int((M.max(0) >= 0.5).sum())
    Mb = iou(B, B); np.fill_diagonal(Mb, 0)
    csv = requests.get(f"{a.api}/api/detections-couronnes/{d['id']}/export.csv")
    apercu = requests.get(f"{a.api}/api/detections-couronnes/{d['id']}/apercu")
    gj = requests.get(f"{a.api}/api/detections-couronnes/{d['id']}/export.geojson")
    bilan["photo_entiere"] = {
        "image": img.name, "statut_compatibilite": d["statutCompatibilite"], "gsd_cm": d["gsdCm"], "tuiles": d["nbTuiles"],
        "couronnes_detectees": d["nbCouronnes"], "couronnes_annotees": len(G), "annotees_retrouvees_iou50": vp,
        "paires_iou_sup_0_5": int((Mb > 0.5).sum() / 2), "seuil": d["seuil"], "confiance_moyenne": d["confianceMoyenne"],
        "duree_fastapi_s": d["dureeS"], "duree_totale_s": round(time.time() - t0, 1),
        "export_csv_lignes": len([l for l in csv.text.splitlines() if l and not l.startswith("#")]) - 1,
        "apercu": apercu.headers.get("Content-Type"), "export_geojson_statut": gj.status_code,
        "historique": len(requests.get(f"{a.api}/api/detections-couronnes").json())}
    # image incompatible (OQDS, satellite 0,5 m) : refus, aucune couronne
    oqds = ROOT / "data/raw/repository/raster_data/2019_WV2_RGB.tif"
    if oqds.exists():
        r = requests.post(f"{a.api}/api/detections-couronnes/reference", json={"chemin": str(oqds), "libelle": "Satellite (doit être refusé)"})
        bilan["image_incompatible"] = {k: r.json().get(k) for k in ("statut", "erreurType", "erreurMessage", "nbCouronnes")}
    # parcours distinct : l'analyse temporelle reste servie
    e = requests.get(f"{a.api}/api/inference/etat").json()
    bilan["analyse_temporelle"] = {"joignable": e.get("joignable"), "seuil_siamese": (e.get("modele") or {}).get("seuil"),
                                   "nb_onnx": len((e.get("modele") or {}).get("onnx", []))}
    Path(a.sortie).parent.mkdir(parents=True, exist_ok=True)
    Path(a.sortie).write_text(json.dumps(bilan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(bilan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
