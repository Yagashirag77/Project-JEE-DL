"""OLV-6 — Vérification finale de la partie Deep Learning (lecture seule, aucun entraînement).

    python scripts/verification_dl_finale.py

Contrôles, écrits dans outputs/deep_learning_final/verification/ :
  1. empreintes sha256 des checkpoints, exports ONNX, normalisations et seuils des deux modèles retenus ;
  2. Siamese CNN v2 : cohérence checkpoint ↔ frozen_choices ↔ normalisation ↔ calibration des garde-fous ;
     ré-inférence PyTorch (checkpoint) ET ONNX Runtime sur les 10 205 arbres du Test historique (patches déjà extraits),
     comparée aux scores sauvegardés, puis métriques recalculées et comparées au tableau officiel ;
  3. modèles de référence OQDS : métriques recalculées depuis leurs prédictions sauvegardées ;
  4. détecteurs de couronnes : métriques Validation/Test recalculées depuis les prédictions sauvegardées avec le même
     évaluateur ; concordance de l'ONNX YOLO11n (prétraitement du service) avec le modèle PyTorch, sur les mêmes tuiles ;
  5. versions des bibliothèques.
Aucun fichier existant n'est modifié ; aucun seuil n'est choisi ici.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "deep_learning_final" / "verification"
OUT.mkdir(parents=True, exist_ok=True)
RUN = ROOT / "outputs" / "runs" / "improved_v1"
CMP = ROOT / "outputs" / "comparaison_finale_oqds"
DC = ROOT / "outputs" / "detection_couronnes"
TOL = 1e-6
controles: list[dict] = []


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ctrl(famille, nom, attendu, obtenu, ok, detail=""):
    controles.append({"famille": famille, "controle": nom, "attendu": attendu, "obtenu": obtenu,
                      "resultat": "OK" if ok else "ECART", "detail": detail})
    print(f"[{'OK' if ok else 'ECART'}] {famille} | {nom} | attendu {attendu} | obtenu {obtenu} {detail}", flush=True)


def metriques(y, s, seuil):
    yp = (s >= seuil).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / len(y), "precision": p, "rappel": r, "f1": 2 * p * r / max(p + r, 1e-12),
            "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s), "tn": tn, "fp": fp, "fn": fn, "tp": tp}


# ============================================================================ 1. empreintes
def empreintes():
    fichiers = {
        "siamese_v2": [RUN / "models" / "siamese_ensemble_best.pt", RUN / "models" / "rgb_normalization_train_only.npz",
                       RUN / "results" / "frozen_choices.json", RUN / "experiments" / "fiche" / "garde_fous_resume.json",
                       *[RUN / "models" / f"v2_p32_bce_seed{k}.pt" for k in range(5)],
                       *[RUN / "experiments" / "onnx" / f"siamese_v2_seed{k}.onnx" for k in range(5)]],
        "siamese_initial_etape1": [ROOT / "outputs" / "models" / "siamese_cnn_best.pt",
                                   ROOT / "outputs" / "models" / "rgb_normalization_train_only.npz"],
        "references_etape1": [ROOT / "outputs" / "models" / n for n in
                              ("threshold.joblib", "cusum.joblib", "isolation_forest.joblib", "numeric_scaler.joblib",
                               "tcn_best.pt", "tcn_scaler_train_only.joblib")],
        "yolo11n": [DC / "modeles" / "yolo11n" / "weights" / "best.pt", DC / "export_onnx" / "couronnes_yolo11n.onnx",
                    DC / "export_onnx" / "export.json", DC / "resultats" / "seuils_valides.json"],
        "faster_rcnn": [DC / "modeles" / "frcnn_mnv3_best.pt"],
    }
    rows = []
    for modele, liste in fichiers.items():
        for p in liste:
            rows.append({"modele": modele, "fichier": str(p.relative_to(ROOT)).replace("\\", "/"), "existe": p.exists(),
                         "taille_octets": p.stat().st_size if p.exists() else None, "sha256": sha(p) if p.exists() else None,
                         "modifie_le": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)) if p.exists() else None})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "empreintes_artefacts.csv", index=False)
    ctrl("artefacts", "fichiers présents", len(df), int(df.existe.sum()), bool(df.existe.all()))
    exp = json.loads((DC / "export_onnx" / "export.json").read_text(encoding="utf-8"))
    s = df.set_index("fichier").sha256
    ctrl("yolo11n", "sha256 ONNX = export.json", exp["sha256"][:12], s["outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx"][:12],
         exp["sha256"] == s["outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx"])
    return df


# ============================================================================ 2. Siamese v2
def siamese_v2():
    import onnxruntime as ort
    import torch
    from torch import nn

    def conv_block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

    class SiameseV2(nn.Module):  # copie conforme de scripts/train_improved.py (import évité : effets de bord)
        def __init__(self, width=16, dropout=0.3):
            super().__init__()
            self.encoder = nn.Sequential(conv_block(3, width), nn.MaxPool2d(2), conv_block(width, width * 2), nn.MaxPool2d(2),
                                         conv_block(width * 2, width * 4), nn.AdaptiveAvgPool2d(1))
            d = width * 4
            self.head = nn.Sequential(nn.Linear(d * 3, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

        def forward(self, a, b):
            za, zb = self.encoder(a).flatten(1), self.encoder(b).flatten(1)
            return self.head(torch.cat([torch.abs(za - zb), za * zb, zb - za], 1)).squeeze(1)

    ck = torch.load(RUN / "models" / "siamese_ensemble_best.pt", weights_only=False, map_location="cpu")
    fz = json.loads((RUN / "results" / "frozen_choices.json").read_text(encoding="utf-8"))
    cal = json.loads((RUN / "experiments" / "fiche" / "garde_fous_resume.json").read_text(encoding="utf-8"))
    nz = np.load(RUN / "models" / "rgb_normalization_train_only.npz")
    seuil = float(ck["thresholds"]["f1_opt"])
    ctrl("siamese_v2", "seuil checkpoint = frozen_choices", fz["ensemble_thresholds"]["f1_opt"], seuil,
         abs(seuil - fz["ensemble_thresholds"]["f1_opt"]) < 1e-12)
    ctrl("siamese_v2", "seuil checkpoint = calibration garde-fous", cal["seuil"], seuil, abs(seuil - float(cal["seuil"])) < 1e-9)
    ctrl("siamese_v2", "configuration = v2_p32_bce", fz["chosen_config"]["name"], ck["config"].get("name"),
         ck["config"].get("name") == fz["chosen_config"]["name"])
    ctrl("siamese_v2", "normalisation checkpoint = npz Train-only", np.round(nz["mean"], 6).tolist(), np.round(ck["rgb_mean"], 6).tolist(),
         np.allclose(nz["mean"], ck["rgb_mean"], atol=1e-6) and np.allclose(nz["std"], ck["rgb_std"], atol=1e-6))
    ctrl("siamese_v2", "nombre de graines", 5, len(ck["state_dicts"]), len(ck["state_dicts"]) == 5)

    frame = pd.read_csv(ROOT / "data" / "processed" / "oqds_features_splits.csv")
    test = frame[frame.split == "test"].reset_index(drop=True)
    pred = pd.read_csv(RUN / "results" / "test_predictions.csv")
    ctrl("siamese_v2", "ordre des arbres Test = prédictions sauvegardées", len(pred), len(test),
         len(pred) == len(test) and np.array_equal(pred.tree_id.to_numpy(float), test.tree_id.to_numpy(float)))
    idx = test.patch_index.to_numpy(int)
    a19 = np.load(ROOT / "data" / "processed" / "runs" / "improved_v1" / "oqds_rgb32_2019.npy", mmap_mode="r")[idx]
    a21 = np.load(ROOT / "data" / "processed" / "runs" / "improved_v1" / "oqds_rgb32_2021.npy", mmap_mode="r")[idx]
    mean = ck["rgb_mean"].reshape(1, 3, 1, 1).astype(np.float32); std = ck["rgb_std"].reshape(1, 3, 1, 1).astype(np.float32)
    u = ((a19.astype(np.float32) / 255 - mean) / std).astype(np.float32)
    v = ((a21.astype(np.float32) / 255 - mean) / std).astype(np.float32)
    torch.set_num_threads(8)
    s_pt, s_ox = [], []
    for k, sd in enumerate(ck["state_dicts"]):
        m = SiameseV2(ck["config"].get("width", 16), ck["config"].get("dropout", 0.3)); m.load_state_dict(sd); m.eval()
        with torch.inference_mode():
            s_pt.append(np.concatenate([torch.sigmoid(m(torch.from_numpy(u[i:i + 2048]), torch.from_numpy(v[i:i + 2048]))).numpy()
                                        for i in range(0, len(u), 2048)]))
        so = ort.SessionOptions(); so.intra_op_num_threads = 8
        sess = ort.InferenceSession(str(RUN / "experiments" / "onnx" / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"])
        s_ox.append(np.concatenate([1 / (1 + np.exp(-sess.run(None, {"patch_2019": u[i:i + 2048], "patch_2021": v[i:i + 2048]})[0]))
                                    for i in range(0, len(u), 2048)]))
        ecart_seed = float(np.abs(s_pt[-1] - pred[f"score_seed{k}"].to_numpy()).max())
        ctrl("siamese_v2", f"PyTorch graine {k} = scores sauvegardés (écart max)", "< 1e-5", f"{ecart_seed:.2e}", ecart_seed < 1e-5)
    e_pt, e_ox = np.mean(s_pt, 0), np.mean(s_ox, 0)
    sauv = pred.score_ensemble.to_numpy()
    d1, d2 = float(np.abs(e_pt - sauv).max()), float(np.abs(e_ox - e_pt).max())
    ctrl("siamese_v2", "ensemble PyTorch = scores sauvegardés (écart max)", "< 1e-5", f"{d1:.2e}", d1 < 1e-5)
    ctrl("siamese_v2", "ensemble ONNX = ensemble PyTorch (écart max)", "< 1e-5", f"{d2:.2e}", d2 < 1e-5)
    dec = int(((e_ox >= seuil) != (sauv >= seuil)).sum())
    ctrl("siamese_v2", "décisions ONNX différentes au seuil 0,7185", 0, dec, dec == 0)
    y = pred.y_true.to_numpy(int)
    m_ox = metriques(y, e_ox, seuil)
    t1 = pd.read_csv(CMP / "tableau_1_officiel_test_complet.csv").set_index("modele").loc["Siamese CNN v2 (ensemble 5 graines)"]
    for k in ("accuracy", "precision", "rappel", "f1", "roc_auc", "pr_auc"):
        ctrl("siamese_v2", f"Test {k} (ONNX recalculé vs tableau 1)", round(float(t1[k]), 6), round(float(m_ox[k]), 6),
             abs(float(t1[k]) - float(m_ox[k])) < 1e-4)
    pd.DataFrame({"tree_id": pred.tree_id, "y_true": y, "score_sauvegarde": sauv, "score_pytorch": e_pt, "score_onnx": e_ox}) \
        .to_csv(OUT / "siamese_v2_reinference_test.csv.gz", index=False, compression="gzip")
    return {k: (float(v) if not isinstance(v, (np.integer,)) else int(v)) for k, v in m_ox.items()}


# ============================================================================ 3. références OQDS
def references_oqds():
    p = pd.read_csv(ROOT / "outputs" / "results" / "test_predictions_all_models.csv")
    noms = {"threshold": "Intensity Change (seuil)", "cusum": "CUSUM", "isolation_forest": "Isolation Forest", "tcn": "TCN",
            "siamese_cnn": "Siamese CNN initial"}
    t1 = pd.read_csv(CMP / "tableau_1_officiel_test_complet.csv").set_index("modele")
    out = {}
    for code, nom in noms.items():
        d = p[p.model == code]
        seuil = float(t1.loc[nom, "seuil"])
        m = metriques(d.y_true.to_numpy(int), d.score.to_numpy(float), seuil)
        ok = all(abs(float(t1.loc[nom, k]) - float(m[k])) < 1e-6 for k in ("accuracy", "precision", "rappel", "f1", "roc_auc", "pr_auc"))
        ctrl("oqds_references", f"{nom} : 6 métriques recalculées = tableau 1", f"PR-AUC {t1.loc[nom, 'pr_auc']:.4f}",
             f"PR-AUC {m['pr_auc']:.4f}", ok, f"(n={len(d)})")
        out[nom] = m
    return out


# ============================================================================ 4. couronnes
def couronnes():
    import couronnes_entrainement as ce
    import couronnes_inference as ci
    cmp = pd.read_csv(DC / "resultats" / "comparaison_test.csv").set_index("modele")
    seuils = json.loads((DC / "resultats" / "seuils_valides.json").read_text(encoding="utf-8"))
    res = {}
    Gv, pv = ce.verites("val"); Gt, pt = ce.verites("test")
    for nom in ("reference", "yolo11n", "frcnn_mnv3"):
        Pv = ce.charger_predictions(nom, "val", list(Gv)); Pt = ce.charger_predictions(nom, "test", list(Gt))
        ev, et = ce.evaluer_predictions(Pv, Gv), ce.evaluer_predictions(Pt, Gt)
        s = seuils["modeles"][nom]["au_seuil_f1"]["seuil_score"]
        prf = ce.prf_au_seuil(Pt, Gt, s)
        for k_cmp, val in (("val_map50_95", ev["map50_95"]), ("test_map50", et["map50"]), ("test_map50_95", et["map50_95"]),
                           ("test_precision", prf["precision"]), ("test_rappel", prf["rappel"]), ("test_f1", prf["f1"])):
            ctrl("couronnes", f"{nom} {k_cmp} recalculé = comparaison_test.csv", round(float(cmp.loc[nom, k_cmp]), 6), round(val, 6),
                 abs(float(cmp.loc[nom, k_cmp]) - val) < 1e-9)
        res[nom] = {"val": ev, "test": et, "test_seuil": prf}
    # ONNX (prétraitement du service) vs PyTorch, sur les mêmes tuiles Validation puis Test
    mod = ci.charger_modele(threads=8)
    ctrl("yolo11n", "seuil export.json = seuils_valides.json", seuils["modeles"]["yolo11n"]["au_seuil_f1"]["seuil_score"], mod.seuil,
         abs(mod.seuil - seuils["modeles"]["yolo11n"]["au_seuil_f1"]["seuil_score"]) < 1e-12)
    from PIL import Image
    for split, G, p in (("val", Gv, pv), ("test", Gt, pt)):
        P = {}
        t0 = time.perf_counter()
        for _, r in p.iterrows():
            rgb = np.asarray(Image.open(ce.chemin_image(r)).convert("RGB"))
            b, s = ci.detecter_tuile(mod, rgb)
            P[r.fichier] = (np.asarray(b, float).reshape(-1, 4), np.asarray(s, float))
        ms = 1000 * (time.perf_counter() - t0) / len(p)
        e = ce.evaluer_predictions(P, G); prf = ce.prf_au_seuil(P, G, mod.seuil)
        ref = res["yolo11n"]["val" if split == "val" else "test"]
        ctrl("yolo11n", f"{split} : mAP50-95 ONNX (service) vs PyTorch", round(ref["map50_95"], 4), round(e["map50_95"], 4),
             abs(ref["map50_95"] - e["map50_95"]) < 0.005, f"(F1 ONNX {prf['f1']:.4f}, {ms:.1f} ms/tuile lecture+inférence)")
        res[f"yolo11n_onnx_{split}"] = {**e, **prf, "ms_par_tuile_lecture_inference": ms}
    return res


# ============================================================================ 5. versions
def versions():
    paquets = ["torch", "torchvision", "onnx", "onnxruntime", "ultralytics", "numpy", "pandas", "scikit-learn", "rasterio",
               "geopandas", "opencv-python", "Pillow", "scipy", "matplotlib", "optuna", "pyproj"]
    v = {"python": sys.version.split()[0], "plateforme": platform.platform(), "processeur": platform.processor()}
    for p in paquets:
        try:
            v[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            v[p] = None
    (OUT / "versions_environnement.json").write_text(json.dumps(v, indent=2, ensure_ascii=False), encoding="utf-8")
    return v


def main():
    t0 = time.time()
    empreintes()
    r = {"versions": versions(), "siamese_v2_test_onnx": siamese_v2(), "references_oqds": references_oqds(), "couronnes": couronnes()}
    df = pd.DataFrame(controles)
    df.to_csv(OUT / "controles.csv", index=False)
    r["bilan"] = {"controles": len(df), "ok": int((df.resultat == "OK").sum()), "ecarts": int((df.resultat != "OK").sum()),
                  "duree_s": round(time.time() - t0, 1), "date": time.strftime("%Y-%m-%d %H:%M")}
    (OUT / "verification.json").write_text(json.dumps(r, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps(r["bilan"], ensure_ascii=False))


if __name__ == "__main__":
    main()
