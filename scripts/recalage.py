"""OLV-6 — recalage entre dates (fiche §1.3.4 : « optimiser en premier le recalage »).

1. Erreur de recalage observée : pour chaque arbre, décalage 2019→2021 estimé par corrélation de phase (FFT, fenêtre de Hann,
   affinement sous-pixel parabolique) sur une fenêtre de 512×512 px (256 m) centrée sur l'arbre, en niveaux de gris.
   Les petites fenêtres (64 px) échouent : la plantation en grille fait accrocher la corrélation sur un arbre voisin.
   Une estimation est jugée fiable si le pic de corrélation dépasse 0,08.
   Échantillon : 6 000 négatifs d'entraînement (référence) + tous les arbres test.
2. Sensibilité : les patches 2021 du test sont ré-extraits du raster avec un décalage de d ∈ {1, 2, 3, 4} px (0,5 à 2 m) dans
   une direction aléatoire par arbre ; PR-AUC et nombre d'alertes de l'ensemble v2 (ONNX), seuil figé.
3. Correction : les patches 2021 du test sont ré-extraits à la position corrigée par le décalage estimé (arrondi au pixel).
4. Garde-fou G5 : estimation fiable et décalage > 1 px → « décalage détecté » ; pic < 0,08 → « recalage non vérifiable ».
Sortie : outputs/runs/improved_v1/experiments/recalage/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import rasterio
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_improved as ti  # noqa: E402

OUT = ti.RUN / "experiments" / "recalage"
OUT.mkdir(parents=True, exist_ok=True)
ONNX = ti.RUN / "experiments" / "onnx"
W = 512
PEAK_MIN = 0.08


from olv6_inference import gray, phase_shift, windows  # noqa: E402  (implémentation commune)


def ens_scores(a19, a21, mean, std):
    so = ort.SessionOptions(); so.intra_op_num_threads = 8
    sess = [ort.InferenceSession(str(ONNX / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"]) for k in range(5)]
    out = []
    for lo in range(0, len(a19), 2048):
        a = ((a19[lo:lo + 2048].astype(np.float32) / 255 - mean) / std).astype(np.float32)
        b = ((a21[lo:lo + 2048].astype(np.float32) / 255 - mean) / std).astype(np.float32)
        out.append(np.mean([1 / (1 + np.exp(-s.run(None, {"patch_2019": a, "patch_2021": b})[0])) for s in sess], 0))
    return np.concatenate(out)


def main():
    rng = np.random.default_rng(ti.SEED)
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    qc = pd.read_csv(ti.PROC / "oqds_qc_all.csv", usecols=["row", "col"])
    frame["row"], frame["col"] = qc.row.to_numpy()[frame.patch_index], qc["col"].to_numpy()[frame.patch_index]
    tst = frame[frame.split == "test"].reset_index(drop=True)
    trn = frame[(frame.split == "train") & (frame.target == 0)].sample(6000, random_state=ti.SEED).reset_index(drop=True)
    ck = torch.load(ti.MODELS / "siamese_ensemble_best.pt", weights_only=False)
    mean = ck["rgb_mean"].reshape(1, 3, 1, 1).astype(np.float32); std = ck["rgb_std"].reshape(1, 3, 1, 1).astype(np.float32)
    thr = float(ck["thresholds"]["f1_opt"]); y = tst.target.to_numpy()

    with rasterio.open(ti.RAW / "raster_data" / "2019_WV2_RGB.tif") as s:
        r19 = s.read([1, 2, 3])
    with rasterio.open(ti.RAW / "raster_data" / "2021_WV2_RGB.tif") as s:
        r21 = s.read([1, 2, 3])

    # 1. erreur de recalage observée
    rows_shift = []
    cache = OUT / "decalages_estimes.csv"
    if cache.exists():   # partie 1 déjà calculée : on réutilise les décalages estimés
        prev = pd.read_csv(cache)
        for name, d in (("train_negatifs", trn), ("test", tst)):
            m = prev[prev.groupe == name].set_index("tree_id").loc[d.tree_id]
            for c in ("dy", "dx", "shift_px", "peak"):
                d[c] = m[c].to_numpy()
    for name, d in (() if cache.exists() else (("train_negatifs", trn), ("test", tst))):
        rr, cc = d.row.to_numpy(int), d["col"].to_numpy(int)
        dy, dx, pk = (np.empty(len(d)) for _ in range(3))
        for lo in range(0, len(d), 96):
            sl = slice(lo, lo + 96)
            dy[sl], dx[sl], pk[sl] = phase_shift(gray(windows(r19, rr[sl], cc[sl], W)), gray(windows(r21, rr[sl], cc[sl], W)))
        d["dy"], d["dx"], d["shift_px"], d["peak"] = dy, dx, np.hypot(dy, dx), pk
        rows_shift.append(d.assign(groupe=name)[["tree_id", "groupe", "target", "dy", "dx", "shift_px", "peak"]])
    sh = pd.read_csv(cache) if cache.exists() and not rows_shift else pd.concat(rows_shift)
    sh.to_csv(cache, index=False)
    desc = []
    for (g, t), s0 in sh.groupby(["groupe", "target"]):
        s = s0[s0.peak >= PEAK_MIN]
        desc.append({"groupe": g, "positif": int(t), "n": len(s0), "part_fiable": len(s) / len(s0), "mediane_px": s.shift_px.median(),
                     "p90_px": s.shift_px.quantile(.9), "p99_px": s.shift_px.quantile(.99),
                     "part_sup_1px": (s.shift_px > 1).mean(), "part_sup_2px": (s.shift_px > 2).mean(),
                     "dy_median": s.dy.median(), "dx_median": s.dx.median()})
    desc = pd.DataFrame(desc); desc.to_csv(OUT / "erreur_recalage.csv", index=False); print(desc.round(3).to_string())

    # 2. sensibilité à un décalage simulé + 3. correction
    rr, cc = tst.row.to_numpy(int), tst["col"].to_numpy(int)
    a19 = windows(r19, rr, cc, 32)
    res = []
    def record(name, a21):
        s = ens_scores(a19, a21, mean, std)
        res.append({"condition": name, "pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
                    "alertes": int((s >= thr).sum()), "vp": int(((s >= thr) & (y == 1)).sum())})
        print(res[-1], flush=True)
        return s
    s_ref = record("référence (patches d'origine)", windows(r21, rr, cc, 32))
    for d in (1, 2, 3, 4):
        ang = rng.uniform(0, 2 * np.pi, len(tst))
        dr, dc = np.rint(d * np.sin(ang)).astype(int), np.rint(d * np.cos(ang)).astype(int)
        record(f"décalage simulé {d} px ({d / 2:g} m)", windows(r21, rr, cc, 32, dr, dc))
    dr, dc = np.rint(tst.dy.to_numpy()).astype(int), np.rint(tst.dx.to_numpy()).astype(int)
    ok = (tst.peak.to_numpy() >= PEAK_MIN) & (tst.shift_px.to_numpy() > 0.5)
    s_cor = record("recalage corrigé (estimations fiables > 0,5 px)", windows(r21, rr, cc, 32, np.where(ok, dr, 0), np.where(ok, dc, 0)))
    pd.DataFrame(res).to_csv(OUT / "sensibilite_recalage.csv", index=False)

    # 4. garde-fou G5
    fiable = tst.peak.to_numpy() >= PEAK_MIN
    flag = fiable & (tst.shift_px.to_numpy() > 1)
    pred = s_ref >= thr
    g = {"G5_regle": "pic >= 0,08 et decalage > 1 px", "arbres_signales": int(flag.sum()), "part_test": float(flag.mean()),
         "arbres_recalage_non_verifiable": int((~fiable).sum()), "part_non_verifiable": float((~fiable).mean()),
         "precision_alertes_non_verifiables": float(y[pred & ~fiable].mean()) if (pred & ~fiable).any() else None,
         "corrections_appliquees": int(ok.sum()),
         "positifs_signales": int(y[flag].sum()), "alertes_signalees": int((pred & flag).sum()),
         "precision_alertes_signalees": float(y[pred & flag].mean()) if (pred & flag).any() else None,
         "precision_alertes_autres": float(y[pred & ~flag].mean()),
         "decisions_modifiees_par_correction": int(((s_cor >= thr) != pred).sum())}
    (OUT / "garde_fou_G5.json").write_text(json.dumps(g, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(g, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
