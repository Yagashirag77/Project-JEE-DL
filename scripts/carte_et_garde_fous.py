"""OLV-6 — carte des alertes (livrable « carte des évolutions ») et seuils de non-déploiement (socle A1.6).

Carte : position des 71 956 arbres (partitions) et décisions du Siamese v2 (ensemble, seuil figé sur validation)
sur les 10 205 arbres test, avec un zoom sur la zone test la plus riche en disparitions.

Garde-fous : règles définies et calibrées UNIQUEMENT sur Train/Validation, puis appliquées au test (rétrospectif) :
  G1 qualité d'image   : fraction de pixels noirs > 20 % à l'une des deux dates → « image non exploitable ».
  G2 écart radiométrique : décalage médian de luminance 2019→2021 du bloc hors de l'intervalle [p1 ; p99] des blocs
                           d'entraînement → bloc « acquisition atypique ».
  G3 faible confiance   : score dans la bande d'incertitude autour du seuil, de largeur fixée pour contenir 10 % des
                           arbres de validation les plus proches du seuil → « à vérifier » (pas d'alerte automatique).
  G4 dérive du lot      : taux d'alerte du lot (une acquisition) hors de [taux_val / 3 ; 2 × taux_val] → lot suspendu.
  G2 et G4 sont aussi évalués au niveau du lot entier sur les 10 scénarios de perturbation synthétique
  (robustesse_perturbations.csv) : un garde-fou utile doit suspendre les lots où le modèle se dégrade.
Sortie : outputs/runs/improved_v1/experiments/fiche/ (garde_fous_*.csv, carte_alertes.png)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_improved as ti  # noqa: E402

OUT = ti.RUN / "experiments" / "fiche"
OUT.mkdir(parents=True, exist_ok=True)
ONNX = ti.RUN / "experiments" / "onnx"


def luminance(arr, idx):
    out = np.empty(len(idx))
    w = np.array([0.299, 0.587, 0.114]).reshape(1, 3, 1, 1)
    for lo in range(0, len(idx), 8192):
        z = arr[idx[lo:lo + 8192]].astype(np.float32)
        out[lo:lo + 8192] = (z * w).sum(1).mean((1, 2))
    return out


def ensemble_scores(a19, a21, idx, mean, std):
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = [ort.InferenceSession(str(ONNX / f"siamese_v2_seed{k}.onnx"), so, providers=["CPUExecutionProvider"]) for k in range(5)]
    out = []
    for lo in range(0, len(idx), 2048):
        j = idx[lo:lo + 2048]
        a = ((a19[j].astype(np.float32) / 255 - mean) / std).astype(np.float32)
        b = ((a21[j].astype(np.float32) / 255 - mean) / std).astype(np.float32)
        out.append(np.mean([1 / (1 + np.exp(-s.run(None, {"patch_2019": a, "patch_2021": b})[0])) for s in sess], 0))
    return np.concatenate(out)


def perturbation_guardrails(tst, a19, a21, g2_lo, g2_hi, g4_lo, g4_hi):
    idx = tst.patch_index.to_numpy(int); n = len(idx)
    A = torch.from_numpy(a19[idx].astype(np.float32) / 255); B = torch.from_numpy(a21[idx].astype(np.float32) / 255)
    g = torch.Generator().manual_seed(ti.SEED)
    def shadow(x):
        x = x.clone(); H = x.shape[-1]; k = torch.randint(0, 4, (n,), generator=g)
        mask = torch.zeros(n, 1, H, H); mask[:, :, :, : H // 2] = 1
        for kk in range(4):
            mask[k == kk] = torch.rot90(mask[k == kk], kk, (-2, -1))
        return x * (1 - 0.5 * mask)
    def occlude(x):
        x = x.clone(); H = x.shape[-1]
        r = torch.randint(0, H - 10, (n,), generator=g); c = torch.randint(0, H - 10, (n,), generator=g)
        for i in range(n):
            x[i, :, r[i]:r[i] + 10, c[i]:c[i] + 10] = 0
        return x
    def border(x):
        x = x.clone(); x[..., :6, :] = 0; x[..., :, :6] = 0; return x
    conds = {"référence": (lambda a: a, lambda b: b),
             "2021 plus sombre (×0,8)": (lambda a: a, lambda b: (b * 0.8).clamp(0, 1)),
             "2021 plus claire (×1,2)": (lambda a: a, lambda b: (b * 1.2).clamp(0, 1)),
             "2019 et 2021 ×0,8 (contrôle)": (lambda a: (a * 0.8).clamp(0, 1), lambda b: (b * 0.8).clamp(0, 1)),
             "gamma 2021 = 1,25": (lambda a: a, lambda b: b ** 1.25),
             "contraste 2021 ×0,7": (lambda a: a, lambda b: ((b - b.mean((1, 2, 3), keepdim=True)) * 0.7 + b.mean((1, 2, 3), keepdim=True)).clamp(0, 1)),
             "ombre portée sur 2021": (lambda a: a, shadow),
             "zone masquée 10×10 sur 2021": (lambda a: a, occlude),
             "bord noir 6 px sur 2021": (lambda a: a, border),
             "ombre portée sur 2019": (shadow, lambda b: b)}
    w = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    rob = pd.read_csv(ti.RUN / "experiments" / "complementaires" / "robustesse_perturbations.csv").set_index("condition")
    rows = []
    for name, (fa, fb) in conds.items():
        a, b = fa(A), fb(B)
        dl = ((b * w).sum(1).mean((1, 2)) - (a * w).sum(1).mean((1, 2))).numpy() * 255
        blocks = pd.Series(dl).groupby(tst.spatial_block.to_numpy()).median()
        black = torch.maximum((a.sum(1) == 0).float().mean((1, 2)), (b.sum(1) == 0).float().mean((1, 2))).numpy()
        rate = rob.loc[name, "alertes"] / n
        g2_blocks = float(((blocks < g2_lo) | (blocks > g2_hi)).mean())
        rows.append({"condition": name, "pr_auc": rob.loc[name, "pr_auc"], "alertes": int(rob.loc[name, "alertes"]),
                     "taux_alerte": rate, "dlum_median_lot": float(np.median(dl)), "part_blocs_G2": g2_blocks,
                     "part_arbres_G1": float((black > 0.2).mean()),
                     "G2_lot": g2_blocks > 0.5, "G4_lot": not (g4_lo <= rate <= g4_hi)})
    d = pd.DataFrame(rows); d["lot_suspendu"] = d.G2_lot | d.G4_lot
    d.to_csv(OUT / "garde_fous_perturbations.csv", index=False); print(d.round(3).to_string())


def main():
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    a19 = np.load(ti.RUN_DATA / "oqds_rgb32_2019.npy", mmap_mode="r")
    a21 = np.load(ti.RUN_DATA / "oqds_rgb32_2021.npy", mmap_mode="r")
    ck = torch.load(ti.MODELS / "siamese_ensemble_best.pt", weights_only=False)
    mean = ck["rgb_mean"].reshape(1, 3, 1, 1).astype(np.float32); std = ck["rgb_std"].reshape(1, 3, 1, 1).astype(np.float32)
    thr = float(ck["thresholds"]["f1_opt"])
    idx = frame.patch_index.to_numpy(int)
    frame["dlum"] = luminance(a21, idx) - luminance(a19, idx)
    frame["black_max"] = frame[["rgb_black_fraction_2019", "rgb_black_fraction_2021"]].max(axis=1)

    val = frame[frame.split == "val"].copy()
    tst = frame[frame.split == "test"].copy()
    val["score"] = ensemble_scores(a19, a21, val.patch_index.to_numpy(int), mean, std)
    pred = pd.read_csv(ti.RESULTS / "test_predictions.csv")
    tst["score"] = pred.set_index("tree_id").loc[tst.tree_id, "score_ensemble"].to_numpy()
    tst["pred"] = tst.score >= thr

    # ---- calibration des garde-fous sur Train / Validation uniquement
    tr_blocks = frame[frame.split == "train"].groupby("spatial_block").dlum.median()
    g2_lo, g2_hi = np.percentile(tr_blocks, [1, 99])
    half = np.quantile(np.abs(val.score - thr), 0.10)
    val_rate = float((val.score >= thr).mean())
    g4_lo, g4_hi = val_rate / 3, 2 * val_rate
    calib = {"seuil": thr, "G1_noir_max": 0.20, "G2_dlum_bloc": [float(g2_lo), float(g2_hi)],
             "G3_demi_bande": float(half), "G3_bande": [thr - half, thr + half], "G4_taux_alerte_lot": [g4_lo, g4_hi], "taux_alerte_validation": val_rate}

    # ---- application au test
    blk = tst.groupby("spatial_block")
    tst["G1"] = tst.black_max > 0.20
    tst["G2"] = tst.spatial_block.map(blk.dlum.median()).pipe(lambda s: (s < g2_lo) | (s > g2_hi))
    tst["G3"] = (tst.score - thr).abs() <= half
    lot_rate = float(tst.pred.mean())
    tst["G4"] = not (g4_lo <= lot_rate <= g4_hi)
    rows = []
    for g in ("G1", "G2", "G3", "G4"):
        m = tst[g]
        sub, rest = tst[m], tst[~m]
        def stats(d):
            tp = int((d.pred & (d.target == 1)).sum()); fp = int((d.pred & (d.target == 0)).sum())
            return tp, fp, (tp / (tp + fp) if tp + fp else float("nan"))
        tp1, fp1, p1 = stats(sub); tp0, fp0, p0 = stats(rest)
        rows.append({"regle": g, "arbres_signales": int(m.sum()), "part_test": m.mean(), "positifs_signales": int(sub.target.sum()),
                     "alertes_dans_signales": tp1 + fp1, "precision_alertes_signales": p1,
                     "alertes_hors_signales": tp0 + fp0, "precision_alertes_hors": p0,
                     "blocs_signales": int(tst.loc[m, "spatial_block"].nunique())})
    anyg = tst[["G1", "G2", "G3", "G4"]].any(axis=1)
    auto = tst[~anyg & tst.pred]
    flagged_alerts = tst[anyg & tst.pred]
    summary = {**calib, "arbres_test": len(tst), "alertes_totales": int(tst.pred.sum()),
               "precision_alertes_totales": float(tst[tst.pred].target.mean()),
               "alertes_automatiques_sans_garde_fou": len(auto), "precision_automatiques": float(auto.target.mean()) if len(auto) else None,
               "alertes_retenues_pour_verification": len(flagged_alerts),
               "precision_retenues": float(flagged_alerts.target.mean()) if len(flagged_alerts) else None,
               "arbres_concernes_par_un_garde_fou": int(anyg.sum())}
    pd.DataFrame(rows).to_csv(OUT / "garde_fous_test.csv", index=False)
    summary["taux_alerte_lot_test"] = lot_rate
    summary["alertes_fortes_score_sup_bande"] = int((tst.score > thr + half).sum())
    summary["precision_alertes_fortes"] = float(tst[tst.score > thr + half].target.mean())
    summary["rappel_alertes_fortes"] = float(tst[tst.score > thr + half].target.sum() / tst.target.sum())
    perturbation_guardrails(tst, a19, a21, g2_lo, g2_hi, g4_lo, g4_hi)
    (OUT / "garde_fous_resume.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))

    # ---- carte
    tst["cat"] = np.select([tst.pred & (tst.target == 1), tst.pred & (tst.target == 0), ~tst.pred & (tst.target == 1)],
                           ["VP", "FP", "FN"], "VN")
    colors = {"VP": "#1a9850", "FP": "#f46d43", "FN": "#5e3c99", "VN": "#bdbdbd"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.35, 1]})
    other = frame[frame.split != "test"]
    ax[0].scatter(other.x, other.y, s=0.15, c="#e0e0e0", rasterized=True, label="entraînement / validation")
    for c in ("VN", "FN", "FP", "VP"):
        d = tst[tst.cat == c]
        ax[0].scatter(d.x, d.y, s=0.3 if c == "VN" else 3, c=colors[c], rasterized=True, label=f"test {c} ({len(d)})")
    best_blk = tst.groupby("spatial_block").target.sum().idxmax()
    z = tst[tst.spatial_block == best_blk]
    cx, cy = z.x.median(), z.y.median(); r = 300
    ax[0].add_patch(plt.Rectangle((cx - r, cy - r), 2 * r, 2 * r, fill=False, ec="k", lw=1))
    ax[0].set(title="Décisions du Siamese v2 sur le test (seuil figé sur validation)", xlabel="x (m, EPSG:32633)", ylabel="y (m)")
    ax[0].set_aspect("equal"); ax[0].legend(markerscale=5, fontsize=7, loc="lower left")
    zz = tst[(tst.x.between(cx - r, cx + r)) & (tst.y.between(cy - r, cy + r))]
    for c in ("VN", "FN", "FP", "VP"):
        d = zz[zz.cat == c]
        ax[1].scatter(d.x, d.y, s=6 if c == "VN" else 16, c=colors[c], label=c, edgecolors="none")
    ax[1].set(title=f"Zoom 600 m × 600 m (bloc {best_blk})", xlabel="x (m)")
    ax[1].set_aspect("equal"); ax[1].legend(fontsize=7)
    for a_ in ax:
        a_.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout(); fig.savefig(OUT / "carte_alertes.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
