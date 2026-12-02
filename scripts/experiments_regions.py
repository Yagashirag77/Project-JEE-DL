"""OLV-6 — test « leave-one-region-out » (approximation des « exploitations non vues » de la fiche, §1.3.5).

OQDS ne fournit pas d'identifiant d'exploitation. On découpe donc le secteur en 5 grandes régions contiguës
(k-moyennes sur les coordonnées, ~2,5 km de côté) et chaque région sert de test à tour de rôle :
  - test       : tous les arbres de la région r ;
  - zone tampon : les arbres des autres régions à moins de 50 m d'un arbre test sont retirés de l'entraînement ;
  - validation : 15 % des blocs de 250 m restants (StratifiedGroupKFold), pour l'arrêt anticipé et le seuil ;
  - entraînement : le reste. Même architecture et mêmes hyperparamètres que le Siamese v2.
Rétrospectif (test d'origine déjà consulté). Sortie : outputs/runs/improved_v1/experiments/regions/
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold

sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_improved as ti  # noqa: E402
from experiments_spatial import CFG, Data, append, evaluate, load_done, norm_stats, train  # noqa: E402

OUT = ti.RUN / "experiments" / "regions"
(OUT / "models").mkdir(parents=True, exist_ok=True)
N_REGIONS, BUFFER_M = 5, 50.0


def main():
    t0 = time.perf_counter()
    torch.set_num_threads(16)
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    pidx = frame.patch_index.to_numpy(int)
    A19 = torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2019.npy")[pidx])
    A21 = torch.from_numpy(np.load(ti.RUN_DATA / "oqds_rgb32_2021.npy")[pidx])
    y = frame.target.to_numpy(np.uint8)
    xy = frame[["x", "y"]].to_numpy()
    region = KMeans(N_REGIONS, n_init=10, random_state=ti.SEED).fit_predict(xy)
    blocks = frame.spatial_block.to_numpy()
    pd.DataFrame({"tree_id": frame.tree_id, "region": region}).to_csv(OUT / "regions.csv", index=False)

    res_path, hist_path = OUT / "regions_cv.csv", OUT / "histories.csv"
    _, done = load_done(res_path, ["region"])
    for r in range(N_REGIONS):
        if (r,) in done or r in done:
            print(f"[région {r}] déjà faite", flush=True); continue
        te = np.flatnonzero(region == r)
        other = np.flatnonzero(region != r)
        dist, _ = cKDTree(xy[te]).query(xy[other], k=1)
        pool = other[dist >= BUFFER_M]
        removed = len(other) - len(pool)
        sgkf = StratifiedGroupKFold(7, shuffle=True, random_state=ti.SEED)
        _, va_rel = next(sgkf.split(pool, y[pool], blocks[pool]))
        va = pool[va_rel]
        tr = np.setdiff1d(pool, va)
        mean, std = norm_stats(A19, A21, tr)
        dtr, dva, dte = (Data(A19, A21, i, y[i], mean, std) for i in (tr, va, te))
        seed = ti.SEED + 31 * r
        torch.manual_seed(seed)
        model = ti.SiameseV2(CFG["width"], CFG["dropout"])
        tag = f"région {r}"
        print(f"[{tag}] train={len(tr)} val={len(va)} test={len(te)} pos_test={int(y[te].sum())} tampon_retiré={removed}", flush=True)
        model, hist, best, be, dur = train(model, dtr, dva, seed, OUT / "models" / f"region_{r}.pt", tag=tag)
        res, _ = evaluate(model, dva, dte, blocks[te])
        info = {"region": r, "n_test": len(te), "pos_test": int(y[te].sum()), "prev_test_%": 100 * y[te].mean(),
                "n_train": len(tr), "n_val": len(va), "tampon_retire": removed,
                "etendue_km": float(max(np.ptp(xy[te, 0]), np.ptp(xy[te, 1])) / 1000)}
        append(res_path, {**info, **res, "best_epoch": be, "train_time_s": dur})
        for h in hist:
            append(hist_path, {"run": f"region_{r}", **h})
        print(f"[{tag}] val={res['val_pr_auc']:.4f} test={res['test_pr_auc']:.4f} roc={res['test_roc_auc']:.4f}", flush=True)
    d = pd.read_csv(res_path)
    d["pr_sur_prevalence"] = d.test_pr_auc / (d["prev_test_%"] / 100)
    d.to_csv(res_path, index=False)
    print(d[["region", "n_test", "pos_test", "prev_test_%", "val_pr_auc", "test_pr_auc", "test_roc_auc", "test_f1",
             "pr_sur_prevalence"]].round(3).to_string())
    print(d[["test_pr_auc", "test_roc_auc", "test_f1", "pr_sur_prevalence"]].agg(["mean", "std"]).round(3).to_string())
    print(f"Terminé en {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
