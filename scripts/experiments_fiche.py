"""OLV-6 — expériences demandées par la fiche du catalogue (§1.3.4), toutes rétrospectives (test déjà consulté).

Modes :
  contrastive : Siamese v2 entraîné avec une perte contrastive (Hadsell et al., 2006) sur les embeddings normalisés
                (score = distance entre 2019 et 2021), et variante hybride BCE + 0,5 × contrastive. 3 graines chacune.
  optuna_siamese : recherche TPE (Optuna) des hyperparamètres du Siamese v2 sur la PR-AUC de validation
                   (6 essais, budget réduit : 12 époques max, patience 4, graine fixe).
  optuna_iforest : recherche TPE des hyperparamètres d'Isolation Forest (40 essais) sur la PR-AUC de validation.
Partition d'origine (blocs 250 m). Seuils fixés sur validation. Sortie : outputs/runs/improved_v1/experiments/fiche/
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

MODE = sys.argv[1] if len(sys.argv) > 1 else "contrastive"
THREADS = int(sys.argv[2]) if len(sys.argv) > 2 else 16
sys.argv = sys.argv[:1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_improved as ti  # noqa: E402

OUT = ti.RUN / "experiments" / "fiche"
(OUT / "models").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(THREADS)
MARGIN = 1.0


class SiameseEmb(ti.SiameseV2):
    def forward_all(self, a, b):
        za, zb = self.encoder(a).flatten(1), self.encoder(b).flatten(1)
        logit = self.head(torch.cat([torch.abs(za - zb), za * zb, zb - za], 1)).squeeze(1)
        dist = (F.normalize(za, dim=1) - F.normalize(zb, dim=1)).norm(dim=1)
        return logit, dist


def contrastive_loss(dist, y, w_pos):
    """y = 1 (disparition) : paire dissemblable, pénalisée si dist < marge ; y = 0 : paire semblable, dist → 0."""
    l = (1 - y) * dist.pow(2) + w_pos * y * F.relu(MARGIN - dist).pow(2)
    return l.mean()


def load():
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    parts = {s: frame[frame.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: parts[s].target.to_numpy(np.uint8) for s in parts}
    a19 = np.load(ti.RUN_DATA / "oqds_rgb32_2019.npy", mmap_mode="r")
    a21 = np.load(ti.RUN_DATA / "oqds_rgb32_2021.npy", mmap_mode="r")
    nz = np.load(ti.MODELS / "rgb_normalization_train_only.npz")
    data = {s: ti.Pairs(a19, a21, parts[s].patch_index.to_numpy(int), y[s], nz["mean"], nz["std"], 32) for s in parts}
    return parts, y, data


def scores(model, d, kind):
    model.eval(); out = []
    with torch.inference_mode():
        for a, b, _ in d.batches():
            logit, dist = model.forward_all(a, b)
            out.append((dist if kind == "contrastive" else torch.sigmoid(logit)).numpy())
    return np.concatenate(out)


def train(kind, data, y, seed, ckpt, lr=1e-3, width=16, dropout=0.3, wd=1e-4, pw_exp=0.5, max_ep=ti.MAX_EPOCHS,
          patience=ti.PATIENCE, tag=""):
    torch.manual_seed(seed); np.random.seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SiameseEmb(width, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
    ytr = y["train"]
    ratio = float((ytr == 0).sum() / (ytr == 1).sum())
    w_pos = torch.tensor(ratio ** pw_exp)
    bce = nn.BCEWithLogitsLoss(pos_weight=w_pos)
    hist, best, best_ep, t0 = [], -1.0, 0, time.perf_counter()
    for ep in range(1, max_ep + 1):
        model.train(); losses = []
        for a, b, yb in data["train"].batches(shuffle=True, augment=True, gen=gen):
            opt.zero_grad(set_to_none=True)
            logit, dist = model.forward_all(a, b)
            if kind == "contrastive":
                loss = contrastive_loss(dist, yb, w_pos)
            elif kind == "hybrid":
                loss = bce(logit, yb) + 0.5 * contrastive_loss(dist, yb, w_pos)
            else:
                loss = bce(logit, yb)
            loss.backward(); opt.step(); losses.append(loss.item())
        sv = scores(model, data["val"], kind)
        ap = average_precision_score(y["val"], sv)
        sched.step(ap)
        hist.append({"run": tag, "epoch": ep, "train_loss": float(np.mean(losses)), "val_pr_auc": ap,
                     "elapsed_s": time.perf_counter() - t0})
        print(f"  [{tag}] ep{ep:02d} loss={np.mean(losses):.4f} valAP={ap:.4f}", flush=True)
        if ap > best:
            best, best_ep = ap, ep
            torch.save(model.state_dict(), ckpt)
        elif ep - best_ep >= patience:
            break
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    return model, hist, best, best_ep, time.perf_counter() - t0


def evaluate(model, data, y, kind):
    sv, st = scores(model, data["val"], kind), scores(model, data["test"], kind)
    thr = ti.threshold_f1(y["val"], sv)
    m = ti.metrics(y["test"], st, thr)
    return {"val_pr_auc": average_precision_score(y["val"], sv), "test_pr_auc": m["pr_auc"], "test_roc_auc": m["roc_auc"],
            "test_f1": m["f1"], "test_recall": m["recall"], "test_precision": m["precision"], "tp": m["tp"], "fp": m["fp"],
            "fn": m["fn"], "threshold": thr}


def done_keys(path, col="run"):
    return set(pd.read_csv(path)[col]) if path.exists() else set()


def append(path, row):
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def run_contrastive():
    parts, y, data = load()
    res, hp = OUT / "contrastive.csv", OUT / "contrastive_histories.csv"
    done = done_keys(res)
    for kind in ("contrastive", "hybrid"):
        for k in range(3):
            tag = f"{kind}_s{k}"
            if tag in done:
                continue
            model, hist, best, best_ep, dur = train(kind, data, y, ti.SEED + 1000 * k, OUT / "models" / f"{tag}.pt", tag=tag)
            pd.DataFrame(hist).to_csv(hp, mode="a", header=not hp.exists(), index=False)
            append(res, {"run": tag, "kind": kind, "seed": k, "best_epoch": best_ep, "train_time_s": dur,
                         **evaluate(model, data, y, kind)})
    d = pd.read_csv(res)
    print(d.groupby("kind")[["val_pr_auc", "test_pr_auc", "test_roc_auc", "test_f1"]].agg(["mean", "std"]).round(3))


def run_optuna_siamese():
    import optuna
    parts, y, data = load()
    res = OUT / "optuna_siamese_trials.csv"
    storage = f"sqlite:///{(OUT / 'optuna_siamese.db').as_posix()}"
    study = optuna.create_study(study_name="siamese_v2", direction="maximize", storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=ti.SEED))

    def objective(trial):
        p = {"lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
             "width": trial.suggest_categorical("width", [12, 16, 24]),
             "dropout": trial.suggest_float("dropout", 0.1, 0.5),
             "wd": trial.suggest_float("wd", 1e-5, 1e-3, log=True),
             "pw_exp": trial.suggest_float("pw_exp", 0.25, 1.0)}
        tag = f"optuna_t{trial.number}"
        model, hist, best, best_ep, dur = train("bce", data, y, ti.SEED, OUT / "models" / f"{tag}.pt",
                                                max_ep=12, patience=4, tag=tag, **p)
        append(res, {"trial": trial.number, **p, "val_pr_auc": best, "best_epoch": best_ep, "train_time_s": dur})
        return best

    n_left = 6 - len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if n_left > 0:
        study.optimize(objective, n_trials=n_left)
    bt = study.best_trial
    p = dict(bt.params)
    model = SiameseEmb(p["width"], p["dropout"])
    model.load_state_dict(torch.load(OUT / "models" / f"optuna_t{bt.number}.pt", weights_only=True))
    best = {"trial": bt.number, **p, **evaluate(model, data, y, "bce")}
    (OUT / "optuna_siamese_best.json").write_text(json.dumps(best, indent=2, default=float), encoding="utf-8")
    print(json.dumps(best, indent=2, default=float))


def run_optuna_iforest():
    import joblib
    import optuna
    from sklearn.ensemble import IsolationForest
    frame = pd.read_csv(ti.PROC / "oqds_features_splits.csv")
    parts = {s: frame[frame.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: parts[s].target.to_numpy(np.uint8) for s in parts}
    sc = joblib.load(ti.ROOT / "outputs" / "models" / "numeric_scaler.joblib")
    X = {s: sc["scaler"].transform(parts[s][sc["features"]]) for s in parts}
    normal = X["train"][y["train"] == 0]
    rows = []

    def objective(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 500, step=50),
             "max_samples": trial.suggest_categorical("max_samples", [128, 256, 512, 1024, 2048]),
             "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
        m = IsolationForest(**p, contamination="auto", random_state=ti.SEED, n_jobs=THREADS).fit(normal)
        ap = average_precision_score(y["val"], -m.decision_function(X["val"]))
        rows.append({"trial": trial.number, **p, "val_pr_auc": ap})
        return ap

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=ti.SEED))
    study.optimize(objective, n_trials=40)
    pd.DataFrame(rows).to_csv(OUT / "optuna_iforest_trials.csv", index=False)
    p = study.best_params
    m = IsolationForest(**p, contamination="auto", random_state=ti.SEED, n_jobs=THREADS).fit(normal)
    sv, st = -m.decision_function(X["val"]), -m.decision_function(X["test"])
    thr = ti.threshold_f1(y["val"], sv)
    best = {**p, "val_pr_auc": study.best_value, **{f"test_{k}": v for k, v in ti.metrics(y["test"], st, thr).items()}}
    (OUT / "optuna_iforest_best.json").write_text(json.dumps(best, indent=2, default=float), encoding="utf-8")
    print(json.dumps(best, indent=2, default=float))


if __name__ == "__main__":
    {"contrastive": run_contrastive, "optuna_siamese": run_optuna_siamese, "optuna_iforest": run_optuna_iforest}[MODE]()
