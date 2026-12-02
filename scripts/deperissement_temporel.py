"""OLV-6 — OBJECTIF PRINCIPAL : détection temporelle des oliviers SAINS, DÉPÉRISSANTS et MORTS (OQDS 2019-2020-2021).

    python scripts/deperissement_temporel.py audit                         # étiquettes, effectifs, vérification visuelle
    python scripts/deperissement_temporel.py baselines                     # références ML (régression logistique, Random Forest)
    python scripts/deperissement_temporel.py train --arch lstm --seed 0    # un entraînement (arch : lstm, gru, tcn, cnn)
    python scripts/deperissement_temporel.py evaluer                       # ensembles par architecture, Test, IC95, figures
    python scripts/deperissement_temporel.py gradcam                       # cartes Grad-CAM du modèle CNN+LSTM

États à la date t (2019, 2020, 2021) :
  0 sain        : arbre présent à t et encore présent à la date suivante
  1 dépérissant : arbre encore debout à t mais disparu à la date suivante (meurt / est arraché dans l'année)
  2 mort        : arbre déjà disparu à t
Construction depuis OQDS (is.infect, year = année de disparition, vérifiée par la texture des patches) :
  target 0, year vide  -> sain, sain, sain
  target 1, year 2019  -> dépérissant, mort, mort          (debout en 2019, absent en 2020)
  target 1, year 2020  -> ignoré, dépérissant, mort        (debout en 2019 et 2020, absent en 2021)
  autres (370 arbres ambigus : year sans is.infect ou l'inverse) -> exclus
Modèles : un encodeur CNN (architecture du Siamese v2, poids partagés entre dates) résume chaque patch RGB 32x32 ;
un module temporel CAUSAL lit les résumés 2019 -> 2020 -> 2021 et prédit l'état à chaque date à partir des seules images
<= t : LSTM, GRU, TCN (convolution causale), ou « cnn » (aucune mémoire : chaque date seule, contrôle).
Même partition spatiale (blocs 250 m) que le reste du projet. Sélection sur la Validation, Test lu par « evaluer ».
Limites : « dépérissant » = « disparaîtra avant l'image suivante » (observé sur images, pas un diagnostic terrain) ;
« mort » regroupe mort sur pied et arraché (indiscernables en RGB 0,5 m) ; l'état 2021 des arbres sains suppose qu'ils
ne disparaissent pas en 2022 (inconnu).
Sorties : outputs/deperissement/
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

SEED = 20261106
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RUN = ROOT / "outputs" / "runs" / "improved_v1"
OUT = ROOT / "outputs" / "deperissement"
CLASSES = ["sain", "dépérissant", "mort"]
ANNEES = (2019, 2020, 2021)
IGN = -100
ARCHS = ("lstm", "gru", "tcn", "cnn", "lstm_tl")
NOMS = {"lstm": "CNN + LSTM", "gru": "CNN + GRU", "tcn": "CNN + TCN", "cnn": "CNN seul (sans mémoire)",
        "lstm_tl": "CNN + LSTM (transfer learning Siamese v2)"}


# ----------------------------------------------------------------------------------------------- données
def etiquettes(df: pd.DataFrame) -> np.ndarray:
    y = np.full((len(df), 3), IGN, np.int64)
    sain = ((df.target == 0) & df.removal_year.isna()).to_numpy()
    m19 = ((df.target == 1) & (df.removal_year == 2019)).to_numpy()
    m20 = ((df.target == 1) & (df.removal_year == 2020)).to_numpy()
    y[sain] = [0, 0, 0]
    y[m19] = [1, 2, 2]
    y[m20] = [IGN, 1, 2]
    return y


def charger_tableau():
    df = pd.read_csv(PROC / "oqds_features_splits.csv")
    y = etiquettes(df)
    garde = (y != IGN).any(1)
    return df[garde].reset_index(drop=True), y[garde]


def charger_patches(df: pd.DataFrame) -> np.ndarray:
    P = [np.load(PROC / "runs" / "improved_v1" / f"oqds_rgb32_{an}.npy", mmap_mode="r") for an in ANNEES]
    pi = df.patch_index.to_numpy(int)
    o = np.argsort(pi)
    X = np.empty((len(pi), 3, 3, 32, 32), np.uint8)
    for t, p in enumerate(P):
        X[o, t] = p[pi[o]]
    return X


def normalisation():
    nz = np.load(RUN / "models" / "rgb_normalization_train_only.npz")
    return (torch.tensor(nz["mean"], dtype=torch.float32).view(1, 1, 3, 1, 1),
            torch.tensor(nz["std"], dtype=torch.float32).view(1, 1, 3, 1, 1))


def normaliser(u8, mean, std):
    return (torch.from_numpy(np.ascontiguousarray(u8)).float().div_(255) - mean) / std


# ----------------------------------------------------------------------------------------------- modèles
def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class EncodeurCNN(nn.Module):
    """Même architecture que l'encodeur du Siamese v2 : patch 3x32x32 -> vecteur de 64."""

    def __init__(self, width=16):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, width), nn.MaxPool2d(2), conv_block(width, width * 2), nn.MaxPool2d(2),
                                      conv_block(width * 2, width * 4))
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x):
        return self.pool(self.features(x)).flatten(1)


class TCNCausal(nn.Module):
    """Deux convolutions 1D causales (dilatation 1 puis 2) sur l'axe du temps."""

    def __init__(self, d, h):
        super().__init__()
        self.c1 = nn.Conv1d(d, h, 2, dilation=1)
        self.c2 = nn.Conv1d(h, h, 2, dilation=2)

    def forward(self, z):                                    # z : [B, T, d]
        x = z.transpose(1, 2)
        x = F.relu(self.c1(F.pad(x, (1, 0))))                # padding à gauche seulement = causalité
        x = F.relu(self.c2(F.pad(x, (2, 0))))
        return x.transpose(1, 2)


class ModeleTemporel(nn.Module):
    """Encodeur CNN partagé entre les dates + module temporel causal + classifieur 3 classes à chaque date."""

    def __init__(self, arch="lstm", width=16, hidden=64, dropout=0.3):
        super().__init__()
        self.arch = arch = "lstm" if arch == "lstm_tl" else arch
        self.encoder = EncodeurCNN(width)
        d = width * 4
        if arch == "lstm":
            self.temporel = nn.LSTM(d, hidden, batch_first=True)
        elif arch == "gru":
            self.temporel = nn.GRU(d, hidden, batch_first=True)
        elif arch == "tcn":
            self.temporel = TCNCausal(d, hidden)
        elif arch == "cnn":
            self.temporel = nn.Sequential(nn.Linear(d, hidden), nn.ReLU())     # chaque date traitée seule
        else:
            raise ValueError(arch)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 3))

    def forward(self, x):                                    # x : [B, T, 3, 32, 32]
        B, T = x.shape[:2]
        z = self.encoder(x.flatten(0, 1)).view(B, T, -1)     # un résumé de 64 valeurs par date
        if self.arch in ("lstm", "gru"):
            h, _ = self.temporel(z)                          # mémoire : h_t dépend des images 1..t
        else:
            h = self.temporel(z)
        return self.head(h)                                  # [B, T, 3] logits


def augmenter(x):
    """Même rotation / symétrie pour toutes les dates d'un arbre + variation radiométrique indépendante par date."""
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    x = torch.rot90(x, int(torch.randint(0, 4, (1,))), (-2, -1))
    B, T = x.shape[:2]
    return x * (1 + 0.1 * torch.randn(B, T, 1, 1, 1)) + 0.1 * torch.randn(B, T, 1, 1, 1)


@torch.inference_mode()
def predire(model, X, mean, std, bs=2048):
    model.eval()
    return torch.cat([F.softmax(model(normaliser(X[i:i + bs], mean, std)), -1) for i in range(0, len(X), bs)]).numpy()


# ----------------------------------------------------------------------------------------------- métriques
def ap_classes(y, p):
    from sklearn.metrics import average_precision_score
    m = y != IGN
    yy, pp = y[m], p[m]
    return {CLASSES[c]: float(average_precision_score(yy == c, pp[:, c])) for c in range(3)}


def critere(y, p):
    a = ap_classes(y, p)
    return (a["dépérissant"] + a["mort"]) / 2


def seuils_f1(y, p):
    from sklearn.metrics import f1_score
    m = y != IGN
    yy, pp = y[m], p[m]
    out = {}
    for c in (1, 2):
        grille = np.linspace(0.02, 0.98, 97)
        f = [f1_score(yy == c, pp[:, c] >= t, zero_division=0) for t in grille]
        out[CLASSES[c]] = float(grille[int(np.argmax(f))])
    return out


def decider(pp, seuils):
    pred = np.zeros(len(pp), int)
    pred[pp[:, 1] >= seuils["dépérissant"]] = 1
    pred[pp[:, 2] >= seuils["mort"]] = 2
    return pred


def rapport(y, p, seuils):
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    m = y != IGN
    yy, pp = y[m], p[m]
    pred = decider(pp, seuils)
    out = {"ap": ap_classes(y, p), "matrice_confusion": confusion_matrix(yy, pred, labels=[0, 1, 2]).tolist()}
    for c in range(3):
        out[CLASSES[c]] = {"precision": float(precision_score(yy == c, pred == c, zero_division=0)),
                           "rappel": float(recall_score(yy == c, pred == c, zero_division=0)),
                           "f1": float(f1_score(yy == c, pred == c, zero_division=0)), "effectif": int((yy == c).sum())}
    out["f1_macro"] = float(np.mean([out[c]["f1"] for c in CLASSES]))
    return out


def parts_split(df, y):
    return {s: (np.where(df.split.to_numpy() == s)[0]) for s in ("train", "val", "test")}


# ----------------------------------------------------------------------------------------------- audit
def cmd_audit(_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    df0 = pd.read_csv(PROC / "oqds_features_splits.csv")
    grp = np.select([(df0.target == 0) & df0.removal_year.isna(), (df0.target == 1) & (df0.removal_year == 2019),
                     (df0.target == 1) & (df0.removal_year == 2020)],
                    ["sain (présent 2019-2021)", "disparu en 2020 (year=2019)", "disparu en 2021 (year=2020)"], "exclu (ambigu)")
    df0["groupe"] = grp
    tex = df0.groupby("groupe")[[f"intensity_std_{a}" for a in ANNEES] + [f"intensity_mean_{a}" for a in ANNEES]].median().round(1)
    tex["arbres"] = df0.groupe.value_counts()
    tex.to_csv(OUT / "audit_texture_par_groupe.csv")
    df, y = charger_tableau()
    eff = []
    for s in ("train", "val", "test"):
        ys = y[df.split.to_numpy() == s]
        for t, an in enumerate(ANNEES):
            eff.append({"split": s, "annee": an, **{CLASSES[c]: int((ys[:, t] == c).sum()) for c in range(3)},
                        "ignores": int((ys[:, t] == IGN).sum())})
    pd.DataFrame(eff).to_csv(OUT / "effectifs.csv", index=False)
    # grille visuelle : 8 arbres de chaque groupe x 3 dates
    P = [np.load(PROC / "runs" / "improved_v1" / f"oqds_rgb32_{an}.npy", mmap_mode="r") for an in ANNEES]
    rng = np.random.default_rng(SEED)
    groupes = ["sain (présent 2019-2021)", "disparu en 2021 (year=2020)", "disparu en 2020 (year=2019)"]
    fig, ax = plt.subplots(len(groupes) * 3, 8, figsize=(13, 15))
    for g, nom in enumerate(groupes):
        ids = rng.choice(df0.index[df0.groupe == nom], 8, replace=False)
        for j, i in enumerate(ids):
            for t, an in enumerate(ANNEES):
                a = ax[g * 3 + t, j]
                a.imshow(np.moveaxis(P[t][int(df0.loc[i, "patch_index"])], 0, -1)); a.set_xticks([]); a.set_yticks([])
                if j == 0:
                    a.set_ylabel(f"{an}", fontsize=8)
        ax[g * 3, 0].set_title(nom, loc="left", fontsize=10, fontweight="bold")
    plt.tight_layout(); plt.savefig(OUT / "audit_grille_visuelle.png", dpi=110); plt.close()
    print(tex); print(pd.DataFrame(eff))


# ----------------------------------------------------------------------------------------------- baselines
def cmd_baselines(_):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    OUT.mkdir(parents=True, exist_ok=True)
    df, y = charger_tableau()
    sp = parts_split(df, y)
    stats = ("mean", "std", "p10", "p90")
    res = {}
    for nom, fabrique in (("regression_logistique", lambda: LogisticRegression(max_iter=3000, class_weight="balanced")),
                          ("random_forest", lambda: RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample",
                                                                           n_jobs=-1, random_state=SEED))):
        P = {s: np.zeros((len(sp[s]), 3, 3)) for s in sp}
        t0 = time.perf_counter()
        for t in range(3):
            cols = [f"intensity_{st}_{a}" for a in ANNEES[:t + 1] for st in stats]      # causal : dates <= t
            Xtr = df.loc[sp["train"], cols].to_numpy(); ytr = y[sp["train"], t]; m = ytr != IGN
            sc = StandardScaler().fit(Xtr[m])
            mod = fabrique().fit(sc.transform(Xtr[m]), ytr[m])
            for s in sp:
                pr = np.zeros((len(sp[s]), 3))
                pr[:, mod.classes_] = mod.predict_proba(sc.transform(df.loc[sp[s], cols].to_numpy()))
                P[s][:, t] = pr
        seuils = seuils_f1(y[sp["val"]], P["val"])
        np.savez_compressed(OUT / f"pred_{nom}.npz", val=P["val"].astype(np.float32), test=P["test"].astype(np.float32))
        res[nom] = {"duree_s": time.perf_counter() - t0, "seuils": seuils, "validation": rapport(y[sp["val"]], P["val"], seuils)}
        print(nom, json.dumps(res[nom]["validation"]["ap"], ensure_ascii=False))
    (OUT / "baselines_validation.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- entraînement
def cmd_train(a):
    D = OUT / a.dossier
    D.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED + a.seed); np.random.seed(SEED + a.seed); torch.set_num_threads(a.threads)
    df, y = charger_tableau()
    sp = parts_split(df, y)
    X = charger_patches(df)
    Xs = {s: X[sp[s]] for s in sp}; Ys = {s: y[sp[s]] for s in sp}
    del X
    mean, std = normalisation()
    yt = Ys["train"][Ys["train"] != IGN]
    freq = np.bincount(yt, minlength=3) / len(yt)
    poids = torch.tensor(np.sqrt(freq.max() / freq), dtype=torch.float32)       # racine de l'inverse de la fréquence
    model = ModeleTemporel(a.arch)
    n_params = sum(p.numel() for p in model.parameters())
    if a.arch == "lstm_tl":
        # transfer learning : encodeur initialisé avec celui du Siamese v2 (graine 0, entraîné sur le même Train)
        ck = torch.load(RUN / "models" / "siamese_ensemble_best.pt", weights_only=False, map_location="cpu")
        sd = {k.replace("encoder.", "features.", 1): v for k, v in ck["state_dicts"][0].items()
              if k.startswith("encoder.") and int(k.split(".")[1]) <= 4}
        manquants = model.encoder.load_state_dict(sd, strict=False)
        print("encodeur Siamese v2 chargé ; clés manquantes :", manquants.missing_keys, flush=True)
        enc = list(model.encoder.parameters()); ids = {id(q) for q in enc}
        autres = [q for q in model.parameters() if id(q) not in ids]
        opt = torch.optim.Adam([{"params": enc, "lr": 1e-4}, {"params": autres, "lr": 1e-3}], weight_decay=1e-4)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    if a.sched == "cosine":      # « entraînement poussé » : le learning rate décroît en cosinus sur toutes les époques
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=1e-6)
    else:
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    loss_fn = nn.CrossEntropyLoss(weight=poids, ignore_index=IGN)
    ytr = torch.from_numpy(Ys["train"])
    hist, best, best_state, attente, t_tot = [], -1.0, None, 0, time.perf_counter()
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.perf_counter(); perm = torch.randperm(len(ytr)).numpy(); pertes = []
        for i in range(0, len(perm), 256):
            b = np.sort(perm[i:i + 256])
            logits = model(augmenter(normaliser(Xs["train"][b], mean, std)))
            loss = loss_fn(logits.reshape(-1, 3), ytr[b].reshape(-1))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); pertes.append(loss.item())
        pv = predire(model, Xs["val"], mean, std)
        c = critere(Ys["val"], pv); sched.step() if a.sched == "cosine" else sched.step(c); apc = ap_classes(Ys["val"], pv)
        hist.append({"arch": a.arch, "seed": a.seed, "epoch": ep, "train_loss": float(np.mean(pertes)), "val_critere": c,
                     "val_ap_sain": apc["sain"], "val_ap_deperissant": apc["dépérissant"], "val_ap_mort": apc["mort"],
                     "lr": opt.param_groups[0]["lr"], "duree_s": time.perf_counter() - t0})
        print(json.dumps(hist[-1], ensure_ascii=False), flush=True)
        if c > best:
            best, attente, best_state = c, 0, {k: v.clone() for k, v in model.state_dict().items()}
        else:
            attente += 1
            if attente >= a.patience:
                break
    model.load_state_dict(best_state)
    nom = f"{a.arch}_s{a.seed}"
    pd.DataFrame(hist).to_csv(D / f"historique_{nom}.csv", index=False)
    pv, pt = predire(model, Xs["val"], mean, std), predire(model, Xs["test"], mean, std)
    np.savez_compressed(D / f"pred_{nom}.npz", val=pv.astype(np.float32), test=pt.astype(np.float32))
    torch.save({"state_dict": model.state_dict(), "arch": a.arch, "seed": a.seed, "n_params": n_params,
                "meilleure_epoque": int(np.argmax([h["val_critere"] for h in hist]) + 1), "val_critere": best,
                "duree_s": time.perf_counter() - t_tot, "poids_classes": poids.tolist(), "classes": CLASSES},
               D / f"{nom}.pt")
    print(f"FIN {nom} : critère Val {best:.4f}, {time.perf_counter() - t_tot:.0f} s, {n_params} paramètres")


# ----------------------------------------------------------------------------------------------- évaluation
def bootstrap_ap(y, p, blocs, c, t=None, B=1000, rng=None):
    from sklearn.metrics import average_precision_score
    rng = rng or np.random.default_rng(SEED)
    yy = y[:, t] if t is not None else y
    ub = np.unique(blocs); idx = {b: np.where(blocs == b)[0] for b in ub}
    vals = []
    for _ in range(B):
        ix = np.concatenate([idx[b] for b in rng.choice(ub, len(ub))])
        if t is not None:
            yk, pk = yy[ix], p[ix, t]
        else:
            yk, pk = yy[ix].reshape(-1), p[ix].reshape(-1, 3)
        m = yk != IGN
        if (yk[m] == c).sum() == 0:
            continue
        vals.append(average_precision_score(yk[m] == c, pk[m][:, c]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cmd_evaluer(a):
    D = OUT / a.dossier
    R_ = OUT if a.dossier == "modeles" else D        # résultats : à la racine pour le run officiel, dans le dossier sinon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score
    df, y = charger_tableau()
    sp = parts_split(df, y)
    yv, yt = y[sp["val"]], y[sp["test"]]
    blocs = df.loc[sp["test"], "spatial_block"].to_numpy()
    modeles = {}
    for arch in ARCHS:
        fs = sorted(D.glob(f"pred_{arch}_s*.npz"))
        if fs:
            d = [np.load(f) for f in fs]
            modeles[NOMS[arch]] = {"val": np.mean([x["val"] for x in d], 0), "test": np.mean([x["test"] for x in d], 0),
                                   "graines": [x["test"] for x in d], "graines_val": [x["val"] for x in d], "arch": arch}
    for nom, lib in (("regression_logistique", "Régression logistique (ML)"), ("random_forest", "Random Forest (ML)")):
        f = OUT / f"pred_{nom}.npz"
        if f.exists():
            d = np.load(f); modeles[lib] = {"val": d["val"], "test": d["test"], "graines": [d["test"]], "graines_val": [d["val"]], "arch": nom}
    res, lignes = {}, []
    rng = np.random.default_rng(SEED)
    for nom, m in modeles.items():
        seuils = seuils_f1(yv, m["val"])
        r = rapport(yt, m["test"], seuils)
        # indicateurs clés
        dep20 = yt[:, 1] == 1                     # arbres debout en 2020 et morts en 2021
        alerte20 = (decider(m["test"][:, 1], seuils) >= 1)
        r["alerte_precoce_2020"] = {"arbres_morts_en_2021": int(dep20.sum()),
                                    "signales_des_2020": int((alerte20 & dep20).sum()),
                                    "taux": float((alerte20 & dep20).sum() / max(dep20.sum(), 1)),
                                    "fausses_alertes_sur_sains_2020": int((alerte20 & (yt[:, 1] == 0)).sum()),
                                    "sains_2020": int((yt[:, 1] == 0).sum())}
        r["ap_deperissant_2020"] = float(average_precision_score(yt[:, 1][yt[:, 1] != IGN] == 1, m["test"][:, 1][yt[:, 1] != IGN][:, 1]))
        r["ap_mort_2021"] = float(average_precision_score(yt[:, 2] == 2, m["test"][:, 2, 2]))
        r["ic95"] = {"ap_deperissant_2020": bootstrap_ap(yt, m["test"], blocs, 1, t=1, rng=rng),
                     "ap_mort_2021": bootstrap_ap(yt, m["test"], blocs, 2, t=2, rng=rng),
                     "ap_deperissant": bootstrap_ap(yt, m["test"], blocs, 1, rng=rng)}
        r["graines"] = [ap_classes(yt, g) for g in m["graines"]]
        r["seuils_valides"] = seuils
        r["val"] = ap_classes(yv, m["val"])
        res[nom] = r
        lignes.append({"modele": nom, "graines": len(m["graines"]), "val_ap_deperissant": r["val"]["dépérissant"], "val_ap_mort": r["val"]["mort"],
                       "test_ap_deperissant": r["ap"]["dépérissant"], "ic95_ap_deperissant": r["ic95"]["ap_deperissant"],
                       "test_ap_deperissant_2020": r["ap_deperissant_2020"], "ic95_dep_2020": r["ic95"]["ap_deperissant_2020"],
                       "test_ap_mort": r["ap"]["mort"], "test_ap_mort_2021": r["ap_mort_2021"], "ic95_mort_2021": r["ic95"]["ap_mort_2021"],
                       "f1_deperissant": r["dépérissant"]["f1"], "rappel_deperissant": r["dépérissant"]["rappel"],
                       "precision_deperissant": r["dépérissant"]["precision"], "f1_mort": r["mort"]["f1"], "f1_macro": r["f1_macro"],
                       "alerte_precoce_taux": r["alerte_precoce_2020"]["taux"]})
    T = pd.DataFrame(lignes).sort_values("test_ap_deperissant", ascending=False)
    T.to_csv(R_ / "comparaison_test.csv", index=False)
    prev = {"dépérissant": float((yt[yt != IGN] == 1).mean()), "mort": float((yt[yt != IGN] == 2).mean()),
            "dépérissant_2020": float((yt[:, 1][yt[:, 1] != IGN] == 1).mean()), "mort_2021": float((yt[:, 2] == 2).mean())}
    (R_ / "resultats_test.json").write_text(json.dumps({"prevalences_test": prev, "modeles": res}, indent=2, ensure_ascii=False), encoding="utf-8")
    # prédictions détaillées du modèle principal (carte, exemples)
    if "CNN + LSTM" in modeles:
        p = modeles["CNN + LSTM"]["test"]
        out = df.loc[sp["test"], ["tree_id", "x", "y", "patch_index", "spatial_block"]].reset_index(drop=True)
        for t, an in enumerate(ANNEES):
            out[f"etat_{an}"] = yt[:, t]
            for c in range(3):
                out[f"p_{CLASSES[c]}_{an}"] = p[:, t, c]
        out.to_csv(R_ / "predictions_test_cnn_lstm.csv", index=False)
    # figures
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for k, (col, ic, titre, pv) in enumerate([("test_ap_deperissant", "ic95_ap_deperissant", "AP dépérissant (toutes dates)", prev["dépérissant"]),
                                             ("test_ap_deperissant_2020", "ic95_dep_2020", "AP dépérissant en 2020 (alerte 1 an avant)", prev["dépérissant_2020"]),
                                             ("test_ap_mort_2021", "ic95_mort_2021", "AP mort en 2021", prev["mort_2021"])]):
        TT = T.sort_values(col)
        lo = [v[0] for v in TT[ic]]; hi = [v[1] for v in TT[ic]]
        ax[k].errorbar(TT[col], TT.modele, xerr=[TT[col] - lo, np.array(hi) - TT[col]], fmt="o", capsize=4)
        ax[k].axvline(pv, c="r", ls=":", label="hasard"); ax[k].set_title(titre); ax[k].legend()
    plt.tight_layout(); plt.savefig(R_ / "comparaison_test_ic95.png", dpi=120); plt.close()
    print(T.round(3).to_string()); print(prev)


# ----------------------------------------------------------------------------------------------- Grad-CAM
def cmd_gradcam(_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df, y = charger_tableau()
    sp = parts_split(df, y)
    ck = torch.load(OUT / "modeles" / "lstm_s0.pt", weights_only=False, map_location="cpu")
    model = ModeleTemporel("lstm"); model.load_state_dict(ck["state_dict"]); model.eval()
    mean, std = normalisation()
    pred = pd.read_csv(OUT / "predictions_test_cnn_lstm.csv")
    dt = df.loc[sp["test"]].reset_index(drop=True)
    choix = {"dépérissant détecté en 2020": pred[(pred.etat_2020 == 1)].nlargest(4, "p_dépérissant_2020").index,
             "mort détecté en 2021": pred[(pred.etat_2021 == 2)].nlargest(4, "p_mort_2021").index,
             "sain (2020)": pred[(pred.etat_2020 == 0)].nsmallest(4, "p_dépérissant_2020").index}
    feats = {}
    h = model.encoder.features.register_forward_hook(lambda m, i, o: feats.__setitem__("a", o))
    fig, ax = plt.subplots(len(choix) * 2, 12, figsize=(18, 10))
    for g, (titre, ids) in enumerate(choix.items()):
        t_cible, c_cible = (1, 1) if "2020" in titre and "dépérissant" in titre else ((2, 2) if "2021" in titre else (1, 0))
        X = charger_patches(dt.loc[ids])
        for j, i in enumerate(ids):
            x = normaliser(X[j:j + 1], mean, std).requires_grad_(False)
            feats.clear()
            logits = model(x)                                              # encodeur appelé sur les 3 dates
            a = feats["a"]; a.retain_grad()
            logits[0, t_cible, c_cible].backward()
            w = a.grad.mean((2, 3), keepdim=True)
            cam = F.relu((w * a).sum(1)).detach().numpy()                 # [3 dates, 8, 8]
            for t in range(3):
                img = np.moveaxis(X[j, t], 0, -1)
                ax[g * 2, j * 3 + t].imshow(img); ax[g * 2, j * 3 + t].axis("off")
                ax[g * 2, j * 3 + t].set_title(f"{ANNEES[t]}", fontsize=7)
                c = cam[t] / (cam.max() + 1e-8)
                ax[g * 2 + 1, j * 3 + t].imshow(img); ax[g * 2 + 1, j * 3 + t].imshow(np.kron(c, np.ones((4, 4))), cmap="jet", alpha=0.45, vmin=0, vmax=1)
                ax[g * 2 + 1, j * 3 + t].axis("off")
            model.zero_grad()
    h.remove()
    plt.suptitle("Grad-CAM du CNN + LSTM : où le réseau regarde (ligne du bas, rouge = zone décisive)")
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    for g, titre in enumerate(choix):
        pos = ax[g * 2, 0].get_position()
        fig.text(pos.x0, pos.y1 + 0.022, titre, fontsize=11, fontweight="bold")
    plt.savefig(OUT / "gradcam.png", dpi=110); plt.close()
    print("gradcam.png écrit")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit"); sub.add_parser("baselines"); sub.add_parser("gradcam")
    e = sub.add_parser("evaluer"); e.add_argument("--dossier", default="modeles")
    t = sub.add_parser("train")
    t.add_argument("--arch", choices=ARCHS, default="lstm"); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--epochs", type=int, default=20); t.add_argument("--patience", type=int, default=4)
    t.add_argument("--threads", type=int, default=8)
    t.add_argument("--dossier", default="modeles", help="sous-dossier de outputs/deperissement/ pour les modèles")
    t.add_argument("--sched", choices=("plateau", "cosine"), default="plateau")
    a = ap.parse_args()
    {"audit": cmd_audit, "baselines": cmd_baselines, "train": cmd_train, "evaluer": cmd_evaluer, "gradcam": cmd_gradcam}[a.cmd](a)


if __name__ == "__main__":
    main()
