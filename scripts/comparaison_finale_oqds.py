"""OLV-6 — Comparaison finale OQDS : 5 modèles historiques, Siamese v2, conditions de la phase 2.7.

    python scripts/comparaison_finale_oqds.py

Lit UNIQUEMENT des prédictions sauvegardées (aucun entraînement) :
  outputs/results/test_predictions_all_models.csv + selected_configurations.json     (Étape 1, 5 modèles)
  outputs/runs/improved_v1/results/test_predictions.csv + frozen_choices.json        (Siamese v2 officiel)
  outputs/recalage_oqds_experimental/phase27/resultats/*                             (A, B, C, D, A', C')
Seule inférence ajoutée : scores PAR GRAINE des checkpoints de la phase 2.7 et du modèle historique sur les arbres
éligibles (Validation et Test), pour rapporter moyenne et dispersion entre graines (complément descriptif au protocole).
Sorties : outputs/comparaison_finale_oqds/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "comparaison_finale_oqds"
FIG = OUT / "figures"
P27 = ROOT / "outputs" / "recalage_oqds_experimental" / "phase27"
HIST = ROOT / "outputs" / "runs" / "improved_v1"
R1 = ROOT / "outputs" / "results"
SEED = 20261106
N_BOOT = 1000
FIG.mkdir(parents=True, exist_ok=True)
NOMS_H = {"threshold": "Intensity Change (seuil)", "cusum": "CUSUM", "isolation_forest": "Isolation Forest",
          "siamese_cnn": "Siamese CNN initial", "tcn": "TCN"}


def met(y, s, t):
    p = (s >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0), "rappel": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0), "roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "seuil": float(t)}


def seuil_f1(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.nanargmax(f))])


def boot(y, S, T, blocs, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    ub = np.unique(blocs); ib = {b: np.flatnonzero(blocs == b) for b in ub}
    rows = []
    for _ in range(n):
        idx = np.concatenate([ib[b] for b in rng.choice(ub, len(ub), replace=True)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        r = {}
        for k, s in S.items():
            sb = s[idx]; pr = sb >= T[k]
            tp = int((pr & (yb == 1)).sum()); fp = int((pr & (yb == 0)).sum()); fn = int((~pr & (yb == 1)).sum())
            pc = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
            r.update({f"{k}|pr_auc": average_precision_score(yb, sb), f"{k}|roc_auc": roc_auc_score(yb, sb), f"{k}|f1": 2 * pc * rc / max(pc + rc, 1e-12),
                      f"{k}|rappel": rc, f"{k}|precision": pc})
        rows.append(r)
    return pd.DataFrame(rows)


def q(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


# ---------------------------------------------------------------------------- données
def historiques():
    H = pd.read_csv(R1 / "test_predictions_all_models.csv")
    cfg = json.loads((R1 / "selected_configurations.json").read_text(encoding="utf-8"))
    S = {m: g.set_index("tree_id").score for m, g in H.groupby("model")}
    y = H.drop_duplicates("tree_id").set_index("tree_id").y_true
    T = {m: float(cfg[m]["threshold"]) for m in S}
    v2 = pd.read_csv(HIST / "results" / "test_predictions.csv").set_index("tree_id")
    fz = json.loads((HIST / "results" / "frozen_choices.json").read_text(encoding="utf-8"))
    S["siamese_v2"] = v2.score_ensemble; T["siamese_v2"] = float(fz["ensemble_thresholds"]["f1_opt"])
    return y, S, T, v2.spatial_block, v2


def scores_par_graine():
    """Scores par graine sur Validation et Test éligibles pour A, B (5 graines historiques), C, D (5 graines chacune), A', C'."""
    import experience_phase27 as e
    out = {}
    for c in ("A", "B", "C", "D", "Ap", "Cp"):
        t, a19, a21, parts, y = e.charger(c)
        models, mean, std, cfg = e.charger_modeles(c, t)
        out[c] = {}
        for split in ("val", "test"):
            data = t.Pairs(a19, a21, parts[split].patch_index.to_numpy(int), y[split], mean, std, cfg["patch"])
            out[c][split] = {"y": y[split], "tree_id": parts[split].tree_id.to_numpy(), "scores": [t.predict(m, data) for m in models]}
    return out


# ---------------------------------------------------------------------------- analyses
def main():
    ev = json.loads((P27 / "resultats" / "evaluation.json").read_text(encoding="utf-8"))
    sg = json.loads((P27 / "resultats" / "seuils_geles.json").read_text(encoding="utf-8"))
    pred27 = pd.read_csv(P27 / "resultats" / "predictions_test.csv")
    y_all, SH, TH, blocs_all, v2 = historiques()
    rapport = {"avertissement": "Le Test historique a déjà été consulté (Étape 1, improved_v1, expériences) : aucun résultat n'est une confirmation indépendante."}

    # 1) Tableau officiel (Test historique complet), recalculé depuis les prédictions sauvegardées et comparé aux valeurs publiées
    ids = y_all.index
    off = []
    pub = pd.read_csv(HIST / "results" / "model_comparison_test.csv").set_index("model")
    for m in ["threshold", "cusum", "isolation_forest", "tcn", "siamese_cnn", "siamese_v2"]:
        r = met(y_all.loc[ids].to_numpy(), SH[m].loc[ids].to_numpy(), TH[m])
        k = "siamese_v2_ensemble@f1_opt" if m == "siamese_v2" else f"original_{m}"
        r["ecart_pr_auc_vs_publie"] = abs(r["pr_auc"] - float(pub.loc[k, "pr_auc"]))
        off.append({"modele": NOMS_H.get(m, "Siamese CNN v2 (ensemble 5 graines)"), "statut": "officiel", "sous_ensemble": "Test historique complet",
                    "arbres": len(ids), "positifs": int(y_all.sum()), **r})
    B0 = boot(y_all.loc[ids].to_numpy(), {m: SH[m].loc[ids].to_numpy() for m in TH}, TH, blocs_all.loc[ids].to_numpy())
    for o, m in zip(off, ["threshold", "cusum", "isolation_forest", "tcn", "siamese_cnn", "siamese_v2"]):
        o["ic95_pr_auc"] = q(B0[f"{m}|pr_auc"]); o["ic95_roc_auc"] = q(B0[f"{m}|roc_auc"]); o["ic95_f1"] = q(B0[f"{m}|f1"])
    T1 = pd.DataFrame(off)
    T1.to_csv(OUT / "tableau_1_officiel_test_complet.csv", index=False)

    # 2) Sous-ensemble commun : arbres Test éligibles à la phase 2.7 (mêmes arbres pour TOUS les modèles)
    ids_e = pred27.tree_id.to_numpy()
    ye = pred27.y_true.to_numpy()
    assert np.array_equal(y_all.loc[ids_e].to_numpy(), ye)
    bl = pred27.spatial_block.to_numpy()
    S2 = {m: SH[m].loc[ids_e].to_numpy() for m in ["threshold", "cusum", "isolation_forest", "tcn", "siamese_cnn"]}
    T2 = {m: TH[m] for m in S2}
    for c in ("A", "B", "C", "D"):
        S2[c] = pred27[f"score_{c}"].to_numpy(); T2[c] = float(sg["seuils"][c])
    assert np.allclose(S2["A"], SH["siamese_v2"].loc[ids_e].to_numpy(), atol=1e-5), "A ≠ scores historiques du v2"
    S2["A_seuil_officiel"] = S2["A"]; T2["A_seuil_officiel"] = float(sg["seuils"]["A_officiel"])
    noms2 = {**NOMS_H, "A": "A — v2 historique / images historiques", "B": "B — v2 historique / 2021 recalé",
             "C": "C — v2 réentraîné / 2021 recalé", "D": "D — v2 réentraîné / images historiques (contrôle)",
             "A_seuil_officiel": "A au seuil officiel 0,7185"}
    statut2 = {m: "officiel (seuil historique)" for m in NOMS_H}
    statut2.update({"A": "officiel (seuil revalidé sur Val éligible)", "A_seuil_officiel": "officiel", "B": "expérimental phase 2.7",
                    "C": "expérimental phase 2.7", "D": "expérimental phase 2.7 (contrôle)"})
    B2 = boot(ye, S2, T2, bl)
    lignes = []
    for m in S2:
        r = met(ye, S2[m], T2[m])
        lignes.append({"modele": noms2[m], "code": m, "statut": statut2[m], "sous_ensemble": "Test éligible phase 2.7 (commun)", "arbres": len(ye),
                       "positifs": int(ye.sum()), **r, "ic95_pr_auc": q(B2[f"{m}|pr_auc"]), "ic95_roc_auc": q(B2[f"{m}|roc_auc"]), "ic95_f1": q(B2[f"{m}|f1"])})
    T2df = pd.DataFrame(lignes)
    T2df.to_csv(OUT / "tableau_2_sous_ensemble_commun.csv", index=False)
    diffs = []
    for a, b in [("B", "A"), ("C", "A"), ("C", "B"), ("D", "A"), ("C", "D"), ("A", "siamese_cnn"), ("A", "tcn"), ("A", "cusum"), ("A", "threshold"), ("A", "isolation_forest"),
                 ("C", "siamese_cnn")]:
        for k in ("pr_auc", "roc_auc", "f1", "rappel"):
            v = (B2[f"{a}|{k}"] - B2[f"{b}|{k}"]).to_numpy()
            obs = float(T2df.set_index("code").loc[a, k if k != "rappel" else "rappel"] - T2df.set_index("code").loc[b, k if k != "rappel" else "rappel"])
            diffs.append({"comparaison": f"{a} − {b}", "metrique": k, "difference_observee": round(obs, 4), "ic95_blocs_250m": q(v),
                          "part_tirages_positifs": round(float((v > 0).mean()), 3)})
    D2 = pd.DataFrame(diffs)
    D2.to_csv(OUT / "differences_appariees.csv", index=False)

    # 3) Par graine (moyenne ± écart-type) : seuil F1 de chaque graine sur la Validation éligible
    pg = scores_par_graine()
    par_graine = []
    for c, d in pg.items():
        for k, (sv, st) in enumerate(zip(d["val"]["scores"], d["test"]["scores"])):
            th = seuil_f1(d["val"]["y"], sv)
            par_graine.append({"condition": c, "graine": k, "val_pr_auc": average_precision_score(d["val"]["y"], sv), **met(d["test"]["y"], st, th),
                               "partition": "blocs 1 km (sensibilité)" if c in ("Ap", "Cp") else "historique 250 m"})
    PG = pd.DataFrame(par_graine)
    PG.to_csv(OUT / "resultats_par_graine.csv", index=False)
    resume_g = PG.groupby(["condition", "partition"])[["val_pr_auc", "pr_auc", "roc_auc", "f1", "precision", "rappel", "accuracy"]].agg(["mean", "std"]).round(4)
    resume_g.to_csv(OUT / "resultats_par_graine_resume.csv")
    # écart C − D graine à graine (mêmes graines)
    cd = PG[PG.condition == "C"].set_index("graine").pr_auc - PG[PG.condition == "D"].set_index("graine").pr_auc
    rapport["C_moins_D_par_graine_pr_auc"] = {"valeurs": cd.round(4).tolist(), "moyenne": round(float(cd.mean()), 4), "ecart_type": round(float(cd.std()), 4),
                                              "graines_positives": int((cd > 0).sum())}

    # 4) Effet des exclusions géographiques (modèle historique, scores et seuil officiels)
    g = pd.read_csv(P27 / "gel" / "correction_par_arbre.csv").set_index("tree_id")
    ex = []
    for nom, sel in (("tous les arbres Test", ids), ("éligibles", ids_e), ("exclus", np.setdiff1d(ids, ids_e))):
        yy = y_all.loc[sel].to_numpy(); ss = SH["siamese_v2"].loc[sel].to_numpy()
        r = met(yy, ss, TH["siamese_v2"]) if yy.min() != yy.max() else {}
        ex.append({"ensemble": nom, "arbres": len(sel), "positifs": int(yy.sum()), "prevalence": round(float(yy.mean()), 4), **r})
    for motif, gg in g.loc[np.intersect1d(g.index, ids)].groupby("motif_exclusion"):
        sel = gg.index.to_numpy(); yy = y_all.loc[sel].to_numpy()
        ex.append({"ensemble": f"motif : {motif or 'éligible'}", "arbres": len(sel), "positifs": int(yy.sum()), "prevalence": round(float(yy.mean()), 4),
                   **({k: v for k, v in met(yy, SH['siamese_v2'].loc[sel].to_numpy(), TH['siamese_v2']).items() if k in ('pr_auc', 'roc_auc', 'rappel', 'precision')}
                      if yy.min() != yy.max() else {})})
    EX = pd.DataFrame(ex)
    EX.to_csv(OUT / "effet_exclusions.csv", index=False)

    # 5) partition 1 km
    rapport["partition_1km"] = ev["partition_1km"]
    rapport["selon_decalage"] = ev["selon_decalage"]
    rapport["verdict_preenregistre_phase27"] = ev["verdict_selon_criteres_preenregistres"]
    rapport["controle_A"] = ev["controle_A_vs_scores_historiques_ecart_max"]
    (OUT / "synthese.json").write_text(json.dumps(rapport, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    figures(ye, S2, T2, noms2, T1, T2df, PG)
    pd.set_option("display.width", 250)
    print(T1[["modele", "arbres", "pr_auc", "ic95_pr_auc", "roc_auc", "f1", "precision", "rappel", "ecart_pr_auc_vs_publie"]].round(4).to_string())
    print(T2df[["modele", "pr_auc", "ic95_pr_auc", "roc_auc", "f1", "precision", "rappel", "accuracy", "tp", "fp", "fn", "seuil"]].round(4).to_string())
    print(D2[D2.metrique == "pr_auc"].to_string()); print(resume_g.to_string()); print(EX.round(4).to_string())
    print(json.dumps({k: rapport[k] for k in ("C_moins_D_par_graine_pr_auc", "verdict_preenregistre_phase27")}, ensure_ascii=False))


def figures(y, S, T, noms, T1, T2df, PG):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ordre = ["threshold", "cusum", "isolation_forest", "tcn", "siamese_cnn", "A", "B", "C", "D"]
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.8))
    for m in ordre:
        ls = "--" if m in NOMS_H else "-"
        fpr, tpr, _ = roc_curve(y, S[m]); ax[0].plot(fpr, tpr, ls, lw=1.3, label=f"{noms[m]} ({roc_auc_score(y, S[m]):.3f})")
        p, r, _ = precision_recall_curve(y, S[m]); ax[1].plot(r, p, ls, lw=1.3, label=f"{noms[m]} ({average_precision_score(y, S[m]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=.6); ax[1].axhline(y.mean(), c="k", ls=":", lw=.6, label="hasard")
    ax[0].set(xlabel="taux de faux positifs", ylabel="rappel", title="ROC — Test, sous-ensemble commun (8 797 arbres)")
    ax[1].set(xlabel="rappel", ylabel="précision", title="Précision–rappel — même sous-ensemble")
    for a in ax:
        a.legend(fontsize=6.5)
    plt.tight_layout(); plt.savefig(FIG / "roc_pr_sous_ensemble_commun.png", dpi=120); plt.close()

    fig, axs = plt.subplots(2, 5, figsize=(20, 8))
    for a, m in zip(axs.ravel(), ordre + ["A_seuil_officiel"]):
        cm = confusion_matrix(y, S[m] >= T[m], labels=[0, 1])
        a.imshow(cm, cmap="Blues", norm=matplotlib.colors.LogNorm(vmin=1, vmax=cm.max()))
        for i in range(2):
            for j in range(2):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=11)
        a.set_xticks([0, 1], ["prédit présent", "prédit disparu"], fontsize=7); a.set_yticks([0, 1], ["présent", "disparu"], fontsize=7)
        a.set_title(f"{noms[m]}\nseuil {T[m]:.3g}", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "matrices_confusion_sous_ensemble_commun.png", dpi=110); plt.close()

    fig, ax = plt.subplots(figsize=(10, 5))
    d = T2df[T2df.code.isin(ordre)].set_index("code").loc[ordre]
    lo = d.pr_auc - d.ic95_pr_auc.map(lambda v: v[0]); hi = d.ic95_pr_auc.map(lambda v: v[1]) - d.pr_auc
    col = ["#bbbbbb"] * 5 + ["#1f77b4", "#9ecae1", "#d62728", "#ff9896"]
    ax.bar(range(len(d)), d.pr_auc, yerr=[lo, hi], color=col, capsize=4)
    ax.set_xticks(range(len(d)), [noms[m].split(" — ")[0] if " — " in noms[m] else noms[m] for m in ordre], rotation=30, ha="right", fontsize=8)
    ax.axhline(y.mean(), c="k", ls=":", lw=.8)
    ax.set(ylabel="PR-AUC Test (IC95 bootstrap de blocs 250 m)", title="Sous-ensemble commun — gris : officiels Étape 1 ; bleu : v2 historique ; rouge : réentraînés phase 2.7")
    plt.tight_layout(); plt.savefig(FIG / "pr_auc_ic95_sous_ensemble_commun.png", dpi=120); plt.close()

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(["A", "B", "C", "D", "Ap", "Cp"]):
        v = PG[PG.condition == c].pr_auc
        ax.scatter([i] * len(v), v, s=25); ax.errorbar(i + 0.15, v.mean(), yerr=v.std(), fmt="o", c="k", capsize=3)
    ax.set_xticks(range(6), ["A", "B", "C", "D", "A' (1 km)", "C' (1 km)"]); ax.set(ylabel="PR-AUC Test par graine", title="Dispersion entre graines (seuil F1 par graine sur Val)")
    plt.tight_layout(); plt.savefig(FIG / "pr_auc_par_graine.png", dpi=120); plt.close()


if __name__ == "__main__":
    main()
