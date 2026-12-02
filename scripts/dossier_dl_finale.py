"""OLV-6 — Construction du dossier final Deep Learning (outputs/deep_learning_final/) à partir des résultats EXISTANTS.

    python scripts/dossier_dl_finale.py        (après scripts/verification_dl_finale.py)

Aucune expérience nouvelle : les tableaux sont des consolidations des fichiers sources cités dans la colonne « source » ;
les figures neuves ne font que tracer ces valeurs ; les autres figures sont COPIÉES (les originaux ne sont pas touchés).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "deep_learning_final"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
CMP = ROOT / "outputs" / "comparaison_finale_oqds"
DC = ROOT / "outputs" / "detection_couronnes"
RUN = ROOT / "outputs" / "runs" / "improved_v1"
VERIF = json.loads((OUT / "verification" / "verification.json").read_text(encoding="utf-8"))


def ic(txt):
    a, b = re.findall(r"[-0-9.]+", str(txt))[:2]
    return float(a), float(b)


# ============================================================================ OQDS
BUDGETS = {  # sources : outputs/results/selected_configurations.json, model_comparison_test.csv, history_*.csv,
             # outputs/runs/improved_v1/results/training_histories.csv, summary.json, experiments/onnx/cout_1000_arbres.csv
    "Intensity Change (seuil)": ("règle non apprise", "3 variantes de règle, seuil calibré sur Validation", "—", 0.04, 1.05e-5,
                                 "intensité moyenne 5×5 des rendus NDVI 2019/2020/2021"),
    "CUSUM": ("règle non apprise", "6 variantes (k, relatif), seuil calibré sur Validation", "—", 0.06, 3.0e-5,
              "série d'intensité 3 dates"),
    "Isolation Forest": ("non supervisé", "grille de 3 configurations (350 arbres retenus), entraîné sur négatifs Train", "—", 1.68, 0.0174,
                         "intensités et différences standardisées"),
    "TCN": ("supervisé", "3 configurations × 1 graine, 8 époques", "8", 21.3, 0.0055, "4 statistiques d'intensité × 3 dates"),
    "Siamese CNN initial": ("supervisé", "3 configurations × 1 graine, 6 époques, BCE pondérée", "6", 70.7, 0.0388,
                            "patches RGB 16×16 (8 m) 2019/2021"),
    "Siamese CNN v2 (ensemble 5 graines)": ("supervisé", "4 configurations (graine 0) puis 5 graines ; ≤ 40 époques, patience 7, "
                                            "ReduceLROnPlateau, augmentation", "14/15/12/10/11", 3272.0, 0.905,
                                            "patches RGB 32×32 (16 m) 2019/2021"),
}


def tableau_oqds():
    t1 = pd.read_csv(CMP / "tableau_1_officiel_test_complet.csv")
    t2 = pd.read_csv(CMP / "tableau_2_sous_ensemble_commun.csv")
    t2 = t2[t2.code != "A_seuil_officiel"]           # doublon exact de la ligne A
    rows = []
    for _, r in t1.iterrows():
        b = BUDGETS[r.modele]
        rows.append({"tableau": "T1 — Test historique complet (officiel)", "modele": r.modele, "statut": r.statut,
                     "arbres_test": r.arbres, "positifs_test": r.positifs, "prevalence": round(r.positifs / r.arbres, 4),
                     "accuracy": r.accuracy, "precision": r.precision, "rappel": r.rappel, "f1": r.f1, "ic95_f1": r.ic95_f1,
                     "pr_auc": r.pr_auc, "ic95_pr_auc": r.ic95_pr_auc, "roc_auc": r.roc_auc, "ic95_roc_auc": r.ic95_roc_auc,
                     "tn": r.tn, "fp": r.fp, "fn": r.fn, "tp": r.tp, "seuil": r.seuil, "famille": b[0], "budget_entrainement": b[1],
                     "epoques_effectives": b[2], "duree_entrainement_s": b[3], "inference_ms_par_arbre": b[4], "entrees": b[5],
                     "verification_2026_11_27": "métriques recalculées depuis les prédictions sauvegardées : identiques",
                     "source": "outputs/comparaison_finale_oqds/tableau_1_officiel_test_complet.csv"})
    for _, r in t2.iterrows():
        rows.append({"tableau": "T2 — Sous-ensemble commun 8 797 arbres (comparaison recalage)", "modele": r.modele, "statut": r.statut,
                     "arbres_test": r.arbres, "positifs_test": r.positifs, "prevalence": round(r.positifs / r.arbres, 4),
                     "accuracy": r.accuracy, "precision": r.precision, "rappel": r.rappel, "f1": r.f1, "ic95_f1": r.ic95_f1,
                     "pr_auc": r.pr_auc, "ic95_pr_auc": r.ic95_pr_auc, "roc_auc": r.roc_auc, "ic95_roc_auc": r.ic95_roc_auc,
                     "tn": r.tn, "fp": r.fp, "fn": r.fn, "tp": r.tp, "seuil": r.seuil,
                     "budget_entrainement": "5 graines, hyperparamètres v2" if r.code in ("C", "D") else
                     ("aucun (modèle historique)" if r.code in ("A", "B") else "voir T1"),
                     "source": "outputs/comparaison_finale_oqds/tableau_2_sous_ensemble_commun.csv"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tableau_comparatif_oqds.csv", index=False, sep=";", encoding="utf-8-sig")
    return t1


def tableau_couronnes():
    c = pd.read_csv(DC / "resultats" / "comparaison_test.csv").set_index("modele")
    meta = {
        "reference": ("Référence non apprise (désaturation + Otsu + maxima)", "aucun apprentissage",
                      "grille de 24 configurations sur Validation (≈ 4 min)", "—", "—", "aucune", "demi-résolution 456×304"),
        "yolo11n": ("YOLO11n (Ultralytics 8.4.219)", "affiné depuis COCO", "40 époques complètes, CPU, AdamW, graine 0",
                    "40 (meilleure : 33)", round(18082 / 3600, 2), "COCO", "letterbox 640"),
        "frcnn_mnv3": ("Faster R-CNN MobileNetV3-Large FPN (torchvision)", "affiné depuis COCO",
                       "24 époques prévues ; INTERROMPU vers l'époque 11 (mémoire), non relancé", "≈ 11 (meilleure : 9)",
                       round(18759 / 3600, 2), "COCO", "taille native 912×608"),
    }
    rows = []
    for k, (nom, fam, budget, ep, h, init, entree) in meta.items():
        r = c.loc[k]
        rows.append({"modele": nom, "statut": "évalué une fois sur le Test (seuils figés sur Validation)", "famille": fam,
                     "val_map50_95_critere_choix": r.val_map50_95, "test_map50": r.test_map50, "ic95_map50": r.ic95_map50,
                     "test_map50_95": r.test_map50_95, "ic95_map50_95": r.ic95_map50_95, "test_map75": r.test_map75,
                     "test_precision": r.test_precision, "test_rappel": r.test_rappel, "test_f1": r.test_f1, "ic95_f1": r.ic95_f1,
                     "vp": r.test_vp, "fp": r.test_fp, "fn": r.test_fn, "seuil_score_val": r.test_seuil_score,
                     "ms_par_tuile_cpu": r.ms_par_tuile_cpu, "parametres": int(r.parametres), "taille_mo": r.taille_mo,
                     "budget_entrainement": budget, "epoques": ep, "duree_entrainement_h": h, "initialisation": init, "entree": entree,
                     "verification_2026_11_27": "métriques recalculées depuis les prédictions sauvegardées : identiques",
                     "source": "outputs/detection_couronnes/resultats/comparaison_test.csv"})
    o = VERIF["couronnes"]["yolo11n_onnx_test"]
    rows.append({"modele": "YOLO11n — export ONNX servi (contrôle de concordance)", "statut":
                 "contrôle de reproductibilité du modèle déployé : PAS une nouvelle performance ni un critère de choix",
                 "famille": "même modèle que YOLO11n", "val_map50_95_critere_choix": VERIF["couronnes"]["yolo11n_onnx_val"]["map50_95"],
                 "test_map50": o["map50"], "test_map50_95": o["map50_95"], "test_map75": o["map75"], "test_precision": o["precision"],
                 "test_rappel": o["rappel"], "test_f1": o["f1"], "vp": o["vp"], "fp": o["fp"], "fn": o["fn"], "seuil_score_val": o["seuil_score"],
                 "ms_par_tuile_cpu": round(o["ms_par_tuile_lecture_inference"], 1), "taille_mo": 10.1,
                 "entree": "letterbox carré 640×640 (PyTorch : rectangle 640×448)",
                 "source": "outputs/deep_learning_final/verification/verification.json (lecture + inférence ONNX Runtime)"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tableau_comparatif_couronnes.csv", index=False, sep=";", encoding="utf-8-sig")
    return c


# ============================================================================ figures
def figures(t1, c):
    noms = ["Intensity Change", "CUSUM", "Isolation Forest", "TCN", "Siamese CNN initial", "Siamese CNN v2 (ens. 5)"]
    pr = t1.pr_auc.to_numpy(); lo, hi = zip(*[ic(x) for x in t1.ic95_pr_auc])
    f1 = t1.f1.to_numpy(); flo, fhi = zip(*[ic(x) for x in t1.ic95_f1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    y = np.arange(len(noms))
    for a, v, l, h, titre in ((ax[0], pr, lo, hi, "PR-AUC"), (ax[1], f1, flo, fhi, "F1 (seuil fixé sur Validation)")):
        col = ["#9aa58c"] * 5 + ["#4f6b2a"]
        a.barh(y, v, color=col, xerr=[v - np.array(l), np.array(h) - v], capsize=3, ecolor="#333")
        for i, x in enumerate(v):
            a.text(x + 0.01, i + 0.28, f"{x:.3f}", fontsize=8)
        a.set_title(titre); a.set_xlim(0, 0.8); a.grid(axis="x", alpha=.3)
    ax[0].axvline(237 / 10205, color="#b04a2f", ls="--", lw=1); ax[0].text(0.03, 5.45, "prévalence 0,023", color="#b04a2f", fontsize=8)
    ax[0].set_yticks(y, noms)
    fig.suptitle("OQDS — Test historique complet (10 205 arbres, 237 disparitions) — IC95 bootstrap de blocs 250 m", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / "oqds_test_pr_auc_f1_ic95.png", dpi=150); plt.close(fig)

    mods = [("reference", "Référence\nnon apprise"), ("yolo11n", "YOLO11n"), ("frcnn_mnv3", "Faster R-CNN\nMNv3 (ép. 9)")]
    mets = [("test_map50", "ic95_map50", "mAP50"), ("test_map50_95", "ic95_map50_95", "mAP50-95"), ("test_f1", "ic95_f1", "F1")]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.26
    for j, (m, i_, lab) in enumerate(mets):
        v = np.array([c.loc[k, m] for k, _ in mods]); l, h = zip(*[ic(c.loc[k, i_]) for k, _ in mods])
        ax.bar(np.arange(3) + (j - 1) * w, v, w, yerr=[v - np.array(l), np.array(h) - v], capsize=3, label=lab,
               color=["#c9d3b4", "#8fa36a", "#4f6b2a"][j])
        for i, x in enumerate(v):
            ax.text(i + (j - 1) * w, x + 0.03, f"{x:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(3), [n + "\n(" + f"{c.loc[k, 'ms_par_tuile_cpu']:.0f} ms/tuile CPU)" for k, n in mods], fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.grid(axis="y", alpha=.3)
    ax.set_title("Couronnes — Test OliveTreeCrownsDb (233 tuiles, 679 couronnes) — IC95 bootstrap des 11 photos", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "couronnes_test_map_f1_ic95.png", dpi=150); plt.close(fig)

    copies = {
        CMP / "figures" / "roc_pr_sous_ensemble_commun.png": "oqds_roc_pr_sous_ensemble_commun.png",
        CMP / "figures" / "matrices_confusion_sous_ensemble_commun.png": "oqds_matrices_confusion_sous_ensemble_commun.png",
        CMP / "figures" / "pr_auc_ic95_sous_ensemble_commun.png": "oqds_pr_auc_ic95_sous_ensemble_commun.png",
        CMP / "figures" / "pr_auc_par_graine.png": "oqds_recalage_pr_auc_par_graine.png",
        RUN / "figures" / "pr_curves_original_vs_improved.png": "oqds_pr_initial_vs_v2.png",
        RUN / "figures" / "learning_curves.png": "oqds_v2_courbes_apprentissage.png",
        RUN / "figures" / "report_ablation.png": "oqds_v2_ablations.png",
        ROOT / "outputs" / "audit_recalage_oqds" / "figures" / "carte_vecteurs_2019_2021.png": "oqds_decalage_carte_vecteurs.png",
        ROOT / "outputs" / "audit_recalage_oqds" / "figures" / "points_arbres_image_moyenne.png": "oqds_decalage_points_arbres.png",
        DC / "figures" / "partition_emprises_au_sol_6x6.png": "couronnes_partition_emprises.png",
        DC / "figures" / "exemples_bonnes_detections.png": "couronnes_exemples_bonnes.png",
        DC / "figures" / "exemples_couronnes_manquees.png": "couronnes_exemples_manquees.png",
        DC / "figures" / "exemples_fausses_detections.png": "couronnes_exemples_fausses.png",
        DC / "modeles" / "yolo11n" / "results.png": "couronnes_yolo11n_courbes_entrainement.png",
        DC / "modeles" / "yolo11n" / "BoxPR_curve.png": "couronnes_yolo11n_courbe_pr_validation.png",
    }
    rows = [{"figure": "oqds_test_pr_auc_f1_ic95.png", "origine": "tracée depuis tableau_1_officiel_test_complet.csv"},
            {"figure": "couronnes_test_map_f1_ic95.png", "origine": "tracée depuis detection_couronnes/resultats/comparaison_test.csv"}]
    for src, dst in copies.items():
        shutil.copy2(src, FIG / dst)
        rows.append({"figure": dst, "origine": "copie de " + str(src.relative_to(ROOT)).replace("\\", "/")})
    pd.DataFrame(rows).to_csv(FIG / "index_figures.csv", index=False, sep=";", encoding="utf-8-sig")


def main():
    t1 = tableau_oqds(); c = tableau_couronnes(); figures(t1, c)
    print("dossier écrit :", OUT)


if __name__ == "__main__":
    main()
