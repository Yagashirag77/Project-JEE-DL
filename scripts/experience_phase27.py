"""OLV-6 — Phase 2.7 : expérience contrôlée Siamese v2 historique vs réentraîné sur OQDS 2019/2021 recalé.

Étapes (dans cet ordre ; chaque étape écrit ses sorties sous outputs/recalage_oqds_experimental/phase27/) :
    python scripts/experience_phase27.py verifier      # reproductibilité, gel de la correction et des exclusions, qualité, classes
    python scripts/experience_phase27.py protocole     # pré-enregistrement : seuils, critères de verdict, partition 1 km
    python scripts/experience_phase27.py controle      # le code d'entraînement reproduit-il la graine 0 historique ?
    python scripts/experience_phase27.py entrainer C   # (puis D, Ap, Cp) — 5 graines, sélection sur Validation seulement
    python scripts/experience_phase27.py evaluer       # seuils figés sur Validation, puis Test une seule fois

Conditions :
  A  modèle historique (siamese_ensemble_best.pt, lecture seule) sur patches historiques
  B  modèle historique sur patches 2021 corrigés
  C  nouveau modèle (même architecture / hyperparamètres / graines) entraîné sur patches corrigés
  D  CONTRÔLE ajouté : même protocole que C mais sur patches historiques (mêmes arbres éligibles) → isole l'effet du
     recalage de celui du réentraînement et du sous-ensemble
  Ap / Cp  sensibilité : comme D / C sur une partition en blocs de 1 km (pas une évaluation indépendante)

Rien d'historique n'est modifié : le code d'entraînement est IMPORTÉ de scripts/train_improved.py (mêmes fonctions),
les checkpoints historiques sont lus seulement, les nouveaux sont écrits sous phase27/modeles/.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs" / "recalage_oqds_experimental" / "phase27"
GEL, MOD, RES, FIG = OUT / "gel", OUT / "modeles", OUT / "resultats", OUT / "figures"
DONNEES = ROOT / "data" / "processed" / "runs" / "phase27_recalage"      # patches dérivés (nouveaux fichiers seulement)
PROC = ROOT / "data" / "processed"
HIST = ROOT / "outputs" / "runs" / "improved_v1"
EXP = ROOT / "outputs" / "recalage_oqds_experimental"
X0, Y0 = 706165.0, 4513574.0
SEED = 20261106
N_SEEDS = 5
N_BOOT = 1000
DIST_MAX_M = 70.0            # règle d'éligibilité (scénario B, p90 prédit ≤ 3 px), figée en phase 2.6
NOIR_MAX = 0.80              # règle QC historique (prepare_oqds.py) appliquée au patch 2021 corrigé
BINS_DECALAGE = [0, 6, 10, 14, 1e9]
for p in (GEL, MOD, RES, FIG, DONNEES):
    p.mkdir(parents=True, exist_ok=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ti():
    """Import du code d'entraînement historique sans effet de bord (RUN_ID lu dans sys.argv à l'import)."""
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        import train_improved as t
    finally:
        sys.argv = argv
    assert t.RUN_ID == "improved_v1"
    return t


def rq():
    import recalage_oqds_experimental as r
    return r


# ============================================================================ 1. vérifications et gel
def verifier():
    r = rq()
    R = {"date": time.strftime("%Y-%m-%d %H:%M")}
    # 1.1 reproductibilité des mesures (images seules) : nouvelle exécution complète comparée au cache de la phase 2.6
    tmp = OUT / "reproduction_mesures_denses.csv"
    if not tmp.exists():
        cache0 = r.CACHE
        r.CACHE = tmp
        try:
            r.mesurer()
        finally:
            r.CACHE = cache0
    a, b = pd.read_csv(r.CACHE), pd.read_csv(tmp)
    identique = a.shape == b.shape and a.equals(b)
    R["reproduction_mesures"] = {"cache": str(r.CACHE.relative_to(ROOT)), "sha256_cache": sha256(r.CACHE),
                                 "sha256_reproduction": sha256(tmp), "identiques": bool(identique),
                                 "ecart_max": float(np.nanmax(np.abs(a.select_dtypes("number").to_numpy() - b.select_dtypes("number").to_numpy()))) if a.shape == b.shape else None}
    if not identique:
        (GEL / "verification.json").write_text(json.dumps(R, indent=1, ensure_ascii=False), encoding="utf-8")
        raise SystemExit("ARRÊT : les mesures de correction ne sont pas reproductibles (voir gel/verification.json)")
    # 1.2 ajustement de la spline (deux fois) : déterminisme ; uniquement des centres de tuiles et des décalages image-image
    df = a
    ok = r.fiables(df, 2019, 2021).to_numpy()
    X = np.c_[(df.x - X0) / 1000, (Y0 - df.y) / 1000][ok]
    D = np.c_[df["2019_2021_dl"], df["2019_2021_dc"]][ok]
    f = pd.read_csv(PROC / "oqds_features_splits.csv")                     # arbres utilisables, partition historique
    qc = pd.read_csv(PROC / "oqds_qc_all.csv", usecols=["row", "col"])
    Xp = np.c_[(f.x - X0) / 1000, (Y0 - f.y) / 1000]
    m1, m2 = r.ChampRBF(0.0).fit(X, D), r.ChampRBF(0.0).fit(X, D)
    d1, d2 = m1.predict(Xp), m2.predict(Xp)
    R["spline"] = {"methode": "M5_champ_regulier_tps (scipy RBFInterpolator, thin_plate_spline, smoothing=0)",
                   "rayon_max_extrapolation_km": 0.3, "tuiles_ajustement": int(ok.sum()),
                   "filtres_tuiles": {"pic_min": r.PIC_MIN, "ratio_second_pic_min": r.RATIO_MIN, "auto_similarite_max": r.AUTOSIM_MAX},
                   "deterministe": bool(np.array_equal(d1, d2, equal_nan=True)),
                   "entrees": "centres des tuiles (x, y) et décalages mesurés image 2019 ↔ image 2021 ; aucune étiquette, aucun point d'arbre",
                   "sha256_script_recalage": sha256(ROOT / "scripts" / "recalage_oqds_experimental.py"),
                   "sha256_script_audit": sha256(ROOT / "scripts" / "audit_recalage_oqds.py"), "scipy": __import__("scipy").__version__}
    import inspect
    src = inspect.getsource(r.ChampRBF) + inspect.getsource(r.fiables)
    R["spline"]["verification_code_sans_etiquette"] = {k: (k in src) for k in ("is.infect", "target", "year", "pts_OQDS")}
    # 1.3 correction appliquée par arbre : décalage arrondi au pixel (copie exacte de pixels, pas de flou d'interpolation)
    dist = r.distance_plus_proche(X, Xp)
    fini = np.isfinite(d1).all(1)
    dl = np.where(fini, np.round(d1[:, 0]), 0).astype(int)
    dc = np.where(fini, np.round(d1[:, 1]), 0).astype(int)
    elig_dist = fini & (dist <= DIST_MAX_M)
    # 1.4 patches 32×32 corrigés (2021 lu en p + d), mêmes règles de bord que l'historique (réplication)
    out = DONNEES / "oqds_rgb32_2021_corrige.npy"
    import rasterio
    with rasterio.open(ROOT / "data" / "raw" / "repository" / "raster_data" / "2021_WV2_RGB.tif") as s:
        rgb = s.read([1, 2, 3])
    H, W = rgb.shape[1:]
    n_all = len(qc)
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(n_all, 3, 32, 32))
    hist21 = np.load(PROC / "runs" / "improved_v1" / "oqds_rgb32_2021.npy", mmap_mode="r")
    arr[:] = hist21[:]                                   # arbres non utilisables / non éligibles : patch historique inchangé
    off = np.arange(-16, 16)
    pi = f.patch_index.to_numpy(int)
    rows = qc.row.to_numpy(int)[pi] + dl
    cols = qc["col"].to_numpy(int)[pi] + dc
    for lo in range(0, len(f), 8192):
        rr = np.clip(rows[lo:lo + 8192, None, None] + off[None, :, None], 0, H - 1)
        cc = np.clip(cols[lo:lo + 8192, None, None] + off[None, None, :], 0, W - 1)
        arr[pi[lo:lo + 8192]] = rgb[:, rr, cc].transpose(1, 0, 2, 3)
    arr.flush()
    del rgb
    noir = (np.asarray(arr[pi]) == 0).all(1).mean((1, 2))
    # contrôle : avec un décalage nul, la même extraction redonne exactement les patches historiques
    z = np.flatnonzero((dl == 0) & (dc == 0))[:500]
    R["controle_extraction_decalage_nul_identique"] = bool(np.array_equal(np.asarray(arr[pi[z]]), np.asarray(hist21[pi[z]]))) if len(z) else None
    eligible = elig_dist & (noir <= NOIR_MAX)
    g = pd.DataFrame({"tree_id": f.tree_id, "patch_index": pi, "split": f.split, "spatial_block": f.spatial_block, "x": f.x, "y": f.y,
                      "d_ligne_px": np.round(d1[:, 0], 3), "d_colonne_px": np.round(d1[:, 1], 3), "dl_applique": dl, "dc_applique": dc,
                      "norme_decalage_px": np.round(np.hypot(d1[:, 0], d1[:, 1]), 3), "distance_mesure_m": np.round(dist, 1),
                      "fraction_noire_2021_corrige": np.round(noir, 4), "eligible": eligible,
                      "motif_exclusion": np.where(~fini, "hors_portee_spline", np.where(dist > DIST_MAX_M, "distance_>70m",
                                                  np.where(noir > NOIR_MAX, "patch_corrige_noir_>80%", "")))})
    g.to_csv(GEL / "correction_par_arbre.csv", index=False)
    R["correction"] = {"regle_eligibilite": f"distance à une tuile fiable ≤ {DIST_MAX_M} m (p90 prédit ≤ 3 px) ET fraction noire du patch 2021 corrigé ≤ {NOIR_MAX}",
                       "arrondi": "décalage arrondi au pixel entier (résidu de quantification ≤ 0,5 px par axe)",
                       "fichier_patches": str(out.relative_to(ROOT)), "sha256_patches": sha256(out),
                       "sha256_correction_par_arbre": sha256(GEL / "correction_par_arbre.csv"),
                       "motifs_exclusion": g.motif_exclusion.replace("", "eligible").value_counts().to_dict()}
    # 1.5 qualité du recalage par partition (géométrie des points, aucune étiquette), sur les arbres éligibles
    L, F = r.charger_luminances()
    q = {}
    for s in ("train", "val", "test"):
        sub = g[(g.split == s).to_numpy() & eligible]
        if len(sub) > 12000:
            sub = sub.sample(12000, random_state=SEED)
        P = pd.DataFrame({"x": sub.x, "y": sub.y, "r": (Y0 - sub.y) / 0.5, "c": (sub.x - X0) / 0.5, "split": s,
                          "cellule": (sub.x // 1000).astype(int) * 10000 + (sub.y // 1000).astype(int)}).reset_index(drop=True)
        Dk = np.c_[sub.dl_applique, sub.dc_applique].astype(float)   # décalage réellement appliqué aux patches (arrondi)
        ref = r.evaluer_points(P, L, F, 2019, np.zeros((len(P), 2)))["detail"]
        brut = r.residus_arbre_par_arbre(P, L, F, 2021, np.zeros((len(P), 2)))
        corr = r.residus_arbre_par_arbre(P, L, F, 2021, Dk)
        v = r.evaluer_points(P, L, F, 2021, Dk, ref)
        q[s] = {"arbres_evalues": int(len(P)), "tache_residu_global_px": v.get("points_residu_global_px"),
                "cellules_residu_inf_1_5px": v.get("points_part_cellules_residu_inf_1_5px"),
                "brut": {k: brut[k] for k in ("part_bien_apparies", "residu_mediane_px", "residu_part_inf_1px", "residu_part_inf_2px")},
                "corrige": {k: corr[k] for k in ("part_bien_apparies", "ncc32_a_la_position_corrigee_mediane", "residu_mediane_px",
                                                 "residu_part_inf_1px", "residu_part_inf_2px", "residu_part_au_bord_4px")}}
        print(s, q[s], flush=True)
    R["qualite_par_partition"] = q
    del L, F
    # 1.6 proportions de classes et biais (étiquettes lues ICI SEULEMENT, après gel de la règle)
    g["target"] = f.target.to_numpy()
    cl = []
    for s in ("train", "val", "test"):
        for nom, m in (("avant_exclusion", g.split == s), ("eligibles", (g.split == s) & g.eligible), ("exclus", (g.split == s) & ~g.eligible)):
            sub = g[m]
            cl.append({"partition": s, "ensemble": nom, "arbres": int(len(sub)), "positifs": int(sub.target.sum()),
                       "prevalence": round(float(sub.target.mean()), 4) if len(sub) else None, "blocs_250m": int(sub.spatial_block.nunique())})
    cl = pd.DataFrame(cl)
    cl.to_csv(RES / "proportions_classes.csv", index=False)
    R["proportions_classes"] = cl.to_dict(orient="records")
    biais = {}
    for s in ("train", "val", "test", "tout"):
        sub = g if s == "tout" else g[g.split == s]
        pe, ne = sub[sub.target == 1].eligible.mean(), sub[sub.target == 0].eligible.mean()
        biais[s] = {"part_positifs_conserves": round(float(pe), 3), "part_negatifs_conserves": round(float(ne), 3),
                    "norme_decalage_mediane_eligibles": round(float(sub[sub.eligible].norme_decalage_px.median()), 2),
                    "norme_decalage_mediane_exclus": round(float(sub[~sub.eligible].norme_decalage_px.median()), 2) if (~sub.eligible).any() else None,
                    "blocs_entierement_exclus": int((sub.groupby("spatial_block").eligible.sum() == 0).sum())}
    from scipy.stats import fisher_exact
    t = pd.crosstab(g.eligible, g.target)
    biais["test_fisher_exclusion_vs_classe"] = {"table": t.to_dict(), "p_value": float(fisher_exact(t.to_numpy())[1])}
    R["biais_exclusion"] = biais
    (GEL / "verification.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: R[k] for k in ("reproduction_mesures", "correction", "biais_exclusion")}, indent=1, ensure_ascii=False, default=float))


# ============================================================================ 2. protocole pré-enregistré
def protocole():
    from sklearn.model_selection import StratifiedGroupKFold
    g = pd.read_csv(GEL / "correction_par_arbre.csv")
    f = pd.read_csv(PROC / "oqds_features_splits.csv", usecols=["tree_id", "target"])
    g = g.merge(f, on="tree_id")
    e = g[g.eligible].reset_index(drop=True)
    # partition de sensibilité en blocs de 1 km (mêmes règles que prepare_oqds.py : StratifiedGroupKFold(7), graine figée)
    grp = (np.floor(e.x / 1000).astype(int).astype(str) + "_" + np.floor(e.y / 1000).astype(int).astype(str))
    sgk = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fold = np.full(len(e), -1)
    for k, (_, idx) in enumerate(sgk.split(e, e.target, grp)):
        fold[idx] = k
    # règle fixée a priori : test = premier pli contenant les deux classes, validation = pli suivant contenant les deux classes
    ok = [k for k in range(7) if e.target[fold == k].nunique() == 2]
    k_test, k_val = ok[0], ok[1]
    split1km = np.where(fold == k_test, "test", np.where(fold == k_val, "val", "train"))
    p1 = pd.DataFrame({"tree_id": e.tree_id, "bloc_1km": grp, "pli": fold, "split_1km": split1km})
    p1.to_csv(GEL / "partition_1km.csv", index=False)
    resume1 = p1.assign(target=e.target).groupby("split_1km").agg(arbres=("tree_id", "size"), positifs=("target", "sum"),
                                                                   blocs=("bloc_1km", "nunique")).reset_index().to_dict(orient="records")
    P = {"date": time.strftime("%Y-%m-%d %H:%M"),
         "statut": "PRÉ-ENREGISTRÉ avant tout entraînement et tout calcul sur le Test de la phase 2.7",
         "correction": {"fichier": "gel/correction_par_arbre.csv", "sha256": sha256(GEL / "correction_par_arbre.csv")},
         "arbres_evalues": "arbres utilisables éligibles (colonne eligible) ; mêmes arbres pour A, B, C, D dans chaque partition",
         "architecture_hyperparametres": "v2_p32_bce de frozen_choices.json (improved_v1), code importé de train_improved.py, inchangé",
         "graines": [SEED + 1000 * k for k in range(N_SEEDS)],
         "normalisation": "recalculée sur le Train de chaque condition entraînée (règle historique : Train seulement, fenêtre 32×32) ; A et B utilisent la normalisation du modèle historique",
         "selection": "early stopping sur PR-AUC Validation (règle historique), aucune sélection sur Test",
         "seuil": "pour CHAQUE condition : seuil F1-optimal de l'ensemble (moyenne des 5 graines) sur la Validation éligible de cette condition ; "
                  "A est aussi rapporté au seuil officiel 0.718514 pour référence",
         "test": "calculé une seule fois, après écriture de resultats/seuils_geles.json",
         "intervalles": f"bootstrap de blocs spatiaux de 250 m (spatial_block historique), {N_BOOT} tirages, graine {SEED} ; sensibilité : blocs de 1 km",
         "comparaisons_appariees": ["B-A", "C-A", "C-B", "D-A", "C-D"],
         "effet_du_recalage": "C − D (même protocole d'entraînement, mêmes arbres, seule la géométrie de 2021 diffère)",
         "criteres_verdict": {
             "1_recalage_prometteur": "IC95 de Δ PR-AUC (C − D, blocs 250 m) > 0 ET Δ PR-AUC (Cp − Ap, partition 1 km) > 0",
             "3_non_benefique": "borne haute de l'IC95 de Δ PR-AUC (C − D) < +0,02 ET Δ PR-AUC (Cp − Ap) ≤ 0",
             "2_effet_incertain": "tous les autres cas"},
         "partition_1km": {"regle": "StratifiedGroupKFold(7, shuffle, graine 20261106) sur blocs de 1 km des arbres éligibles ; test = premier pli "
                                     "avec les deux classes, validation = suivant", "pli_test": int(k_test), "pli_val": int(k_val), "resume": resume1,
                           "statut": "analyse de SENSIBILITÉ (mêmes données, test historique déjà consulté) ; PAS une évaluation indépendante"},
         "avertissement": "Le Test historique a déjà été consulté à l'Étape 1 ; aucun résultat de cette phase ne constitue une confirmation indépendante."}
    (GEL / "protocole_preenregistre.json").write_text(json.dumps(P, indent=1, ensure_ascii=False, default=int), encoding="utf-8")
    P["sha256_protocole"] = sha256(GEL / "protocole_preenregistre.json")
    print(json.dumps(P, indent=1, ensure_ascii=False, default=int))


# ============================================================================ 3. données
def charger(condition):
    """Renvoie (a19, a21, parts, y) pour une condition : patches mémoire, partitions (DataFrames), étiquettes."""
    t = ti()
    g = pd.read_csv(GEL / "correction_par_arbre.csv")
    f = pd.read_csv(PROC / "oqds_features_splits.csv", usecols=["tree_id", "target", "spatial_block", "patch_index"])
    e = g[g.eligible][["tree_id", "split", "norme_decalage_px", "x", "y"]].merge(f, on="tree_id")
    if condition in ("Ap", "Cp"):
        p1 = pd.read_csv(GEL / "partition_1km.csv")
        e = e.merge(p1[["tree_id", "split_1km", "bloc_1km"]], on="tree_id")
        e["split"] = e.split_1km
    a19 = np.load(PROC / "runs" / "improved_v1" / "oqds_rgb32_2019.npy", mmap_mode="r")
    a21 = np.load((DONNEES / "oqds_rgb32_2021_corrige.npy") if condition in ("B", "C", "Cp") else
                  (PROC / "runs" / "improved_v1" / "oqds_rgb32_2021.npy"), mmap_mode="r")
    parts = {s: e[e.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: parts[s].target.to_numpy(np.uint8) for s in parts}
    return t, a19, a21, parts, y


def normalisation(a19, a21, idx):
    s1 = np.zeros(3); s2 = np.zeros(3); cnt = 0
    for arr in (a19, a21):
        for lo in range(0, len(idx), 4096):
            z = arr[idx[lo:lo + 4096]].astype(np.float64) / 255.0
            s1 += z.sum((0, 2, 3)); s2 += (z * z).sum((0, 2, 3)); cnt += z.shape[0] * z.shape[2] * z.shape[3]
    mean = s1 / cnt
    return mean, np.sqrt(np.maximum(s2 / cnt - mean ** 2, 1e-6))


# ============================================================================ 4. contrôle de reproductibilité de l'entraînement
def controle():
    """Ré-entraîne la graine 0 historique (données et partition complètes) avec le code importé et compare au checkpoint."""
    import torch
    t = ti()
    frame = pd.read_csv(PROC / "oqds_features_splits.csv")
    parts = {s: frame[frame.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    y = {s: parts[s].target.to_numpy(np.uint8) for s in parts}
    a19 = np.load(PROC / "runs" / "improved_v1" / "oqds_rgb32_2019.npy", mmap_mode="r")
    a21 = np.load(PROC / "runs" / "improved_v1" / "oqds_rgb32_2021.npy", mmap_mode="r")
    nz = np.load(HIST / "models" / "rgb_normalization_train_only.npz")
    mean, std = normalisation(a19, a21, parts["train"].patch_index.to_numpy(int))
    cfg = json.loads((HIST / "results" / "frozen_choices.json").read_text(encoding="utf-8"))["chosen_config"]
    data = {s: t.Pairs(a19, a21, parts[s].patch_index.to_numpy(int), y[s], mean, std, cfg["patch"]) for s in ("train", "val")}
    ck = MOD / "controle_seed0_historique.pt"
    _, hist, best, best_ep, dur = t.train(cfg, data, y["val"], SEED, ck)
    h0 = pd.read_csv(HIST / "results" / "training_histories.csv")
    h0 = h0[(h0.config == cfg["name"]) & (h0.seed == 0)]
    w_new = torch.load(ck, map_location="cpu", weights_only=True)
    w_old = torch.load(HIST / "models" / f"{cfg['name']}_seed0.pt", map_location="cpu", weights_only=True)
    ecart = max(float((w_new[k].float() - w_old[k].float()).abs().max()) for k in w_old)
    n = min(len(hist), len(h0))
    R = {"normalisation_identique": bool(np.allclose(mean, nz["mean"]) and np.allclose(std, nz["std"])),
         "epoques_historique": int(len(h0)), "epoques_reentrainement": int(len(hist)),
         "best_val_pr_auc_historique": float(h0.val_pr_auc.max()), "best_val_pr_auc_reentrainement": float(best),
         "ecart_max_val_pr_auc_par_epoque": float(np.abs(hist.val_pr_auc.to_numpy()[:n] - h0.val_pr_auc.to_numpy()[:n]).max()),
         "ecart_max_poids": ecart, "duree_s": round(dur, 1)}
    R["reproduit_bit_pour_bit"] = bool(ecart == 0.0)
    (RES / "controle_reproductibilite.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(R)


# ============================================================================ 5. entraînement (Validation seulement)
def entrainer(condition):
    assert condition in ("C", "D", "Ap", "Cp")
    assert (GEL / "protocole_preenregistre.json").exists(), "protocole non pré-enregistré"
    t, a19, a21, parts, y = charger(condition)
    cfg = json.loads((HIST / "results" / "frozen_choices.json").read_text(encoding="utf-8"))["chosen_config"]
    tr = parts["train"].patch_index.to_numpy(int)
    mean, std = normalisation(a19, a21, tr)
    data = {s: t.Pairs(a19, a21, parts[s].patch_index.to_numpy(int), y[s], mean, std, cfg["patch"]) for s in ("train", "val")}
    hists, val_scores = [], []
    for k in range(N_SEEDS):
        ck = MOD / f"{condition}_seed{k}.pt"
        model, hist, best, best_ep, dur = t.train(cfg, data, y["val"], SEED + 1000 * k, ck)
        hists.append(hist.assign(condition=condition, seed=k, best_val_pr_auc=best, best_epoch=best_ep, duree_s=dur))
        val_scores.append(t.predict(model, data["val"]))
    pd.concat(hists).to_csv(RES / f"historique_entrainement_{condition}.csv", index=False)
    np.savez(MOD / f"{condition}_normalisation_train.npz", mean=mean, std=std)
    np.save(RES / f"scores_val_{condition}.npy", np.array(val_scores))
    print(f"{condition} : terminé", flush=True)


# ============================================================================ 6. évaluation
def charger_modeles(condition, t):
    import torch
    cfg = json.loads((HIST / "results" / "frozen_choices.json").read_text(encoding="utf-8"))["chosen_config"]
    if condition in ("A", "B"):
        ck = torch.load(HIST / "models" / "siamese_ensemble_best.pt", map_location="cpu", weights_only=False)
        sds, mean, std = ck["state_dicts"], ck["rgb_mean"], ck["rgb_std"]
    else:
        sds = [torch.load(MOD / f"{condition}_seed{k}.pt", map_location="cpu", weights_only=True) for k in range(N_SEEDS)]
        z = np.load(MOD / f"{condition}_normalisation_train.npz")
        mean, std = z["mean"], z["std"]
    models = []
    for sd in sds:
        m = t.SiameseV2(cfg["width"], cfg["dropout"])
        m.load_state_dict(sd)
        models.append(m.to(t.DEVICE))
    return models, mean, std, cfg


def scores(condition, split):
    t, a19, a21, parts, y = charger(condition)
    models, mean, std, cfg = charger_modeles(condition, t)
    data = t.Pairs(a19, a21, parts[split].patch_index.to_numpy(int), y[split], mean, std, cfg["patch"])
    return np.mean([t.predict(m, data) for m in models], 0), parts[split], y[split]


def metriques(y, s, thr):
    t = ti()
    return t.metrics(y, s, thr)


def bootstrap(y, S, thr, blocs, n=N_BOOT, graine=SEED):
    """Pour chaque tirage de blocs (avec remise) : métriques de chaque condition (seuils figés) et différences appariées."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(graine)
    ub = np.unique(blocs)
    idx_b = {b: np.flatnonzero(blocs == b) for b in ub}
    rows = []
    for _ in range(n):
        idx = np.concatenate([idx_b[b] for b in rng.choice(ub, len(ub), replace=True)])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        row = {}
        for c, s in S.items():
            sb = s[idx]
            pred = sb >= thr[c]
            tp = int((pred & (yb == 1)).sum()); fp = int((pred & (yb == 0)).sum()); fn = int((~pred & (yb == 1)).sum())
            prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
            row.update({f"{c}_pr_auc": average_precision_score(yb, sb), f"{c}_roc_auc": roc_auc_score(yb, sb),
                        f"{c}_precision": prec, f"{c}_recall": rec, f"{c}_f1": 2 * prec * rec / max(prec + rec, 1e-12),
                        f"{c}_accuracy": float((pred == (yb == 1)).mean())})
        rows.append(row)
    return pd.DataFrame(rows)


def ic(B, col):
    v = B[col].dropna().to_numpy()
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def evaluer():
    assert all((MOD / f"{c}_seed{k}.pt").exists() for c in ("C", "D", "Ap", "Cp") for k in range(N_SEEDS)), "entraînements incomplets"
    # 6.1 seuils figés sur Validation, AVANT tout calcul Test
    seuils, val = {}, {}
    for c in ("A", "B", "C", "D"):
        s, p, yv = scores(c, "val")
        val[c] = (s, yv)
    for c in ("Ap", "Cp"):
        s, p, yv = scores(c, "val")
        val[c] = (s, yv)
    t = ti()
    for c, (s, yv) in val.items():
        seuils[c] = t.threshold_f1(yv, s)
    seuils["A_officiel"] = 0.718514084815979
    (RES / "seuils_geles.json").write_text(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "seuils": seuils,
                                                       "regle": "F1-optimal sur la Validation éligible de chaque condition",
                                                       "val_pr_auc": {c: float(__import__("sklearn.metrics", fromlist=["x"]).average_precision_score(v[1], v[0])) for c, v in val.items()}},
                                                      indent=1), encoding="utf-8")
    # 6.2 Test (une seule fois)
    S, info = {}, {}
    for c in ("A", "B", "C", "D"):
        s, p, yt = scores(c, "test")
        S[c] = s
        info[c] = p
    y = yt
    p = info["A"]
    assert all((info[c].tree_id.to_numpy() == p.tree_id.to_numpy()).all() for c in S), "arbres différents entre conditions"
    # contrôle : A reproduit les scores historiques sur ces arbres
    th = pd.read_csv(HIST / "results" / "test_predictions.csv").set_index("tree_id").loc[p.tree_id, "score_ensemble"].to_numpy()
    controle_A = float(np.abs(th - S["A"]).max())
    S1, p1, y1 = {}, None, None
    for c in ("Ap", "Cp"):
        s, pp, yy = scores(c, "test")
        S1[c], p1, y1 = s, pp, yy
    pd.DataFrame({"tree_id": p.tree_id, "y_true": y, "spatial_block": p.spatial_block, "norme_decalage_px": p.norme_decalage_px,
                  **{f"score_{c}": S[c] for c in S}}).to_csv(RES / "predictions_test.csv", index=False)
    pd.DataFrame({"tree_id": p1.tree_id, "y_true": y1, "bloc_1km": p1.bloc_1km, **{f"score_{c}": S1[c] for c in S1}}).to_csv(
        RES / "predictions_test_partition_1km.csv", index=False)
    # 6.3 métriques ponctuelles
    lignes = []
    thr = {c: seuils[c] for c in S}
    for c in S:
        lignes.append({"condition": c, "partition": "historique (blocs 250 m)", "seuil": thr[c], **metriques(y, S[c], thr[c])})
    lignes.append({"condition": "A@seuil_officiel", "partition": "historique (blocs 250 m)", "seuil": seuils["A_officiel"],
                   **metriques(y, S["A"], seuils["A_officiel"])})
    for c in S1:
        lignes.append({"condition": c, "partition": "sensibilité blocs 1 km", "seuil": seuils[c], **metriques(y1, S1[c], seuils[c])})
    M = pd.DataFrame(lignes)
    M.to_csv(RES / "metriques_test.csv", index=False)
    # 6.4 bootstrap (250 m), différences appariées ; sensibilité : bootstrap 1 km sur la même partition
    bl250 = p.spatial_block.to_numpy()
    bl1k = (np.floor(p.x / 1000).astype(int).astype(str) + "_" + np.floor(p.y / 1000).astype(int).astype(str)).to_numpy()
    out = {"controle_A_vs_scores_historiques_ecart_max": controle_A, "n_test": int(len(y)), "positifs_test": int(y.sum()),
           "blocs_250m": int(len(np.unique(bl250))), "blocs_1km": int(len(np.unique(bl1k))), "seuils": seuils}
    for nom_b, bl in (("blocs_250m", bl250), ("blocs_1km", bl1k)):
        B = bootstrap(y, S, thr, bl)
        out[nom_b] = {"tirages_valides": int(len(B)), "ic95": {}, "differences": {}}
        for c in S:
            out[nom_b]["ic95"][c] = {m: ic(B, f"{c}_{m}") for m in ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy")}
        for a_, b_ in (("B", "A"), ("C", "A"), ("C", "B"), ("D", "A"), ("C", "D")):
            d = {}
            for m in ("pr_auc", "roc_auc", "f1", "recall", "precision"):
                v = (B[f"{a_}_{m}"] - B[f"{b_}_{m}"]).to_numpy()
                obs = float(M[(M.condition == a_)][m].iloc[0] - M[(M.condition == b_)][m].iloc[0])
                d[m] = {"observe": round(obs, 4), "ic95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)],
                        "part_tirages_positifs": round(float((v > 0).mean()), 3)}
            out[nom_b]["differences"][f"{a_}-{b_}"] = d
    # 6.5 partition 1 km : bootstrap par blocs de 1 km de Cp − Ap
    bl = p1.bloc_1km.to_numpy()
    B1 = bootstrap(y1, S1, {c: seuils[c] for c in S1}, bl)
    out["partition_1km"] = {"n_test": int(len(y1)), "positifs_test": int(y1.sum()), "blocs": int(len(np.unique(bl))), "tirages_valides": int(len(B1)),
                            "ic95": {c: {m: ic(B1, f"{c}_{m}") for m in ("pr_auc", "roc_auc", "f1")} for c in S1},
                            "difference_Cp-Ap": {m: {"observe": round(float(M[M.condition == "Cp"][m].iloc[0] - M[M.condition == "Ap"][m].iloc[0]), 4),
                                                     "ic95": [round(float(np.percentile((B1[f'Cp_{m}'] - B1[f'Ap_{m}']), q)), 4) for q in (2.5, 97.5)]}
                                                 for m in ("pr_auc", "roc_auc", "f1")}}
    # 6.6 selon le décalage initial (norme du champ à l'arbre)
    from sklearn.metrics import average_precision_score, roc_auc_score
    par_dec = []
    for lo, hi in zip(BINS_DECALAGE[:-1], BINS_DECALAGE[1:]):
        m = (p.norme_decalage_px >= lo).to_numpy() & (p.norme_decalage_px < hi).to_numpy()
        row = {"decalage_px": f"[{lo}, {hi if hi < 1e8 else '∞'})", "arbres": int(m.sum()), "positifs": int(y[m].sum()), "blocs": int(len(np.unique(bl250[m])))}
        if y[m].sum() >= 5 and (y[m] == 0).sum() >= 5:
            Bm = bootstrap(y[m], {c: S[c][m] for c in S}, thr, bl250[m], n=500)
            for c in S:
                row[f"{c}_pr_auc"] = round(float(average_precision_score(y[m], S[c][m])), 4)
                row[f"{c}_roc_auc"] = round(float(roc_auc_score(y[m], S[c][m])), 4)
            for a_, b_ in (("C", "D"), ("B", "A"), ("C", "A")):
                v = (Bm[f"{a_}_pr_auc"] - Bm[f"{b_}_pr_auc"]).dropna()
                row[f"{a_}-{b_}_pr_auc"] = round(row[f"{a_}_pr_auc"] - row[f"{b_}_pr_auc"], 4)
                row[f"{a_}-{b_}_ic95"] = [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else None
        par_dec.append(row)
    pd.DataFrame(par_dec).to_csv(RES / "performance_selon_decalage.csv", index=False)
    out["selon_decalage"] = par_dec
    # 6.7 verdict selon les critères pré-enregistrés
    d = out["blocs_250m"]["differences"]["C-D"]["pr_auc"]
    d1 = out["partition_1km"]["difference_Cp-Ap"]["pr_auc"]["observe"]
    if d["ic95"][0] > 0 and d1 > 0:
        verdict = "1 — Recalage prometteur, expérience complémentaire justifiée"
    elif d["ic95"][1] < 0.02 and d1 <= 0:
        verdict = "3 — Recalage non bénéfique pour la prédiction"
    else:
        verdict = "2 — Effet incertain, nouvelles données nécessaires"
    out["verdict_selon_criteres_preenregistres"] = verdict
    (RES / "evaluation.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    figures(y, S, thr, M, p, y1, S1, seuils)
    print(M.round(4).to_string())
    print(json.dumps({k: out[k] for k in ("controle_A_vs_scores_historiques_ecart_max", "verdict_selon_criteres_preenregistres")}, ensure_ascii=False))


def figures(y, S, thr, M, p, y1, S1, seuils):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve
    noms = {"A": "A historique / images historiques", "B": "B historique / images corrigées", "C": "C réentraîné / images corrigées",
            "D": "D réentraîné / images historiques (contrôle)", "Ap": "A' 1 km / images historiques", "Cp": "C' 1 km / images corrigées"}
    for jeu, yy, SS, suffixe in ((("A", "B", "C", "D"), y, S, "partition_historique"), (("Ap", "Cp"), y1, S1, "partition_1km")):
        fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
        for c in jeu:
            fpr, tpr, _ = roc_curve(yy, SS[c]); ax[0].plot(fpr, tpr, label=f"{noms[c]} (AUC {roc_auc_score(yy, SS[c]):.3f})")
            pr, rc, _ = precision_recall_curve(yy, SS[c]); ax[1].plot(rc, pr, label=f"{noms[c]} (AP {average_precision_score(yy, SS[c]):.3f})")
        ax[0].plot([0, 1], [0, 1], "k--", lw=0.6); ax[1].axhline(yy.mean(), c="k", ls="--", lw=0.6, label="hasard")
        ax[0].set(xlabel="taux de faux positifs", ylabel="rappel", title=f"ROC — Test ({suffixe})")
        ax[1].set(xlabel="rappel", ylabel="précision", title=f"Précision–rappel — Test ({suffixe})")
        for a in ax:
            a.legend(fontsize=7)
        plt.tight_layout(); plt.savefig(FIG / f"roc_pr_{suffixe}.png", dpi=110); plt.close()
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
    for a, c in zip(ax, ("A", "B", "C", "D")):
        cm = confusion_matrix(y, S[c] >= thr[c], labels=[0, 1])
        a.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=12)
        a.set_xticks([0, 1], ["prédit sain", "prédit disparu"]); a.set_yticks([0, 1], ["sain", "disparu"])
        a.set_title(f"{noms[c]}\nseuil {thr[c]:.3f}", fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "matrices_confusion.png", dpi=110); plt.close()
    d = pd.read_csv(RES / "performance_selon_decalage.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for c in ("A", "B", "C", "D"):
        if f"{c}_pr_auc" in d:
            ax.plot(d.decalage_px, d[f"{c}_pr_auc"], marker="o", label=noms[c])
    ax.set(xlabel="norme du décalage initial 2019→2021 à l'arbre (px de 0,5 m)", ylabel="PR-AUC (Test)", title="Performance selon le décalage initial")
    ax.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIG / "performance_selon_decalage.png", dpi=110); plt.close()


def main():
    etape = sys.argv[1]
    if etape == "verifier":
        verifier()
    elif etape == "protocole":
        protocole()
    elif etape == "controle":
        controle()
    elif etape == "entrainer":
        entrainer(sys.argv[2])
    elif etape == "evaluer":
        evaluer()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
