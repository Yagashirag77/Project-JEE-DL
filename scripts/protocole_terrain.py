"""OLV-6 — protocole de validation terrain (fiche §1.3.5 : statut confirmé, indicateurs terrain).

Trois modes :
  preparer : à partir de alertes.csv (inferer_nouvelle_zone.py), construit la liste d'inspection :
             strate A = alertes dans le budget (2 % des arbres par défaut, alertes fortes d'abord), toutes visitées ;
             strates N1..N5 = tirage aléatoire de contrôle parmi les non-alertes, stratifié par quintile de score
             (5 % des arbres par défaut, répartis selon le score), pour estimer le rappel. Chaque arbre reçoit son poids d'échantillonnage.
             Écrit liste_inspection.csv (à remplir sur le terrain) et codes_statut.json.
  evaluer  : lit la liste remplie et calcule les indicateurs : précision des alertes, rappel estimé (pondéré),
             PR-AUC pondérée, rappel par catégorie de statut, IC95 par bootstrap des blocs, indicateurs pratiques.
  simuler  : vérifie le protocole sur le test OQDS (statut terrain simulé par l'étiquette OQDS) et compare les
             estimations aux vraies valeurs calculées sur tous les arbres. Répète le tirage 200 fois.
Exemples :
  python scripts/protocole_terrain.py preparer --alertes sorties/zone1/alertes.csv --sortie sorties/zone1/terrain
  python scripts/protocole_terrain.py evaluer  --liste sorties/zone1/terrain/liste_inspection.csv --sortie sorties/zone1/terrain
  python scripts/protocole_terrain.py simuler
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
STATUTS = {
    "present_sain": "arbre présent, couronne normale",
    "present_stresse": "arbre présent, couronne éclaircie ou décolorée, sans dépérissement marqué",
    "deperissant": "dépérissement marqué (branches sèches, couronne réduite de plus de moitié)",
    "mort_sur_pied": "arbre mort encore debout",
    "arrache": "arbre absent (arraché, coupé), souche ou trou visible",
    "absent_autre": "arbre absent, cause inconnue",
    "non_vu": "arbre non observable (accès impossible, etc.)",
}
CAUSES = ["inconnue", "maladie_suspectee", "secheresse", "arrachage_volontaire", "replantation", "travaux", "autre"]
COLS_TERRAIN = ["date_visite", "observateur", "statut", "cause_probable", "photo", "commentaire"]
POSITIF_DISPARITION = ["mort_sur_pied", "arrache", "absent_autre"]
SEUIL = 0.718514  # seuil f1_opt de l'ensemble v2, figé sur la validation


STRATES_CONTROLE = [0.02, 0.10, 0.30, 1.0]   # bornes cumulées du rang de score parmi les non-alertes (haut → bas)


def preparer(alertes: pd.DataFrame, budget=0.02, controle=0.05, seed=20261106, allocation="score") -> pd.DataFrame:
    """allocation « score » : contrôles répartis ∝ effectif × score moyen de la strate (minimum 10 par strate),
    car les disparitions manquées se concentrent juste sous le seuil ; « proportionnelle » : même taux partout."""
    rng = np.random.default_rng(seed)
    d = alertes.copy().reset_index(drop=True)
    dec = d["decision_hors_G4"] if "decision_hors_G4" in d else d["decision"]   # un lot suspendu (G4) doit justement être vérifié
    if "tree_id" in d and np.allclose(d.tree_id, np.round(d.tree_id)):
        d["tree_id"] = d.tree_id.round().astype(int)
    exploitable = dec.ne("image_non_exploitable")
    cand = d[exploitable & dec.isin(["alerte_forte", "alerte_a_verifier", "bloc_atypique", "recalage_douteux"])
             & (d.score >= SEUIL)]
    n_budget = max(1, int(round(budget * len(d))))
    order = cand.assign(fort=dec[cand.index].eq("alerte_forte")).sort_values(["fort", "score"], ascending=False)
    a_idx = order.index[:n_budget]
    d["strate"], d["proba_inclusion"] = "", 0.0
    d.loc[a_idx, ["strate", "proba_inclusion"]] = ["A_alerte", 1.0]
    rest = d.index.difference(a_idx)
    frac = d.loc[rest, "score"].rank(ascending=False, method="first") / len(rest)
    q = pd.Series(np.searchsorted(STRATES_CONTROLE, frac.to_numpy(), side="left"), index=rest)
    n_tot = int(round(controle * len(d)))
    sizes = np.array([(q == k).sum() for k in range(len(STRATES_CONTROLE))])
    if allocation == "score":
        w = np.array([d.loc[q.index[q == k], "score"].mean() * sizes[k] for k in range(len(sizes))])
        alloc = np.maximum(10, np.round(n_tot * w / w.sum())).astype(int)
    else:
        alloc = np.maximum(1, np.round(n_tot * sizes / sizes.sum())).astype(int)
    for k in range(len(sizes)):
        pool = q.index[q == k]
        if len(pool) == 0:
            continue
        pick = rng.choice(pool, size=min(alloc[k], len(pool)), replace=False)
        d.loc[pick, "strate"] = f"N{k + 1}_controle"
        d.loc[pick, "proba_inclusion"] = len(pick) / len(pool)
    liste = d[d.strate != ""].copy()
    liste["poids"] = 1 / liste.proba_inclusion
    sort_cols = [c for c in ("bloc", "x", "y") if c in liste]
    liste = liste.sort_values(sort_cols).reset_index(drop=True)
    liste.insert(0, "ordre_visite", np.arange(1, len(liste) + 1))
    for c in COLS_TERRAIN:
        liste[c] = ""
    return liste


def indicateurs(liste: pd.DataFrame, positif=POSITIF_DISPARITION, n_boot=1000, seed=20261106) -> dict:
    vu = liste[liste.statut.isin(STATUTS) & (liste.statut != "non_vu")].copy()
    vu["y"] = vu.statut.isin(positif).astype(int)
    vu["alerte"] = vu.strate.eq("A_alerte")

    def calc(v):
        A = v[v.alerte]
        tp = A.y.sum()
        tot = (v.y * v.poids).sum()
        return {"precision_alertes": A.y.mean() if len(A) else np.nan, "rappel_estime": tp / tot if tot > 0 else np.nan,
                "positifs_estimes": tot,
                "pr_auc_ponderee": average_precision_score(v.y, v.score, sample_weight=v.poids) if v.y.nunique() == 2 else np.nan}

    est = calc(vu)
    rng = np.random.default_rng(seed)
    grp = "bloc" if "bloc" in vu else None
    boots = []
    for _ in range(n_boot):
        parts = []
        for s, g in vu.groupby("strate"):
            if grp:
                bl = g[grp].unique()
                pick = rng.choice(bl, len(bl), replace=True)
                parts.append(pd.concat([g[g[grp] == b] for b in pick]))
            else:
                parts.append(g.sample(len(g), replace=True, random_state=int(rng.integers(1e9))))
        boots.append(calc(pd.concat(parts)))
    boots = pd.DataFrame(boots)
    ic = {k: [float(boots[k].quantile(.025)), float(boots[k].quantile(.975))] for k in est} if n_boot else {k: None for k in est}
    par_cat = {}
    for s in STATUTS:
        g = vu[vu.statut == s]
        if len(g):
            tot = g.poids.sum()
            par_cat[s] = {"observes": int(len(g)), "effectif_estime": float(tot),
                          "part_signalee_par_alerte": float(g[g.alerte].poids.sum() / tot)}
    A = vu[vu.alerte]
    return {
        "definition_positif": positif,
        "arbres_dans_la_liste": int(len(liste)), "arbres_observes": int(len(vu)),
        "non_vus": int((liste.statut == "non_vu").sum()), "non_renseignes": int((~liste.statut.isin(STATUTS)).sum()),
        **{k: float(v) for k, v in est.items()}, "ic95_bootstrap_blocs": ic,
        "alertes_visitees": int(len(A)), "alertes_confirmees": int(A.y.sum()),
        "visites_par_vrai_positif": float(len(A) / A.y.sum()) if A.y.sum() else None,
        "par_statut": par_cat,
    }


def simuler(n_rep=200, n_cover=40):
    """Statut simulé : OQDS disparu → arrache, sinon present_sain. Compare les estimations aux vraies valeurs
    (calculées sur les 10 205 arbres test) pour plusieurs tailles et allocations de l'échantillon de contrôle,
    puis mesure la couverture de l'IC95 bootstrap sur n_cover tirages pour la configuration retenue."""
    run = ROOT / "outputs" / "runs" / "improved_v1"
    pred = pd.read_csv(run / "results" / "test_predictions.csv")
    frame = pd.read_csv(ROOT / "data" / "processed" / "oqds_features_splits.csv", usecols=["tree_id", "x", "y"])
    d = pred.merge(frame, on="tree_id").rename(columns={"score_ensemble": "score", "spatial_block": "bloc", "y_true": "y_oqds"})
    d["decision"] = np.where(d.score >= SEUIL, "alerte_a_verifier", "pas_d_alerte")
    true_ap = average_precision_score(d.y_oqds, d.score)

    def one(controle, allocation, seed, n_boot=0):
        liste = preparer(d, controle=controle, seed=seed, allocation=allocation)
        liste["statut"] = np.where(liste.y_oqds == 1, "arrache", "present_sain")
        est = indicateurs(liste, n_boot=n_boot, seed=seed)
        a_ids = liste.loc[liste.strate == "A_alerte", "tree_id"]
        true_rec = d.loc[d.tree_id.isin(a_ids), "y_oqds"].sum() / d.y_oqds.sum()
        return est, true_rec

    rows = []
    for controle in (0.02, 0.05, 0.10):
        for allocation in ("proportionnelle", "score"):
            for rep in range(n_rep):
                est, true_rec = one(controle, allocation, rep)
                rows.append({"controle": controle, "allocation": allocation, "rep": rep, "taille_liste": est["arbres_dans_la_liste"],
                             "precision_alertes": est["precision_alertes"], "rappel_estime": est["rappel_estime"],
                             "rappel_vrai": true_rec, "pr_auc_ponderee": est["pr_auc_ponderee"]})
            print(controle, allocation, flush=True)
    r = pd.DataFrame(rows)
    out = run / "experiments" / "terrain"
    out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "simulation_protocole.csv", index=False)
    summ = r.groupby(["controle", "allocation"]).apply(lambda g: pd.Series({
        "taille_liste": g.taille_liste.mean(), "part_arbres_visites": g.taille_liste.mean() / len(d),
        "precision_alertes": g.precision_alertes.mean(), "rappel_vrai": g.rappel_vrai.mean(),
        "rappel_estime_moyen": g.rappel_estime.mean(), "biais_rappel": (g.rappel_estime - g.rappel_vrai).mean(),
        "ecart_type_rappel": g.rappel_estime.std(), "pr_auc_vraie": true_ap,
        "pr_auc_ponderee_moyenne": g.pr_auc_ponderee.mean(), "ecart_type_pr_auc": g.pr_auc_ponderee.std()}),
        include_groups=False).reset_index()
    summ.to_csv(out / "simulation_protocole_resume.csv", index=False)
    print(summ.round(3).to_string())
    cov = []
    for rep in range(n_cover):
        est, true_rec = one(0.05, "score", 1000 + rep, n_boot=200)
        lo, hi = est["ic95_bootstrap_blocs"]["rappel_estime"]
        plo, phi = est["ic95_bootstrap_blocs"]["precision_alertes"]
        cov.append({"rappel_dans_ic": lo <= true_rec <= hi, "largeur_ic_rappel": hi - lo,
                    "largeur_ic_precision": phi - plo})
    cov = pd.DataFrame(cov)
    res = {"configuration": "controle 5 %, allocation score", "tirages": n_cover,
           "couverture_ic95_rappel": float(cov.rappel_dans_ic.mean()), "largeur_moyenne_ic_rappel": float(cov.largeur_ic_rappel.mean()),
           "largeur_moyenne_ic_precision": float(cov.largeur_ic_precision.mean())}
    (out / "simulation_couverture_ic.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("preparer"); p.add_argument("--alertes", required=True); p.add_argument("--sortie", required=True)
    p.add_argument("--budget", type=float, default=0.02); p.add_argument("--controle", type=float, default=0.05)
    e = sub.add_parser("evaluer"); e.add_argument("--liste", required=True); e.add_argument("--sortie", required=True)
    e.add_argument("--positif", default=",".join(POSITIF_DISPARITION),
                   help="statuts comptés comme positifs (ex. deperissant,mort_sur_pied pour le dépérissement)")
    s = sub.add_parser("simuler"); s.add_argument("--repetitions", type=int, default=200)
    p.add_argument("--allocation", choices=["score", "proportionnelle"], default="score")
    a = ap.parse_args()
    if a.mode == "preparer":
        out = Path(a.sortie); out.mkdir(parents=True, exist_ok=True)
        liste = preparer(pd.read_csv(a.alertes), a.budget, a.controle, allocation=a.allocation)
        liste.to_csv(out / "liste_inspection.csv", index=False)
        (out / "codes_statut.json").write_text(json.dumps({"statut": STATUTS, "cause_probable": CAUSES}, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
        print(liste.strate.value_counts().to_string())
    elif a.mode == "evaluer":
        out = Path(a.sortie); out.mkdir(parents=True, exist_ok=True)
        res = indicateurs(pd.read_csv(a.liste), a.positif.split(","))
        (out / "indicateurs_terrain.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        simuler(a.repetitions)


if __name__ == "__main__":
    main()
