"""OLV-6 — Contrôle de cohérence documentaire du dossier Deep Learning final (lecture seule).

    python outputs/deep_learning_final/verification/controle_coherence_documentaire.py

Vérifie, sans rien recalculer ni modifier d'autre que coherence_documentaire.csv :
  1. tableaux du dossier = tableaux sources (valeur par valeur) ;
  2. chiffres cités dans les documents = valeurs des CSV (métriques, IC, seuils, époques, écarts appariés) ;
  3. empreintes citées = empreintes relevées ; seuils des fichiers de modèles ;
  4. chemins cités dans les documents : tous existants ;
  5. figures : 17 présentes, indexées, légendées, copies identiques à leur source ;
  6. formulations corrigées : absence des affirmations retirées le 29/11/2026.
"""
from __future__ import annotations

import glob
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DL = HERE.parent
ROOT = DL.parents[1]
DOCS = sorted([*DL.glob("*.md"), *(DL / "fiches_modeles").glob("*.md"), DL / "figures" / "LEGENDES.md"])
TXT = {p: p.read_text(encoding="utf-8") for p in DOCS}
rows: list[dict] = []


def ctrl(famille, controle, ok, detail=""):
    rows.append({"famille": famille, "controle": controle, "resultat": "OK" if ok else "ECART", "detail": detail})


def fr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def doc(nom):
    return next(t for p, t in TXT.items() if p.name == nom)


def sha(p):
    h = hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()


# ------------------------------------------------------------------ 1. tableaux du dossier = sources
t1s = pd.read_csv(ROOT / "outputs/comparaison_finale_oqds/tableau_1_officiel_test_complet.csv")
t2s = pd.read_csv(ROOT / "outputs/comparaison_finale_oqds/tableau_2_sous_ensemble_commun.csv")
cps = pd.read_csv(ROOT / "outputs/detection_couronnes/resultats/comparaison_test.csv").set_index("modele")
oq = pd.read_csv(DL / "tableau_comparatif_oqds.csv", sep=";", encoding="utf-8-sig")
co = pd.read_csv(DL / "tableau_comparatif_couronnes.csv", sep=";", encoding="utf-8-sig")
M = ["accuracy", "precision", "rappel", "f1", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp", "seuil"]
for tag, src in (("T1", t1s), ("T2", t2s)):
    d = oq[oq.tableau.str.startswith(tag)].set_index("modele")
    s = src[src.modele.isin(d.index)].set_index("modele")
    ok = len(s) == len(d) and all(abs(float(d.loc[m, k]) - float(s.loc[m, k])) < 1e-12 for m in s.index for k in M)
    ok &= all(d.loc[m, "ic95_pr_auc"] == s.loc[m, "ic95_pr_auc"] and d.loc[m, "ic95_f1"] == s.loc[m, "ic95_f1"] for m in s.index)
    ctrl("tableaux", f"tableau_comparatif_oqds {tag} = source ({len(s)} modèles, 11 valeurs + IC)", ok)
nom = {"reference": "Référence", "yolo11n": "YOLO11n (", "frcnn_mnv3": "Faster R-CNN"}
ok = True
for code, deb in nom.items():
    r = co[co.modele.str.startswith(deb)].iloc[0]
    for k in ("val_map50_95", "test_map50", "test_map50_95", "test_map75", "test_precision", "test_rappel", "test_f1"):
        ok &= abs(float(r[k if k != "val_map50_95" else "val_map50_95_critere_choix"]) - float(cps.loc[code, k])) < 1e-12
    ok &= r.ic95_map50_95 == cps.loc[code, "ic95_map50_95"] and r.ic95_f1 == cps.loc[code, "ic95_f1"]
    ok &= int(r.vp) == int(cps.loc[code, "test_vp"]) and float(r.ms_par_tuile_cpu) == float(cps.loc[code, "ms_par_tuile_cpu"])
ctrl("tableaux", "tableau_comparatif_couronnes = comparaison_test.csv (3 détecteurs)", ok)

# ------------------------------------------------------------------ 2. chiffres cités = CSV
v2 = t1s.set_index("modele").loc["Siamese CNN v2 (ensemble 5 graines)"]
yo = cps.loc["yolo11n"]; fc = cps.loc["frcnn_mnv3"]
attendus = {
    "Siamese v2 PR-AUC Test": (fr(v2.pr_auc), ["rapport_final_dl.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    "Siamese v2 F1 Test": (fr(v2.f1), ["rapport_final_dl.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    "Siamese v2 ROC-AUC Test": (fr(v2.roc_auc), ["rapport_final_dl.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    # IC à pleine précision (bootstrap_ci_test.csv) : l'IC du tableau est déjà arrondi à 4 décimales
    "Siamese v2 IC95 PR-AUC": ("[" + " ; ".join(fr(x) for x in pd.read_csv(ROOT / "outputs/runs/improved_v1/results/bootstrap_ci_test.csv")
                                              .set_index("model").loc["ensemble", ["pr_auc_lo", "pr_auc_hi"]]) + "]",
                               ["rapport_final_dl.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    "Siamese v2 seuil": ("0,718514", ["rapport_final_dl.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    "Siamese v2 matrice VN": (f"{int(v2.tn):,}".replace(",", " "), ["siamese_cnn_v2.md", "VALIDATION_FINALE.md"]),
    "YOLO11n mAP50 Test": (fr(yo.test_map50), ["rapport_final_dl.md", "yolo11n_couronnes.md", "VALIDATION_FINALE.md"]),
    "YOLO11n mAP50-95 Test": (fr(yo.test_map50_95), ["rapport_final_dl.md", "yolo11n_couronnes.md", "VALIDATION_FINALE.md"]),
    "YOLO11n F1 Test": (fr(yo.test_f1), ["rapport_final_dl.md", "yolo11n_couronnes.md", "VALIDATION_FINALE.md"]),
    "YOLO11n mAP50-95 Val": (fr(yo.val_map50_95), ["rapport_final_dl.md", "yolo11n_couronnes.md", "VALIDATION_FINALE.md"]),
    "YOLO11n seuil": ("0,39451", ["rapport_final_dl.md", "yolo11n_couronnes.md", "VALIDATION_FINALE.md"]),
    "Faster R-CNN mAP50-95 Test": (fr(fc.test_map50_95), ["rapport_final_dl.md", "modeles_compares.md", "VALIDATION_FINALE.md"]),
    "Faster R-CNN mAP50-95 Val": (fr(fc.val_map50_95), ["rapport_final_dl.md", "limites_scientifiques.md", "VALIDATION_FINALE.md"]),
    "Faster R-CNN F1 Test": (fr(fc.test_f1), ["rapport_final_dl.md", "modeles_compares.md", "VALIDATION_FINALE.md"]),
}
for nom_c, (val, docs) in attendus.items():
    manq = [d for d in docs if val not in doc(d)]
    ctrl("chiffres", f"{nom_c} = {val} dans {len(docs)} documents", not manq, f"absent de {manq}" if manq else "")

# métriques des 5 méthodes de référence (T1) dans le rapport et la fiche des modèles comparés
for _, r in t1s.iterrows():
    if r.modele.startswith("Siamese CNN v2"):
        continue
    val = fr(r.pr_auc)
    manq = [d for d in ("rapport_final_dl.md", "modeles_compares.md") if val not in doc(d)]
    ctrl("chiffres", f"{r.modele} PR-AUC Test = {val}", not manq, f"absent de {manq}" if manq else "")

# époques, seuils et durée
fz = json.loads((ROOT / "outputs/runs/improved_v1/results/frozen_choices.json").read_text(encoding="utf-8"))
sv = json.loads((ROOT / "outputs/detection_couronnes/resultats/seuils_valides.json").read_text(encoding="utf-8"))
ctrl("seuils", "seuil Siamese v2 cité (0,718514) = frozen_choices.json", fr(fz["ensemble_thresholds"]["f1_opt"], 6) == "0,718514")
ctrl("seuils", "seuil YOLO11n cité (0,39451) = seuils_valides.json", fr(sv["modeles"]["yolo11n"]["au_seuil_f1"]["seuil_score"], 5) == "0,39451")
ep = oq[oq.modele == "Siamese CNN v2 (ensemble 5 graines)"].epoques_effectives.iloc[0]
cite = " / ".join(ep.split("/"))
manq = [d for d in ("siamese_cnn_v2.md", "VALIDATION_FINALE.md") if cite not in doc(d)]
ctrl("époques", f"époques effectives v2 ({cite}) = CSV", not manq, f"absent de {manq}" if manq else "")
ctrl("époques", "YOLO11n : 40 époques, meilleure 33 (CSV) cités", "40 (meilleure : 33)" in co.epoques.iloc[1]
     and "33" in doc("yolo11n_couronnes.md") and "meilleure époque 33" in doc("VALIDATION_FINALE.md"))
ctrl("époques", "Faster R-CNN : interrompu vers 11, époque 9 (CSV) cités", "meilleure : 9" in co.epoques.iloc[2]
     and all("époque 9" in doc(d) for d in ("rapport_final_dl.md", "VALIDATION_FINALE.md", "limites_scientifiques.md")))

# écarts appariés cités = CSV sources
pc = pd.read_csv(ROOT / "outputs/runs/improved_v1/experiments/analyses/paired_comparisons.csv")
da = pd.read_csv(ROOT / "outputs/comparaison_finale_oqds/differences_appariees.csv")
for b in ("siamese_cnn", "tcn", "cusum", "threshold", "isolation_forest"):
    r = pc[(pc.A == "siamese_v2") & (pc.B == b) & (pc.metric == "pr_auc")].iloc[0]
    s1 = f"+{fr(r.delta_mean)} [+{fr(r.lo)} ; +{fr(r.hi)}]"
    q = da[(da.comparaison == f"A − {b}") & (da.metrique == "pr_auc")].iloc[0]
    lo, hi = (float(x) for x in q.ic95_blocs_250m.strip("[]").split(","))
    s2 = f"+{fr(q.difference_observee)} [+{fr(lo)} ; +{fr(hi)}]"
    manq = [d for d in ("rapport_final_dl.md", "VALIDATION_FINALE.md") for s in (s1, s2) if s not in doc(d)]
    tous_pos = all(pc[(pc.A == "siamese_v2") & (pc.B == b)].lo > 0) and all(
        float(x.strip("[]").split(",")[0]) > 0 for x in da[(da.comparaison == f"A − {b}") & (da.metrique.isin(["pr_auc", "roc_auc", "f1"]))].ic95_blocs_250m)
    ctrl("appariés", f"v2 − {b} : {s1} (Test) et {s2} (commun) cités ; IC PR/ROC/F1 > 0", not manq and tous_pos,
         f"absent : {manq}" if manq else "")

# ------------------------------------------------------------------ 3. empreintes et versions
emp = pd.read_csv(HERE / "empreintes_artefacts.csv")
for pref, fichier in (("889543ba", "siamese_ensemble_best.pt"), ("fe735580", "yolo11n/weights/best.pt"),
                      ("78c19475", "couronnes_yolo11n.onnx"), ("73905d5c", "frcnn_mnv3_best.pt")):
    s = emp[emp.fichier.str.endswith(fichier)].sha256.iloc[0]
    cites = [p.name for p, t in TXT.items() if pref in t]
    ctrl("empreintes", f"préfixe {pref} cité = sha256 relevé de {fichier}", s.startswith(pref) and bool(cites), f"cité dans {cites}")
ver = json.loads((HERE / "versions_environnement.json").read_text(encoding="utf-8"))
req = (DL / "requirements_verrouille.txt").read_text(encoding="utf-8").lower()
manq = [k for k in ("torch", "onnxruntime", "onnx", "ultralytics", "numpy", "scikit-learn") if f"{k}=={ver[k]}".lower() not in req]
ctrl("dépendances", "versions relevées = requirements_verrouille.txt", not manq, f"différences : {manq}" if manq else "")
manq = [k for k in ("torch", "onnxruntime", "ultralytics") if ver[k] not in doc("VALIDATION_FINALE.md")]
ctrl("dépendances", "versions citées dans VALIDATION_FINALE = relevées", not manq, str(manq) if manq else "")

# ------------------------------------------------------------------ 4. chemins cités
EXT = (".md", ".csv", ".json", ".py", ".pt", ".onnx", ".png", ".txt", ".npz", ".npy", ".gz", ".joblib", ".tif", ".shp", ".log", ".db")
bases = [ROOT, DL, DL / "figures", DL / "verification", ROOT / "outputs/runs/improved_v1", ROOT / "outputs/detection_couronnes",
         ROOT / "outputs/runs/improved_v1/models", ROOT / "outputs/runs/improved_v1/results", ROOT / "outputs/comparaison_finale_oqds",
         ROOT / "outputs/audit_recalage_oqds", ROOT / "outputs/runs/improved_v1/experiments/onnx", ROOT / "scripts",
         ROOT / "outputs/detection_couronnes/modeles/yolo11n", ROOT / "outputs/detection_couronnes/resultats",
         ROOT / "outputs/detection_couronnes/export_onnx", ROOT / "outputs/runs/improved_v1/experiments/fiche", ROOT / "outputs",
         ROOT / "outputs/models", DL / "fiches_modeles", ROOT / "data/raw/repository"]
manquants, testes = [], 0
for p, t in TXT.items():
    for tok in re.findall(r"`([^`\s]+)`", t):
        tok = tok.rstrip("/").split(" ")[0]
        # routes d'API (/docs, …/resultats) et statuts (ECHEC/INTERROMPUE) : pas des fichiers
        if not ("/" in tok or tok.endswith(EXT)) or tok.startswith(("http", "<", "C:", ".", "/", "…")) or "<" in tok                 or re.fullmatch(r"[A-Z_]+(/[A-Z_]+)+", tok):
            continue
        if tok.startswith("../"):
            cand = [str((p.parent / tok).resolve())]
        else:
            motifs = [tok.replace("{0..4}", "0").replace("{2019,2020,2021}", "2019").replace("{2019,2021}", "2019")]
            cand = [c for b in bases for m in motifs for c in glob.glob(str(b / m))]
            if not cand and "." not in tok.rsplit("/", 1)[-1]:  # préfixe abrégé, ex. comparaison_finale_oqds/tableau_1
                cand = [c for b in bases for c in glob.glob(str(b / (tok + "*")))]
            if not cand and tok.endswith("coherence_documentaire.csv"):  # écrit par ce script
                cand = [str(HERE / "controle_coherence_documentaire.py")]
        testes += 1
        if not any(Path(c).exists() for c in cand):
            manquants.append(f"{p.name}: {tok}")
manquants = sorted(set(manquants))
ctrl("chemins", f"{testes} chemins cités dans {len(TXT)} documents : tous existants", not manquants, " | ".join(manquants))

# ------------------------------------------------------------------ 5. figures
idx = pd.read_csv(DL / "figures/index_figures.csv", sep=";", encoding="utf-8-sig")
pngs = sorted(x.name for x in (DL / "figures").glob("*.png"))
ctrl("figures", f"{len(pngs)} PNG présents = {len(idx)} indexés", sorted(idx.figure) == pngs and len(pngs) == 17)
leg = doc("LEGENDES.md")
ctrl("figures", "chaque figure a une légende dans LEGENDES.md", all(f"`{f}`" in leg for f in pngs),
     str([f for f in pngs if f"`{f}`" not in leg]))
diff = []
for _, r in idx.iterrows():
    if r.origine.startswith("copie de "):
        src = ROOT / r.origine.removeprefix("copie de ").strip()
        if not src.exists() or sha(src) != sha(DL / "figures" / r.figure):
            diff.append(r.figure)
ctrl("figures", f"{(idx.origine.str.startswith('copie de ')).sum()} copies identiques octet pour octet à leur source", not diff, str(diff))

# ------------------------------------------------------------------ 6. formulations retirées
retirees = {
    "égalité statistique": "égalité statistique YOLO11n / Faster R-CNN",
    "plus 5 garde-fous calibrés": "G5 présenté comme calibré",
    "n'est pas significatif, car les IC se chevauchent": "chevauchement des IC pris pour un test",
    "il faut **de nouvelles données**, pas de nouveaux réglages": "Faster R-CNN classé dans « nouvelles données »",
    "établie par un IC apparié positif": "supériorité sur 5 méthodes justifiée par un seul IC",
    "G5 : contrôle de recalage (corrélation de phase). |": "G5 listé comme garde-fou ordinaire",
}
for motif, sens in retirees.items():
    # les citations entre « » (journal des corrections) ne sont pas des affirmations
    ou = [p.name for p, t in TXT.items() if motif in re.sub(r"«[^»]*»", "", t)]
    ctrl("formulations", f"absente : {sens}", not ou, f"présente dans {ou}" if ou else "")
for d in ("rapport_final_dl.md", "synthese_presentation.md", "limites_scientifiques.md", "siamese_cnn_v2.md", "VALIDATION_FINALE.md"):
    ctrl("formulations", f"G5 qualifié de non fiable / aveugle sur OQDS dans {d}",
         bool(re.search(r"G5[^\n]{0,200}(non fiable|pas fiable|aveugle)|(non fiable|pas fiable|aveugle)[^\n]{0,80}G5", doc(d))))

# ------------------------------------------------------------------ bilan
df = pd.DataFrame(rows)
df.to_csv(HERE / "coherence_documentaire.csv", index=False, encoding="utf-8-sig")
print(df.to_string(index=False, max_colwidth=90))
print(f"\nBILAN : {len(df)} contrôles, {(df.resultat == 'OK').sum()} OK, {(df.resultat != 'OK').sum()} écarts")
