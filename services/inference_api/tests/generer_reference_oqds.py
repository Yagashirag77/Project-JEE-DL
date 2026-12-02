"""Fige les sorties OQDS de référence du cœur d'inférence, AVANT toute modification de la phase 1 multi-source.

Exécuté une seule fois avec le cœur d'origine (sha256 de scripts/olv6_inference.py enregistré dans le fichier) :
  .venv/Scripts/python services/inference_api/tests/generer_reference_oqds.py
Le test test_multisource.py::test_oqds_bit_pour_bit_avant_apres compare ensuite, bit pour bit, les scores float32 et les
décisions produits par le code actuel à ces références. Ne pas régénérer après modification du cœur.
"""
from __future__ import annotations

import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from conftest import ROOT, construire_zone  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import olv6_inference as core  # noqa: E402

# (nom, image après, corriger_recalage) — image avant = 2019
CAS = [("principal", "2021", False), ("noir", "2021_noir", False), ("decale", "2021_decale", False),
       ("decale_corrige", "2021_decale", True)]
CHAMPS_NUM = ["score", "dlum", "noir_max", "decalage_px"]
CHAMPS_TXT = ["decision", "decision_hors_G4", "bloc"]


def calculer(zone, modele):
    out = {}
    for nom, apres, cor in CAS:
        trees, resume = core.analyser(modele, zone["2019"], zone[apres], zone["arbres"], None, cor)
        trees = trees.sort_values("tree_id")
        out[f"{nom}__tree_id"] = trees.tree_id.to_numpy().astype(np.int64)
        for c in CHAMPS_NUM:
            out[f"{nom}__{c}"] = trees[c].to_numpy()
        for c in CHAMPS_TXT:
            out[f"{nom}__{c}"] = np.array(trees[c].astype(str).tolist(), dtype="U")
        out[f"{nom}__taux_alerte_lot"] = np.array(resume["taux_alerte_lot"])
    return out


if __name__ == "__main__":
    cible = ICI / "reference" / "oqds_reference_avant_phase1.npz"
    if cible.exists():
        raise SystemExit(f"{cible} existe déjà : la référence ne doit pas être régénérée avec un cœur modifié.")
    sha = hashlib.sha256((ROOT / "scripts" / "olv6_inference.py").read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        zone = construire_zone(Path(tmp) / "zone")
        res = calculer(zone, core.charger_modele(8))
    cible.parent.mkdir(exist_ok=True)
    np.savez_compressed(cible, sha256_coeur=np.array(sha), **res)
    print(f"référence écrite : {cible} (cœur sha256 {sha})")
    for nom, *_ in CAS:
        print(nom, len(res[f"{nom}__tree_id"]), "arbres, score moyen", float(res[f"{nom}__score"].mean()), res[f"{nom}__score"].dtype)
