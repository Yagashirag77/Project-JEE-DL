"""Tests exécutés du service d'inférence (pytest services/inference_api/tests -v)."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, attendre

REL = lambda p: str(Path(p).relative_to(Path(p).parents[1]))   # noqa: E731 — chemin relatif au stockage


def _analyse(client, zone, avant="2019", apres="2021", **kw):
    r = client.post("/analyses", json={"image_avant": REL(zone[avant]), "image_apres": REL(zone[apres]),
                                       "arbres": REL(zone["arbres"]), **kw})
    assert r.status_code == 202, r.text
    st = attendre(client, r.json()["id"])
    return st, r.json()["id"]


# ---------------------------------------------------------------------------------------------- modèle
def test_health_et_modele(client):
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["modele_charge"] is True
    info = client.get("/model/info").json()
    ck = ROOT / "outputs/runs/improved_v1/models/siamese_ensemble_best.pt"
    assert info["checkpoint_sha256"] == hashlib.sha256(ck.read_bytes()).hexdigest()
    assert len(info["onnx"]) == 5
    assert abs(info["seuil"] - 0.718514) < 1e-6
    assert info["patch_px"] == 32
    import torch
    c = torch.load(ck, weights_only=False)
    assert np.allclose(info["normalisation"]["mean"], c["rgb_mean"]) and np.allclose(info["normalisation"]["std"], c["rgb_std"])
    assert "pas un diagnostic" in info["cible"]


def test_pretraitement_identique_etape1():
    """Les patches 32×32 extraits à l'Étape 1 donnent, via le module d'inférence, les scores du test d'origine."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import olv6_inference as core
    m = core.charger_modele(4)
    f = pd.read_csv(ROOT / "data/processed/oqds_features_splits.csv", usecols=["tree_id", "split", "patch_index"])
    t = f[f.split == "test"].head(2000)
    a19 = np.load(ROOT / "data/processed/runs/improved_v1/oqds_rgb32_2019.npy", mmap_mode="r")[t.patch_index.to_numpy()]
    a21 = np.load(ROOT / "data/processed/runs/improved_v1/oqds_rgb32_2021.npy", mmap_mode="r")[t.patch_index.to_numpy()]
    s = core.scorer(m, np.asarray(a19), np.asarray(a21))
    ref = pd.read_csv(ROOT / "outputs/runs/improved_v1/results/test_predictions.csv").set_index("tree_id").loc[t.tree_id, "score_ensemble"]
    assert np.abs(s - ref.to_numpy()).max() < 1e-5


# ---------------------------------------------------------------------------------------------- inférence
def test_api_egale_script_et_etape1(client, zone, tmp_path):
    st, aid = _analyse(client, zone)
    assert st["statut"] == "TERMINEE", st
    res = client.get(f"/analyses/{aid}/results").json()
    api = pd.DataFrame(res["arbres"]).set_index("tree_id")
    assert set(api.index) == zone["tree_ids"]
    # 1) script en ligne de commande existant, sur les mêmes fichiers
    subprocess.run([sys.executable, str(ROOT / "scripts/inferer_nouvelle_zone.py"), "--avant", str(zone["2019"]),
                    "--apres", str(zone["2021"]), "--arbres", str(zone["arbres"]), "--sortie", str(tmp_path)],
                   check=True, capture_output=True)
    cli = pd.read_csv(tmp_path / "alertes.csv").set_index("tree_id").loc[api.index]
    assert np.abs(cli.score.to_numpy() - api.score.to_numpy()).max() < 1e-7   # CSV : float32 sérialisé
    assert (cli.decision.to_numpy() == api.decision.to_numpy()).all()
    assert (cli.decision_hors_G4.to_numpy() == api.decision_hors_G4.to_numpy()).all()
    # 2) scores de l'Étape 1 (test_predictions.csv)
    ref = pd.read_csv(ROOT / "outputs/runs/improved_v1/results/test_predictions.csv").set_index("tree_id").loc[api.index]
    assert np.abs(ref.score_ensemble.to_numpy() - api.score.to_numpy()).max() < 1e-5
    # 3) cohérence du résumé et des catégories
    assert res["seuil"] == pytest.approx(0.718514, abs=1e-6)
    lot = res["resume"]["G4_lot_suspendu"]
    assert res["statut_lot"] == ("SUSPENDU" if lot else "ACCEPTE")
    if lot:
        assert set(api.categorie) == {"suspendu"}
    al = api[api.categorie == "alerte"]
    assert (al.score >= res["seuil"]).all()


def test_csv_avec_crs(client, zone):
    r = client.post("/analyses", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]),
                                       "arbres": REL(zone["arbres_csv"]), "crs_csv": "EPSG:32633"})
    st = attendre(client, r.json()["id"])
    assert st["statut"] == "TERMINEE"


# ---------------------------------------------------------------------------------------------- garde-fous
def test_G1_bande_noire(client, zone):
    st, aid = _analyse(client, zone, apres="2021_noir")
    arbres = pd.DataFrame(client.get(f"/analyses/{aid}/results").json()["arbres"])
    assert arbres.G1.sum() > 0
    assert (arbres.loc[arbres.G1, "decision_hors_G4"] == "image_non_exploitable").all()


def test_G2_G4_eclaircissement(client, zone):
    st, aid = _analyse(client, zone, apres="2021_clair")
    res = client.get(f"/analyses/{aid}/results").json()
    arbres = pd.DataFrame(res["arbres"])
    assert arbres.G2.all(), "tous les blocs doivent avoir un décalage radiométrique atypique"
    # G1 (image non exploitable) est prioritaire sur G2 ; tous les autres arbres sont « bloc_atypique »
    assert (arbres.loc[~arbres.G1, "decision_hors_G4"] == "bloc_atypique").all()
    assert (arbres.loc[arbres.G1, "decision_hors_G4"] == "image_non_exploitable").all()
    assert res["resume"]["blocs_G2"] == res["resume"]["blocs"]


def test_G4_suspension(client, zone):
    """La zone de test est plus touchée qu'OQDS en moyenne (≈ 7,5 % de disparitions) : G4 suspend le lot."""
    st, aid = _analyse(client, zone)
    res = client.get(f"/analyses/{aid}/results").json()
    taux, (lo, hi) = res["resume"]["taux_alerte_lot"], json.loads((ROOT / "outputs/runs/improved_v1/experiments/fiche/garde_fous_resume.json").read_text())["G4_taux_alerte_lot"]
    assert res["resume"]["G4_lot_suspendu"] == (not lo <= taux <= hi)
    if res["resume"]["G4_lot_suspendu"]:
        assert res["statut_lot"] == "SUSPENDU" and all(a["decision"] == "lot_suspendu" for a in res["arbres"])
        assert all(a["categorie"] == "suspendu" for a in res["arbres"])


def test_G5_decalage_et_correction(client, zone):
    st, aid = _analyse(client, zone, apres="2021_decale")
    arbres = pd.DataFrame(client.get(f"/analyses/{aid}/results").json()["arbres"])
    v = arbres[arbres.recalage_verifiable]
    assert len(v) > 0 and v.G5.all(), "le décalage de 3 px doit être détecté"
    assert np.allclose(v.decalage_px, 3, atol=0.3)
    st2, aid2 = _analyse(client, zone, apres="2021_decale", corriger_recalage=True)
    cor = pd.DataFrame(client.get(f"/analyses/{aid2}/results").json()["arbres"]).set_index("tree_id")
    _, aid0 = _analyse(client, zone)
    ref = pd.DataFrame(client.get(f"/analyses/{aid0}/results").json()["arbres"]).set_index("tree_id")
    ids = v.tree_id
    assert np.abs(cor.loc[ids, "score"] - ref.loc[ids, "score"]).max() < 1e-5, "la correction doit retrouver les scores d'origine"
    assert not (cor.decision_hors_G4 == "recalage_douteux").any()


# ---------------------------------------------------------------------------------------------- erreurs
def test_erreurs_de_requete(client, zone):
    base = {"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"])}
    r = client.post("/analyses", json=base | {"image_avant": "zone/absent.tif"})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "FICHIER_INVALIDE"
    r = client.post("/analyses", json=base | {"image_apres": "../../../../Windows/win.ini"})
    assert r.status_code == 400
    r = client.post("/analyses", json=base | {"arbres": "C:/Windows/win.ini"})
    assert r.status_code == 400 and "autorisés" in r.json()["detail"]["message"]
    r = client.post("/analyses", json=base | {"arbres": REL(zone["arbres_csv"])})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "CRS_MANQUANT"
    r = client.post("/analyses", json={"image_avant": "x"})
    assert r.status_code == 422
    assert client.get("/analyses/inconnue123").status_code == 404
    assert client.get("/analyses/inconnue123/results").status_code == 404


def test_echec_explicite_et_resultats_indisponibles(client, zone, storage):
    import geopandas as gpd
    from shapely.geometry import Point
    loin = storage / "zone" / "arbres_hors_emprise.geojson"
    gpd.GeoDataFrame({"tree_id": [1, 2]}, geometry=[Point(-5.42, 33.89), Point(-5.43, 33.88)], crs=4326).to_file(loin, driver="GeoJSON")
    r = client.post("/analyses", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]), "arbres": REL(loin)})
    st = attendre(client, r.json()["id"])
    assert st["statut"] == "ECHEC" and st["erreur"]["type"] == "DONNEES_INVALIDES"
    r2 = client.get(f"/analyses/{st['id']}/results")
    assert r2.status_code == 409 and r2.json()["detail"]["statut"] == "ECHEC"


def test_persistance_et_redemarrage(client, zone, storage):
    from services.inference_api.app.jobs import EN_COURS, GestionnaireAnalyses
    st, aid = _analyse(client, zone)
    g = GestionnaireAnalyses(lambda: None, dossier=storage / "analyses")   # « redémarrage » : nouvelle instance
    assert g.lire_statut(aid)["statut"] == "TERMINEE" and len(g.resultats(aid)["arbres"]) == len(zone["tree_ids"])
    (storage / "analyses" / "fausse").mkdir()
    (storage / "analyses" / "fausse" / "statut.json").write_text(json.dumps({"id": "fausse", "statut": EN_COURS}))
    g2 = GestionnaireAnalyses(lambda: None, dossier=storage / "analyses")
    assert g2.lire_statut("fausse")["statut"] == "ECHEC"
    g.arreter(); g2.arreter()
