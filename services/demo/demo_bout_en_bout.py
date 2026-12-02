"""Démonstration bout en bout OliveSmart : interface REST Spring Boot → FastAPI → ONNX → base de données.

Données : OQDS (Pouilles, Italie), déjà utilisées à l'Étape 1. Ce n'est PAS une validation externe : le jeu de test OQDS
sert uniquement à vérifier que la chaîne applicative reproduit exactement les scores de l'Étape 1.

Deux scénarios :
  A. « jeu de test OQDS complet » : 10 205 arbres, rasters 2019/2021 RÉFÉRENCÉS sur le serveur (aucune copie).
     Taux d'alerte typique → lot ACCEPTÉ par G4. Scores comparés à outputs/runs/improved_v1/results/test_predictions.csv.
  B. « zone dense (3 blocs) » : extraits GeoTIFF IMPORTÉS par téléversement multipart. Taux d'alerte 13,6 % → lot
     SUSPENDU par G4 : on vérifie qu'aucune décision n'est présentée comme validée.

Prérequis : FastAPI (port 8000) et Spring Boot (port 8080) démarrés (voir services/README.md).
Usage : .venv/Scripts/python services/demo/demo_bout_en_bout.py [--api http://localhost:8080] [--scenario A|B|AB]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "repository" / "raster_data"
DEMO = ROOT / "storage" / "demo"
PRED = ROOT / "outputs" / "runs" / "improved_v1" / "results" / "test_predictions.csv"
MENTION = "Données OQDS (Italie) déjà utilisées à l'Étape 1 — démonstration technique, pas une validation externe."


def preparer() -> dict:
    """Écrit (une seule fois) les fichiers d'arbres WGS84 et les extraits GeoTIFF du scénario B dans storage/demo."""
    import geopandas as gpd
    DEMO.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(ROOT / "data" / "processed" / "oqds_features_splits.csv", usecols=["tree_id", "x", "y", "split", "spatial_block"])
    t = f[f.split == "test"].copy()
    out = {"arbres_test": DEMO / "arbres_test_oqds.geojson", "arbres_zone": DEMO / "arbres_zone_dense.csv",
           "zone_2019": DEMO / "zone_dense_2019.tif", "zone_2021": DEMO / "zone_dense_2021.tif"}
    if not out["arbres_test"].exists():
        g = gpd.GeoDataFrame(t[["tree_id"]], geometry=gpd.points_from_xy(t.x, t.y), crs=32633).to_crs(4326)
        g.to_file(out["arbres_test"], driver="GeoJSON")
    z = t[t.spatial_block.isin(t.spatial_block.value_counts().index[:3])]
    if not out["arbres_zone"].exists():
        g = gpd.GeoDataFrame(z[["tree_id"]], geometry=gpd.points_from_xy(z.x, z.y), crs=32633).to_crs(4326)
        pd.DataFrame({"id": g.tree_id, "lon": g.geometry.x, "lat": g.geometry.y}).to_csv(out["arbres_zone"], index=False)
    if not out["zone_2021"].exists():
        import rasterio
        from rasterio.windows import Window, from_bounds
        m = 300
        for an in (2019, 2021):
            with rasterio.open(RAW / f"{an}_WV2_RGB.tif") as src:
                w = from_bounds(z.x.min() - m, z.y.min() - m, z.x.max() + m, z.y.max() + m, src.transform)
                w = Window(int(w.col_off), int(w.row_off), int(np.ceil(w.width)), int(np.ceil(w.height)))
                prof = src.profile | {"width": w.width, "height": w.height, "transform": src.window_transform(w), "compress": "deflate", "tiled": False}
                with rasterio.open(out[f"zone_{an}"], "w", **prof) as dst:
                    dst.write(src.read(window=w))
    return out


class Api:
    def __init__(self, base: str):
        self.base = base.rstrip("/")

    def __call__(self, methode: str, chemin: str, attendu=(200, 201, 202), **kw):
        r = requests.request(methode, self.base + chemin, timeout=600, **kw)
        if r.status_code not in attendu:
            raise SystemExit(f"{methode} {chemin} → {r.status_code} {r.text[:500]}")
        return r.json() if r.content else None


def attendre(api: Api, aid: int, limite_s: int = 3600) -> dict:
    t0, etape = time.time(), None
    while time.time() - t0 < limite_s:
        a = api("GET", f"/api/analyses/{aid}")
        if a["etape"] != etape:
            etape = a["etape"]
            print(f"   [{time.time() - t0:6.0f} s] {a['statut']:9s} {etape}")
        if a["statut"] in ("TERMINEE", "ECHEC"):
            return a
        time.sleep(3)
    raise SystemExit("délai dépassé")


def scenario_a(api: Api, f: dict, ex_id: int) -> dict:
    print("\n=== Scénario A : jeu de test OQDS complet, images référencées (attendu : lot ACCEPTÉ) ===")
    p = api("POST", f"/api/exploitations/{ex_id}/parcelles", json={"nom": "Test OQDS complet (52 blocs)", "variete": "inconnue"})
    with open(f["arbres_test"], "rb") as fh:
        b = api("POST", f"/api/parcelles/{p['id']}/oliviers/import", files={"fichier": ("arbres_test_oqds.geojson", fh)})
    print(f"   oliviers importés : {b['importes']}")
    imgs = [api("POST", f"/api/parcelles/{p['id']}/images/reference",
                json={"chemin": str(RAW / f"{an}_WV2_RGB.tif"), "dateAcquisition": f"{an}-06-01", "capteur": "WorldView-2"})
            for an in (2019, 2021)]
    a = api("POST", f"/api/parcelles/{p['id']}/analyses", json={"imageAvantId": imgs[0]["id"], "imageApresId": imgs[1]["id"]})
    print(f"   analyse #{a['id']} soumise (FastAPI {a['inferenceId']})")
    a = attendre(api, a["id"])
    r = api("GET", f"/api/analyses/{a['id']}/resultats")
    res = pd.DataFrame(r["arbres"])
    ref = pd.read_csv(PRED).set_index("tree_id")
    res["tree_id"] = res.identifiant.astype(int)
    m = res.set_index("tree_id").join(ref[["score_ensemble"]], how="inner")
    ecart = float((m.score - m.score_ensemble).abs().max())
    bilan = {"analyse": a["id"], "statut": a["statut"], "statutLot": a["statutLot"], "decisionsExploitables": a["decisionsExploitables"],
             "arbres": a["nbArbresAnalyses"], "alertes": a["nbAlertes"], "alertes_fortes": a["nbAlertesFortes"],
             "non_evaluables": a["nbNonEvaluables"], "taux_alerte_lot": a["tauxAlerteLot"], "seuil": a["seuil"],
             "parCategorie": r["parCategorie"], "arbres_compares_etape1": len(m), "ecart_max_score_vs_etape1": ecart}
    print(json.dumps(bilan, indent=2, ensure_ascii=False))
    assert a["statut"] == "TERMINEE" and a["statutLot"] == "ACCEPTE", "lot non accepté"
    assert len(m) == len(res) and ecart < 1e-5, "scores différents de l'Étape 1"
    return bilan


def scenario_b(api: Api, f: dict, ex_id: int) -> dict:
    print("\n=== Scénario B : zone dense (3 blocs), images téléversées (attendu : lot SUSPENDU par G4) ===")
    p = api("POST", f"/api/exploitations/{ex_id}/parcelles", json={"nom": "Zone dense (3 blocs)"})
    with open(f["arbres_zone"], "rb") as fh:
        b = api("POST", f"/api/parcelles/{p['id']}/oliviers/import", files={"fichier": ("arbres_zone_dense.csv", fh)})
    print(f"   oliviers importés : {b['importes']}")
    imgs = []
    for an in (2019, 2021):
        with open(f[f"zone_{an}"], "rb") as fh:
            imgs.append(api("POST", f"/api/parcelles/{p['id']}/images", files={"fichier": (f"zone_dense_{an}.tif", fh)},
                            data={"dateAcquisition": f"{an}-06-01", "capteur": "WorldView-2"}))
    print(f"   images téléversées : {[i['chemin'] for i in imgs]}")
    a = api("POST", f"/api/parcelles/{p['id']}/analyses", json={"imageAvantId": imgs[0]["id"], "imageApresId": imgs[1]["id"]})
    a = attendre(api, a["id"])
    r = api("GET", f"/api/analyses/{a['id']}/resultats")
    cats = {t["categorie"] for t in r["arbres"]}
    bilan = {"analyse": a["id"], "statut": a["statut"], "statutLot": a["statutLot"], "decisionsExploitables": a["decisionsExploitables"],
             "arbres": a["nbArbresAnalyses"], "alertes_affichees": a["nbAlertes"], "taux_alerte_lot": a["tauxAlerteLot"],
             "categories_presentes": sorted(cats), "message_lot": a["messageLot"]}
    print(json.dumps(bilan, indent=2, ensure_ascii=False))
    assert a["statutLot"] == "SUSPENDU" and not a["decisionsExploitables"] and cats == {"suspendu"} and a["nbAlertes"] == 0
    return bilan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8080")
    ap.add_argument("--scenario", default="AB")
    a = ap.parse_args()
    api = Api(a.api)
    etat = api("GET", "/api/inference/etat")
    if not etat.get("joignable"):
        raise SystemExit(f"Service d'inférence injoignable depuis Spring : {etat.get('erreur')}")
    print(f"Inférence : modèle {etat['modele']['nom']}, seuil {etat['modele']['seuil']}, sha256 {etat['modele']['checkpoint_sha256'][:16]}…")
    f = preparer()
    ex = api("POST", "/api/exploitations", json={"nom": "Démo OQDS (Pouilles, Italie)", "region": "Pouilles (Italie)",
                                                 "description": MENTION})
    bilans = {}
    if "A" in a.scenario.upper():
        bilans["A"] = scenario_a(api, f, ex["id"])
    if "B" in a.scenario.upper():
        bilans["B"] = scenario_b(api, f, ex["id"])
    sortie = ROOT / "outputs" / "olivesmart_demo" / "demo_bout_en_bout.json"
    sortie.parent.mkdir(parents=True, exist_ok=True)
    sortie.write_text(json.dumps({"mention": MENTION, "api": a.api, "exploitation": ex["id"], "bilans": bilans}, indent=2,
                                 ensure_ascii=False), encoding="utf-8")
    print(f"\nDémonstration réussie. Bilan : {sortie.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
