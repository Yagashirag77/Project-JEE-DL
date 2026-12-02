"""Données de test : extraits des rasters OQDS (déjà utilisés à l'Étape 1 ; test d'intégration, PAS une validation externe).

Zone : les 3 blocs de 250 m du test OQDS les plus fournis en arbres (≈ 1 700 arbres), plus une marge de 300 m.
Variantes de l'image « après » pour tester les garde-fous :
  noir    : une bande verticale mise à 0 (G1) ;
  clair   : luminosité × 1,5 (G2 et G4) ;
  decale  : contenu décalé de 3 px vers l'est (G5).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "repository" / "raster_data"


@pytest.fixture(scope="session")
def storage(tmp_path_factory):
    return tmp_path_factory.mktemp("storage")


@pytest.fixture(scope="session")
def zone(storage):
    if not (RAW / "2019_WV2_RGB.tif").exists():
        pytest.skip("Rasters OQDS absents (data/ non versionné).")
    return construire_zone(storage / "zone")


def construire_zone(d: Path) -> dict:
    """Extraits OQDS déterministes (aussi utilisés par generer_reference_oqds.py pour figer les scores de référence)."""
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window, from_bounds
    f = pd.read_csv(ROOT / "data" / "processed" / "oqds_features_splits.csv", usecols=["tree_id", "x", "y", "split", "spatial_block"])
    t = f[f.split == "test"]
    blocs = t.spatial_block.value_counts().index[:3]
    t = t[t.spatial_block.isin(blocs)].copy()
    d = Path(d); d.mkdir(parents=True)
    pts = gpd.GeoDataFrame(t[["tree_id"]], geometry=gpd.points_from_xy(t.x, t.y), crs=32633).to_crs(4326)
    pts.to_file(d / "arbres.geojson", driver="GeoJSON")
    t[["tree_id", "x", "y"]].to_csv(d / "arbres.csv", index=False)
    m = 300
    out = {}
    for an in (2019, 2021):
        with rasterio.open(RAW / f"{an}_WV2_RGB.tif") as src:
            w = from_bounds(t.x.min() - m, t.y.min() - m, t.x.max() + m, t.y.max() + m, src.transform)
            w = Window(int(w.col_off), int(w.row_off), int(np.ceil(w.width)), int(np.ceil(w.height))).intersection(
                Window(0, 0, src.width, src.height))
            arr = src.read(window=w)
            prof = src.profile | {"width": w.width, "height": w.height, "transform": src.window_transform(w),
                                  "compress": "deflate", "tiled": False}
        variantes = {"": arr}
        if an == 2021:
            noir = arr.copy(); c = arr.shape[2] // 2; noir[:, :, c - 150:c + 150] = 0
            clair = np.clip(arr.astype(np.float32) * 1.5, 0, 255).astype(np.uint8)
            decale = np.zeros_like(arr); decale[:, :, 3:] = arr[:, :, :-3]
            variantes |= {"_noir": noir, "_clair": clair, "_decale": decale}
        for suf, a in variantes.items():
            p = d / f"{an}{suf}.tif"
            with rasterio.open(p, "w", **prof) as dst:
                dst.write(a)
            out[f"{an}{suf}"] = p
    out["arbres"] = d / "arbres.geojson"; out["arbres_csv"] = d / "arbres.csv"; out["dossier"] = d
    out["tree_ids"] = set(t.tree_id)
    return out


@pytest.fixture(scope="session")
def client(storage, zone):
    os.environ["OLIVESMART_STORAGE"] = str(storage)
    os.environ["OLIVESMART_READ_ROOTS"] = os.pathsep.join([str(ROOT / "data"), str(ROOT / "donnees_maroc")])
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient
    from services.inference_api.app.main import app
    with TestClient(app) as c:
        yield c


def attendre(client, aid, timeout=600):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/analyses/{aid}").json()
        if st["statut"] in ("TERMINEE", "ECHEC"):
            return st
        time.sleep(0.5)
    raise TimeoutError(aid)
