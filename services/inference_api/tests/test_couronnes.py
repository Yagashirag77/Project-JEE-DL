"""Tests du parcours « Détection des oliviers » (YOLO11n ONNX) : modèle, cohérence avec l'expérience, contrôle d'entrée,
tuiles, fusion, grandes images, routes. Données : OliveTreeCrownsDb (déjà utilisée pour l'entraînement et l'évaluation :
ce sont des tests de FONCTIONNEMENT, pas une nouvelle mesure de performance)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, attendre

sys.path.insert(0, str(ROOT / "scripts"))
import couronnes_inference as ci  # noqa: E402

DB = next((ROOT / "data" / "crownsdb").glob("*/OliveTreeCrownsDb"), None)
RES = ROOT / "outputs" / "detection_couronnes"
pytestmark = pytest.mark.skipif(DB is None or not ci.ONNX.exists(), reason="OliveTreeCrownsDb ou ONNX absent")


# ---------------------------------------------------------------------------------------------- outils
def _attendre(client, did, timeout=600):
    import time
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = client.get(f"/couronnes/detections/{did}").json()
        if st["statut"] in ("TERMINEE", "ECHEC"):
            return st
        time.sleep(0.3)
    raise TimeoutError(did)


def _photo_validation():
    """Photo source entière (5472 × 3648) de la bande Validation, avec ses annotations 1x1."""
    p = pd.read_csv(RES / "partitions" / "partition_6x6.csv")
    ph = p[p.split == "val"].photo_source.value_counts().index[0]
    img = next((DB / "1x1" / "Images").glob(f"{ph}.*"))
    y = np.loadtxt(next((DB / "1x1").rglob(f"{ph}.txt")), ndmin=2)
    W, H = 5472, 3648
    G = np.c_[(y[:, 1] - y[:, 3] / 2) * W, (y[:, 2] - y[:, 4] / 2) * H, (y[:, 1] + y[:, 3] / 2) * W, (y[:, 2] + y[:, 4] / 2) * H]
    return img, G


def _apparier(B, G, seuil=0.5):
    M, _, _, _ = ci.iou_matrice(B, G)
    pris, vp = set(), 0
    for i in np.argsort(-M.max(1)) if len(G) else []:
        j = int(np.argmax([M[i, k] if k not in pris else -1 for k in range(len(G))]))
        if M[i, j] >= seuil:
            pris.add(j); vp += 1
    return vp


@pytest.fixture(scope="session")
def modele():
    return ci.charger_modele(8)


@pytest.fixture(scope="session")
def images_test(storage):
    """Images invalides ou particulières, écrites dans le stockage partagé (racine autorisée)."""
    import rasterio
    from PIL import Image
    from rasterio.transform import from_origin
    d = storage / "couronnes_tests"; d.mkdir(exist_ok=True)
    (d / "texte.jpg").write_bytes(b"ceci n'est pas une image")
    Image.fromarray(np.full((400, 600), 128, np.uint8), "L").save(d / "gris.png")
    Image.fromarray(np.zeros((100, 120, 3), np.uint8)).save(d / "petite.png")
    Image.fromarray(np.zeros((400, 600, 3), np.uint8)).save(d / "image.bmp")
    tuile = next((DB / "6x6" / "Images").glob("*.jpg"))
    shutil.copy(tuile, d / "tuile.jpg")
    prof = dict(driver="GTiff", width=600, height=400, crs="EPSG:32629", transform=from_origin(300000, 3700000, 0.017, 0.017))
    with rasterio.open(d / "u16.tif", "w", count=3, dtype="uint16", photometric="RGB", **prof) as w:
        w.write(np.zeros((3, 400, 600), np.uint16))
    with rasterio.open(d / "sans_roles.tif", "w", count=3, dtype="uint8", photometric="MINISBLACK", **prof) as w:
        w.write(np.zeros((3, 400, 600), np.uint8))
    prof_grossier = prof | {"transform": from_origin(300000, 3700000, 0.5, 0.5)}
    with rasterio.open(d / "satellite_05m.tif", "w", count=3, dtype="uint8", photometric="RGB", **prof_grossier) as w:
        w.write(np.full((3, 400, 600), 90, np.uint8))
    return d


@pytest.fixture(scope="session")
def geotiff_photo(storage):
    """La photo de Validation recopiée en GeoTIFF tuilé RGB 8 bits géoréférencé (EPSG:32629, 1,673 cm/px) :
    mêmes pixels que le JPEG décodé par OpenCV → mêmes détections attendues ; lecture fenêtrée testée."""
    import cv2
    import rasterio
    from rasterio.transform import from_origin
    img, _ = _photo_validation()
    rgb = cv2.imdecode(np.fromfile(str(img), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
    p = storage / "couronnes_tests" / "photo_georef.tif"
    p.parent.mkdir(exist_ok=True)
    with rasterio.open(p, "w", driver="GTiff", width=rgb.shape[1], height=rgb.shape[0], count=3, dtype="uint8", photometric="RGB",
                       crs="EPSG:32629", transform=from_origin(280000, 3640000, 0.01673, 0.01673), tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate") as w:
        w.write(np.moveaxis(rgb, -1, 0))
    return p


# ---------------------------------------------------------------------------------------------- modèle
def test_chargement_modele_onnx(client, modele):
    exp = json.loads(ci.EXPORT_JSON.read_text(encoding="utf-8"))
    assert hashlib.sha256(ci.ONNX.read_bytes()).hexdigest() == exp["sha256"]
    assert modele.seuil == exp["seuil_score_valide"] and abs(modele.seuil - 0.39451) < 1e-9
    info = client.get("/couronnes/modele").json()
    assert info["onnx_sha256"] == exp["sha256"] and info["seuil_score"] == modele.seuil
    assert info["entree"]["forme"] == [1, 3, 640, 640] and info["tuile_px"] == [912, 608]
    assert "AGPL-3.0" in info["licence"] and "pas un diagnostic" in info["avertissement"]
    h = client.get("/health").json()
    assert h["detecteur_couronnes_charge"] is True and h["modele_charge"] is True


def test_onnx_modifie_refuse(tmp_path):
    faux = tmp_path / "m.onnx"
    faux.write_bytes(ci.ONNX.read_bytes() + b"\0")
    with pytest.raises(RuntimeError, match="différent du modèle évalué"):
        ci.charger_modele(1, onnx_path=faux)


# ---------------------------------------------------------------------------------------------- cohérence avec l'expérience
def test_identique_ultralytics_onnx(modele):
    """Même prétraitement et même post-traitement qu'Ultralytics (chemin utilisé pour vérifier l'export)."""
    pytest.importorskip("ultralytics")
    import cv2
    from ultralytics import YOLO
    ul = YOLO(str(ci.ONNX), task="detect")
    tuiles = sorted((DB / "6x6" / "Images").glob("*.jpg"))[:25]
    for f in tuiles:
        rgb = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        b, s = ci.detecter_tuile(modele, rgb)
        o = ul.predict(str(f), imgsz=640, conf=0.001, iou=0.6, max_det=100, device="cpu", verbose=False)[0].boxes
        bu, su = o.xyxy.numpy(), o.conf.numpy()
        k, ku = s >= modele.seuil, su >= modele.seuil
        assert k.sum() == ku.sum(), f.name
        if k.any():
            M, _, _, _ = ci.iou_matrice(b[k], bu[ku])
            j = M.argmax(1)
            assert np.abs(b[k] - bu[ku][j]).max() < 1e-3 and np.abs(s[k] - su[ku][j]).max() < 1e-5


def test_coherence_experience_pytorch_validation(modele):
    """Validation complète (210 tuiles) avec l'évaluateur de l'expérience : mAP50-95 = 0,663 (PyTorch) / 0,664 (ONNX)."""
    import cv2
    sys.path.insert(0, str(ROOT / "scripts"))
    import couronnes_entrainement as ce
    Gv, pv = ce.verites("val")
    P = {}
    for _, r in pv.iterrows():
        rgb = cv2.imdecode(np.fromfile(str(ce.chemin_image(r)), np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        P[r.fichier] = ci.detecter_tuile(modele, rgb)
    m = ce.evaluer_predictions(P, Gv)
    f = ce.prf_au_seuil(P, Gv, modele.seuil)
    exp = json.loads(ci.EXPORT_JSON.read_text(encoding="utf-8"))["controle_equivalence_pt_onnx"]["validation_complete"]
    assert abs(m["map50_95"] - exp["pytorch"]["map50_95"]) < 0.003        # 0,6631 (PyTorch, letterbox rectangulaire)
    assert abs(m["map50_95"] - exp["onnx"]["map50_95"]) < 0.001            # 0,6640 (ONNX via Ultralytics)
    assert abs(f["f1"] - exp["pytorch"]["f1"]) < 0.01


# ---------------------------------------------------------------------------------------------- contrôle d'entrée
@pytest.mark.parametrize("fichier,code", [
    ("texte.jpg", "FICHIER_ILLISIBLE"), ("gris.png", "BANDES_INCOMPATIBLES"), ("petite.png", "IMAGE_TROP_PETITE"),
    ("image.bmp", "FORMAT_NON_SUPPORTE"), ("u16.tif", "RADIOMETRIE_INCOMPATIBLE"), ("sans_roles.tif", "BANDES_INCOMPATIBLES"),
    ("satellite_05m.tif", "ECHELLE_INCOMPATIBLE")])
def test_images_invalides_aucune_detection(client, images_test, fichier, code):
    avant = len(client.get("/couronnes/detections").json())
    chemin = f"couronnes_tests/{fichier}"
    r = client.post("/couronnes/detections", json={"image": chemin})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == code
    assert client.post("/couronnes/compatibilite", json={"image": chemin}).status_code == 422
    assert len(client.get("/couronnes/detections").json()) == avant          # aucune détection créée, aucun score


def test_chemins_refuses(client, tmp_path):
    hors = tmp_path / "x.jpg"; hors.write_bytes(b"x")
    assert client.post("/couronnes/detections", json={"image": str(hors)}).json()["detail"]["code"] == "FICHIER_INVALIDE"
    assert client.post("/couronnes/detections", json={"image": "absent.jpg"}).status_code == 400
    assert client.post("/couronnes/detections", json={"image": "../../etc/passwd"}).status_code == 400


def test_echelle_et_declarations(client, images_test, geotiff_photo):
    # tuile sans EXIF : échelle non vérifiée (signalée), puis déclarée
    r = client.post("/couronnes/compatibilite", json={"image": "couronnes_tests/tuile.jpg"}).json()
    assert r["statut_compatibilite"] == "ECHELLE_NON_VERIFIEE" and r["avertissements"]
    r = client.post("/couronnes/compatibilite", json={"image": "couronnes_tests/tuile.jpg", "gsd_cm": 1.7}).json()
    assert r["statut_compatibilite"] == "DOMAINE_VALIDE" and r["profil"]["source_gsd"] == "declaree"
    assert client.post("/couronnes/compatibilite", json={"image": "couronnes_tests/tuile.jpg", "gsd_cm": 2.1}).json()[
        "statut_compatibilite"] == "HORS_DOMAINE_VALIDE"
    # photo drone d'origine : échelle lue (EXIF + XMP DJI) ; déclaration contradictoire refusée
    img, _ = _photo_validation()
    r = client.post("/couronnes/compatibilite", json={"image": str(img)}).json()
    assert r["statut_compatibilite"] == "DOMAINE_VALIDE" and abs(r["profil"]["gsd_cm"] - 1.67) < 0.02
    assert r["profil"]["appareil"] == "FC6310R"
    assert client.post("/couronnes/compatibilite", json={"image": str(img), "gsd_cm": 3.0}).json()["detail"]["code"] == "DECLARATION_CONTREDITE"
    r = client.post("/couronnes/compatibilite", json={"image": "couronnes_tests/photo_georef.tif"}).json()
    assert r["profil"]["georeference"] and abs(r["profil"]["gsd_cm"] - 1.673) < 1e-3


def test_orthomosaique_olea_pred_refusee():
    """OLEA-PRED (réflectance float32, 5 bandes) : refus explicite, aucune prédiction inventée (profil des métadonnées seul)."""
    f = next((ROOT / "donnees_maroc" / "extrait").rglob("fbs_drone_sr.tif"), None)
    if f is None:
        pytest.skip("OLEA-PRED absent")
    with pytest.raises(ci.ImageIncompatible) as e:
        ci.profiler(f)
    assert e.value.code == "RADIOMETRIE_INCOMPATIBLE"


# ---------------------------------------------------------------------------------------------- tuiles et fusion
@pytest.mark.parametrize("W,H,ov", [(5472, 3648, 320), (5472, 3648, 0), (912, 608, 320), (1000, 700, 100), (14620, 11676, 320), (600, 400, 50)])
def test_grille_tuiles_couvre_et_chevauche(W, H, ov):
    t = ci.grille_tuiles(W, H, ov)
    couvert = np.zeros((H // 4 + 1, W // 4 + 1), bool)
    for x, y, w, h in t:
        assert x >= 0 and y >= 0 and x + w <= W and y + h <= H
        assert w == min(912, W) and h == min(608, H)
        couvert[y // 4:(y + h) // 4, x // 4:(x + w) // 4] = True
    assert couvert[:H // 4, :W // 4].all()
    xs, ys = sorted({x for x, _, _, _ in t}), sorted({y for _, y, _, _ in t})
    for a, b in zip(xs, xs[1:]):
        assert 912 - (b - a) >= ov
    for a, b in zip(ys, ys[1:]):
        assert 608 - (b - a) >= ov
    with pytest.raises(ValueError):
        ci.grille_tuiles(W, H, 700)


def test_fusion_supprime_doublons_inter_tuiles():
    entiere = [1000, 500, 1150, 650]          # couronne vue entière dans la tuile 0
    coupee = [1000, 500, 1080, 650]           # même couronne coupée par le bord gauche de la tuile 1
    voisine = [1300, 500, 1450, 650]          # autre couronne (tuile 1)
    meme_tuile = [1010, 510, 1140, 640]       # chevauche « entière » mais dans la MÊME tuile : la NMS du modèle a déjà tranché
    B = np.array([coupee, entiere, voisine, meme_tuile], float)
    S = np.array([0.95, 0.80, 0.90, 0.50])
    T = np.array([1, 0, 1, 0]); TR = np.array([True, False, False, False])
    g = ci.fusionner(B, S, T, TR)
    assert set(g) == {1, 2, 3}                # la coupée est supprimée malgré son score plus élevé
    # même couronne vue entière dans deux tuiles (IoU élevé) : une seule détection, la plus probable
    g = ci.fusionner(np.array([entiere, [1002, 502, 1151, 651]], float), np.array([0.7, 0.9]), np.array([0, 1]), np.array([False, False]))
    assert list(g) == [1]
    assert len(ci.fusionner(np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), np.zeros(0, bool))) == 0


def test_nms_semantique_torchvision():
    torch = pytest.importorskip("torch")
    import torchvision
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 500, (300, 2)); wh = rng.uniform(20, 120, (300, 2))
    B = np.c_[xy, xy + wh]; S = rng.uniform(0, 1, 300)
    k = ci.nms(B, S, 0.6)
    kt = torchvision.ops.nms(torch.tensor(B), torch.tensor(S), 0.6).numpy()
    assert list(k) == list(kt)


# ---------------------------------------------------------------------------------------------- grandes images
def test_grande_image_jpeg_et_geotiff(client, geotiff_photo):
    """Photo entière 5472 × 3648 (108 tuiles chevauchantes) puis la même en GeoTIFF tuilé (lecture fenêtrée) :
    détections identiques, pas de doublons, rappel/précision cohérents avec la vérité terrain de la photo."""
    img, G = _photo_validation()
    r = client.post("/couronnes/detections", json={"image": str(img), "reference_externe": "test-jpeg"})
    assert r.status_code == 202, r.text
    assert r.json()["tuiles_prevues"] == 108
    st = _attendre(client, r.json()["id"])
    assert st["statut"] == "TERMINEE", st
    res = client.get(f"/couronnes/detections/{st['id']}/resultats").json()
    B = np.array([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in res["couronnes"]])
    assert res["statut_compatibilite"] == "DOMAINE_VALIDE" and res["seuil_score"] == pytest.approx(0.39451)
    assert all(c["score"] >= res["seuil_score"] for c in res["couronnes"])
    vp = _apparier(B, G)
    assert vp / len(G) > 0.9 and vp / len(B) > 0.8, (vp, len(B), len(G))
    M, _, _, _ = ci.iou_matrice(B, B); np.fill_diagonal(M, 0)
    assert (M > 0.5).sum() == 0                                          # aucun doublon
    assert "lon" not in res["couronnes"][0]
    assert client.get(f"/couronnes/detections/{st['id']}/resultats.geojson").json()["detail"]["code"] == "IMAGE_NON_GEOREFERENCEE"
    csv = client.get(f"/couronnes/detections/{st['id']}/resultats.csv")
    assert csv.status_code == 200 and csv.text.count("\n") == len(B) + 1
    ap = client.get(f"/couronnes/detections/{st['id']}/apercu.jpg")
    assert ap.status_code == 200 and ap.headers["content-type"] == "image/jpeg"
    # même image en GeoTIFF
    r2 = client.post("/couronnes/detections", json={"image": "couronnes_tests/photo_georef.tif"})
    st2 = _attendre(client, r2.json()["id"])
    assert st2["statut"] == "TERMINEE", st2
    res2 = client.get(f"/couronnes/detections/{st2['id']}/resultats").json()
    B2 = np.array([[c["x1"], c["y1"], c["x2"], c["y2"]] for c in res2["couronnes"]])
    assert len(B2) == len(B) and np.abs(B2 - B).max() < 0.2
    c0 = res2["couronnes"][0]
    from pyproj import Transformer
    x = 280000 + (c0["x1"] + c0["x2"]) / 2 * 0.01673; y = 3640000 - (c0["y1"] + c0["y2"]) / 2 * 0.01673
    lon, lat = Transformer.from_crs(32629, 4326, always_xy=True).transform(x, y)
    assert abs(c0["x_crs"] - x) < 0.01 and abs(c0["lon"] - lon) < 1e-7 and abs(c0["lat"] - lat) < 1e-7
    assert len(c0["contour_wgs84"]) == 5
    gj = client.get(f"/couronnes/detections/{st2['id']}/resultats.geojson").json()
    assert len(gj["features"]) == len(B2) and gj["features"][0]["geometry"]["type"] == "Polygon"


def test_limites_memoire(client, geotiff_photo, monkeypatch):
    monkeypatch.setattr(ci, "MAX_MPX_GEOTIFF", 5.0)
    r = client.post("/couronnes/detections", json={"image": "couronnes_tests/photo_georef.tif"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "IMAGE_TROP_GRANDE"
    monkeypatch.setattr(ci, "MAX_MPX_GEOTIFF", 1500.0)
    monkeypatch.setattr(ci, "MAX_TUILES", 50)
    r = client.post("/couronnes/detections", json={"image": "couronnes_tests/photo_georef.tif"})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "IMAGE_TROP_GRANDE"


def test_orthomosaique_avec_zone_sans_donnees(storage, modele):
    """Bords sans données (alpha = 0) : tuiles entièrement vides non analysées, aucune détection inventée dans le vide."""
    import rasterio
    from rasterio.transform import from_origin
    p = storage / "couronnes_tests" / "ortho_alpha.tif"
    a = np.zeros((4, 1300, 2000), np.uint8)
    tuile = np.asarray(__import__("PIL.Image", fromlist=["Image"]).open(next((DB / "6x6" / "Images").glob("*.jpg"))).convert("RGB"))
    a[:3, :608, :912] = np.moveaxis(tuile, -1, 0); a[3, :608, :912] = 255
    with rasterio.open(p, "w", driver="GTiff", width=2000, height=1300, count=4, dtype="uint8", photometric="RGB", alpha="YES",
                       crs="EPSG:32629", transform=from_origin(0, 0, 0.0167, 0.0167)) as w:
        w.write(a)
    assert ci.profiler(p)["bande_alpha"] == 4
    res = ci.detecter(modele, p, chevauchement=0)
    assert res["tuiles"]["non_analysees_hors_donnees"] >= 2
    assert all(c["x2"] <= 912 + 1 and c["y2"] <= 608 + 1 for c in res["couronnes"])


# ---------------------------------------------------------------------------------------------- routes
def test_routes_erreurs(client):
    assert client.get("/couronnes/detections/inconnue123").status_code == 404
    assert client.get("/couronnes/detections/..%2f..").status_code == 404
    assert client.get("/couronnes/detections/inconnue123/resultats").json()["detail"]["code"] == "DETECTION_INCONNUE"
    assert client.post("/couronnes/detections", json={"image": "x.jpg", "chevauchement_px": 5000}).status_code == 422
    assert client.post("/couronnes/detections", json={}).status_code == 422


def test_parcours_distinct_du_siamese(client):
    """La détection de couronnes n'altère ni l'état ni le modèle de l'analyse temporelle."""
    info = client.get("/model/info").json()
    assert abs(info["seuil"] - 0.718514) < 1e-6 and len(info["onnx"]) == 5
    assert all(not s.get("nb_couronnes") for s in client.get("/analyses").json())
    assert client.get("/routes").status_code == 200
