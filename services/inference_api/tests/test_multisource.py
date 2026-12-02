"""Phase 1 multi-source : contrôle d'entrée, routage, choix explicite des bandes, réflectance / NaN, non-régression OQDS.

Fichiers réels utilisés (tests ignorés si absents, car data/ et donnees_maroc/ ne sont pas versionnés) :
  - extraits OQDS (fixture zone) ;
  - orthomosaïques drone et images Mohammed VI d'OLEA-PRED (donnees_maroc/extrait) ;
  - OliveTreeCrownsDb : photo DJI brute et rendu coloré de MNT (data/crownsdb).
Aucun de ces tests n'entraîne ni ne modifie un modèle ; les refus sont vérifiés SANS création d'analyse.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, attendre

sys.path.insert(0, str(ROOT / "scripts"))
import olv6_inference as core  # noqa: E402
import olv6_multisource as ms  # noqa: E402

REL = lambda p: str(Path(p).relative_to(Path(p).parents[1]))   # noqa: E731
MA = ROOT / "donnees_maroc" / "extrait"
FBS_DRONE = MA / "olea_pred/FBS images/fbs_drone_sr.tif"
FBS_MN6 = MA / "olea_pred/FBS images/fbs_m6_sr.tif"
STT_DRONE = MA / "satellite_drone/OLEA_PRED_scripts/rast/stt_drone_sr.tif"
STT_MN6 = MA / "satellite_drone/OLEA_PRED_scripts/rast/stt_m6_sr.tif"
FBS_ARBRES = MA / "olea_pred/Shapefiles/Selected_Trees_FBS.shp"
_crowns = glob.glob(str(ROOT / "data/crownsdb/*/OliveTreeCrownsDb"))
CROWNS = Path(_crowns[0]) if _crowns else None
REFERENCE = Path(__file__).parent / "reference" / "oqds_reference_avant_phase1.npz"

maroc = pytest.mark.skipif(not FBS_DRONE.exists(), reason="donnees_maroc absent")
crowns = pytest.mark.skipif(CROWNS is None, reason="OliveTreeCrownsDb absent")


def _nb_analyses(storage):
    return len(list((storage / "analyses").glob("*/statut.json")))


def _refus(client, storage, corps, code, route):
    """POST /analyses doit être refusé AVANT toute mise en file : aucune analyse, donc aucun score."""
    n0 = _nb_analyses(storage)
    r = client.post("/analyses", json=corps)
    assert r.status_code == 422, r.text
    d = r.json()["detail"]
    assert d["code"] == code and d["route"] == route, d
    assert _nb_analyses(storage) == n0, "un refus ne doit créer aucune analyse"
    return d


@pytest.fixture(scope="module")
def variantes(zone):
    """Copies de l'extrait OQDS 2019 : bandes non déclarées, bandes stockées B, G, R (avec descriptions)."""
    import rasterio
    with rasterio.open(zone["2019"]) as s:
        a, prof = s.read(), s.profile
    d = zone["dossier"]
    sans = d / "2019_sans_roles.tif"
    with rasterio.open(sans, "w", **(prof | {"photometric": "MINISBLACK"})) as o:
        o.write(a)
    bgr = d / "2019_bgr.tif"
    with rasterio.open(bgr, "w", **(prof | {"photometric": "MINISBLACK"})) as o:
        o.write(a[::-1])
        o.descriptions = ("Blue", "Green", "Red")
    return {"sans_roles": sans, "bgr": bgr}


@pytest.fixture
def exploratoire_active(monkeypatch):
    from services.inference_api.app import config
    monkeypatch.setattr(config, "EXPLORATOIRE_ACTIVABLE", True)


# ============================================================================================ non-régression OQDS
def test_oqds_bit_pour_bit_avant_apres(zone):
    """Cœur modifié (choix explicite des bandes) : sorties OQDS identiques BIT POUR BIT à la référence figée avant la phase 1."""
    sys.path.insert(0, str(Path(__file__).parent))
    from generer_reference_oqds import CAS, CHAMPS_NUM, CHAMPS_TXT, calculer
    ref = np.load(REFERENCE)
    assert str(ref["sha256_coeur"]) == "a2698c29fd7d61144ce36ed94b73c56e29531e6c2ed4d842f81f3ea1d8ad5c5f"
    act = calculer(zone, core.charger_modele(8))
    for nom, *_ in CAS:
        assert np.array_equal(act[f"{nom}__tree_id"], ref[f"{nom}__tree_id"])
        assert act[f"{nom}__score"].dtype == ref[f"{nom}__score"].dtype == np.float32
        for c in CHAMPS_NUM:
            assert np.array_equal(act[f"{nom}__{c}"], ref[f"{nom}__{c}"]), f"{nom}/{c} diffère"
        for c in CHAMPS_TXT:
            assert (act[f"{nom}__{c}"] == ref[f"{nom}__{c}"]).all(), f"{nom}/{c} diffère"
        assert float(act[f"{nom}__taux_alerte_lot"]) == float(ref[f"{nom}__taux_alerte_lot"])


def test_api_oqds_in_domain_scores_identiques(client, zone):
    r = client.post("/analyses", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]),
                                       "arbres": REL(zone["arbres"]), "capteur_avant": "WorldView-2", "capteur_apres": "WV2",
                                       "date_avant": "2019-06-01", "date_apres": "2021-06-01"})
    assert r.status_code == 202 and r.json()["route"] == "IN_DOMAIN"
    st = attendre(client, r.json()["id"])
    assert st["statut"] == "TERMINEE" and st["route"] == "IN_DOMAIN"
    res = client.get(f"/analyses/{st['id']}/results").json()
    assert res["route"] == "IN_DOMAIN" and res["resume"]["bandes_rgb_lues"] == {"avant": [1, 2, 3], "apres": [1, 2, 3]}
    api = pd.DataFrame(res["arbres"]).sort_values("tree_id")
    ref = np.load(REFERENCE)
    assert np.array_equal(api.tree_id.to_numpy(), ref["principal__tree_id"])
    assert np.array_equal(api.score.to_numpy().astype(np.float32), ref["principal__score"])     # bit pour bit
    assert (api.decision_hors_G4.to_numpy() == ref["principal__decision_hors_G4"]).all()


# ============================================================================================ profilage
def test_profil_oqds(zone):
    p = ms.profiler(zone["2019"])
    assert p.roles_bandes == ["R", "G", "B"] and p.source_roles == "colorinterp"
    assert ms.indices_rgb(p.roles_bandes) == (1, 2, 3)
    assert p.dtype == "uint8" and p.resolution_native_m == 0.5 and p.crs == "EPSG:32633" and p.crs_projete
    assert p.type_detecte == "satellite_rgb"
    # métadonnées absentes : signalées, jamais inventées
    assert p.date_acquisition is None and p.capteur is None
    assert any("Date d'acquisition non renseignée" in a for a in p.avertissements)
    assert any("Capteur non renseigné" in a for a in p.avertissements)
    q = ms.profiler(zone["2019"], capteur="WorldView-2", date="2019-06-01")
    assert (q.capteur, q.source_capteur, q.date_acquisition, q.source_date) == ("WorldView-2", "declaration", "2019-06-01", "declaration")


@maroc
def test_profil_drone_marocain_reel():
    p = ms.profiler(FBS_DRONE)
    assert p.roles_bandes == ["B", "G", "R", "RE", "NIR"] and p.source_roles == "descriptions"
    assert ms.indices_rgb(p.roles_bandes) == (3, 2, 1), "R = bande 3, B = bande 1 : jamais les bandes 1-3 par position"
    assert p.dtype == "float32" and p.radiometrie == "reflectance_flottante" and p.nodata == "nan"
    assert 0.02 < p.resolution_native_m < 0.025 and p.crs == "EPSG:26191"
    assert p.type_detecte == "drone_orthomosaique_multispectrale"
    # remplissage non déclaré (1/65536 sur les 5 bandes, nodata déclaré = NaN) : détecté, signalé, exclu
    assert p.fond_valeur is not None and 0 < p.fond_valeur < 1e-4 and p.part_invalide > 0.3
    assert any("remplissage non déclarée" in a for a in p.avertissements)
    assert p.plausibilite_spectrale["statut"] == "a_confirmer"
    m = ms.profiler(FBS_MN6)
    assert m.roles_bandes == ["B", "G", "R", "NIR"] and m.type_detecte == "satellite_multispectrale"
    assert 0.5 < m.resolution_native_m < 0.52 and m.part_invalide > 0.5     # NaN hors verger comptés invalides


@crowns
def test_profil_photo_dji_brute():
    p = ms.profiler(sorted((CROWNS / "1x1/Images").glob("*.JPG"))[0])
    assert p.type_detecte == "drone_image_brute" and not p.georeference
    assert p.capteur == "DJI FC6310R" and p.source_capteur == "exif"
    assert p.date_acquisition.startswith("2021:04:27") and p.source_date == "exif"
    assert p.source_resolution == "exif_estimation" and 0.015 < p.resolution_native_m < 0.018


# ============================================================================================ refus explicites
@crowns
def test_rendu_mnt_colorise_rejete(client, storage):
    mnt = CROWNS / "Other File/DEM_Meknas.tif"
    p = ms.profiler(mnt)
    assert p.n_bandes == 3 and p.dtype == "uint8" and p.roles_bandes == ["R", "G", "B"]   # passerait un contrôle naïf
    assert p.type_detecte == "rendu_cartographique"
    d = _refus(client, storage, {"image_avant": str(mnt), "image_apres": str(mnt), "arbres": str(mnt)},
               "ENTREE_REJETEE", "REJECTED")
    assert "RENDU_CARTOGRAPHIQUE" in d["compatibilite"]["codes"]


@crowns
def test_photo_dji_modele_specialise_et_declaration_contredite(client, storage, zone):
    jpg = str(sorted((CROWNS / "1x1/Images").glob("*.JPG"))[0])
    d = _refus(client, storage, {"image_avant": jpg, "image_apres": jpg, "arbres": REL(zone["arbres"])},
               "MODELE_SPECIALISE_REQUIS", "SPECIALIZED_MODEL_REQUIRED")
    assert d["compatibilite"]["modele_requis"] and d["compatibilite"]["inference_autorisee"] is False
    d = _refus(client, storage, {"image_avant": jpg, "image_apres": jpg, "arbres": REL(zone["arbres"]),
                                 "type_image_avant": "photo_feuille_branche"}, "ENTREE_REJETEE", "REJECTED")
    assert "DECLARATION_CONTREDITE" in d["compatibilite"]["codes"]


def test_declaration_contredite_oqds(client, storage, zone):
    d = _refus(client, storage, {"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"]),
                                 "type_image_avant": "drone_orthomosaique_rgb"}, "ENTREE_REJETEE", "REJECTED")
    assert "DECLARATION_CONTREDITE" in d["compatibilite"]["codes"]


def test_capteurs_differents_et_dates_inversees(client, storage, zone):
    base = {"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"])}
    d = _refus(client, storage, base | {"capteur_avant": "WorldView-2", "capteur_apres": "Pleiades-1A"}, "ENTREE_REJETEE", "REJECTED")
    assert "CAPTEURS_DIFFERENTS" in d["compatibilite"]["codes"]
    d = _refus(client, storage, base | {"date_avant": "2021-06-01", "date_apres": "2019-06-01"}, "ENTREE_REJETEE", "REJECTED")
    assert "ORDRE_DES_DATES" in d["compatibilite"]["codes"]


def test_ndvi_colorise_oqds_rejete(client, storage, zone):
    """2019_WV2_NDVI.tif : 4 bandes uint8 étiquetées R, G, B (+ alpha), mais c'est un NDVI colorisé (≈ 200 couleurs)."""
    ndvi = ROOT / "data/raw/repository/raster_data/2019_WV2_NDVI.tif"
    if not ndvi.exists():
        pytest.skip("NDVI OQDS absent")
    p = ms.profiler(ndvi)
    assert p.dtype == "uint8" and p.roles_bandes[:3] == ["R", "G", "B"] and p.type_detecte == "rendu_cartographique"
    d = _refus(client, storage, {"image_avant": str(ndvi), "image_apres": str(ndvi), "arbres": REL(zone["arbres"])},
               "ENTREE_REJETEE", "REJECTED")
    assert "RENDU_CARTOGRAPHIQUE" in d["compatibilite"]["codes"]


def test_raster_mono_bande_sans_roles_rejete(client, storage, zone):
    import rasterio
    with rasterio.open(zone["2019"]) as s:
        a, prof = s.read(1), s.profile
    f = zone["dossier"] / "2019_mono.tif"
    with rasterio.open(f, "w", **(prof | {"count": 1, "photometric": "MINISBLACK"})) as o:
        o.write(a, 1)
    d = _refus(client, storage, {"image_avant": REL(f), "image_apres": REL(f), "arbres": REL(zone["arbres"])},
               "ENTREE_REJETEE", "REJECTED")
    assert "BANDES_NON_IDENTIFIEES" in d["compatibilite"]["codes"]


def test_fichier_illisible_et_type_inconnu(client, storage, zone):
    faux = zone["dossier"] / "pas_une_image.tif"
    faux.write_text("ceci n'est pas un raster")
    d = _refus(client, storage, {"image_avant": REL(faux), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"])},
               "ENTREE_REJETEE", "REJECTED")
    assert d["compatibilite"]["codes"] == ["FICHIER_ILLISIBLE"]
    r = client.post("/analyses", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]),
                                       "arbres": REL(zone["arbres"]), "type_image_avant": "hyperspectral_magique"})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "TYPE_INCONNU"


# ============================================================================================ bandes : jamais par position
def test_bandes_non_declarees_rejetees_puis_declarees(client, storage, zone, variantes):
    base = {"image_avant": REL(variantes["sans_roles"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"])}
    d = _refus(client, storage, base, "ENTREE_REJETEE", "REJECTED")
    assert "BANDES_NON_IDENTIFIEES" in d["compatibilite"]["codes"]
    with pytest.raises(core.ErreurDonnees, match="rôles des bandes"):
        core.bandes_rgb(variantes["sans_roles"])        # le cœur refuse aussi (ligne de commande)
    # ordre déclaré explicitement par l'utilisateur : accepté, tracé, mêmes scores bit pour bit
    r = client.post("/analyses", json=base | {"bandes_avant": ["R", "G", "B"]})
    assert r.status_code == 202 and r.json()["route"] == "IN_DOMAIN"
    assert any("déclaré par l'utilisateur" in a or "fournis par l'utilisateur" in a for a in r.json()["avertissements_entree"])
    st = attendre(client, r.json()["id"])
    api = pd.DataFrame(client.get(f"/analyses/{st['id']}/results").json()["arbres"]).sort_values("tree_id")
    assert np.array_equal(api.score.to_numpy().astype(np.float32), np.load(REFERENCE)["principal__score"])


def test_declaration_de_bandes_contredite(client, storage, zone, variantes):
    d = _refus(client, storage, {"image_avant": REL(variantes["bgr"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"]),
                                 "bandes_avant": ["R", "G", "B"]}, "ENTREE_REJETEE", "REJECTED")
    assert "DECLARATION_CONTREDITE" in d["compatibilite"]["codes"]


def test_bgr_exploratoire_desactive_par_defaut(client, storage, zone, variantes):
    corps = {"image_avant": REL(variantes["bgr"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"]),
             "autoriser_exploratoire": True}
    d = _refus(client, storage, corps, "EXPLORATOIRE_DESACTIVE", "EXPLORATORY")
    assert d["compatibilite"]["bandes_rgb"][0] == [3, 2, 1]


def test_bgr_exploratoire_active_selection_explicite(client, storage, zone, variantes, exploratoire_active):
    corps = {"image_avant": REL(variantes["bgr"]), "image_apres": REL(zone["2021"]), "arbres": REL(zone["arbres"])}
    _refus(client, storage, corps, "EXPLORATOIRE_NON_DEMANDE", "EXPLORATORY")
    r = client.post("/analyses", json=corps | {"autoriser_exploratoire": True})
    assert r.status_code == 202 and r.json()["route"] == "EXPLORATORY"
    st = attendre(client, r.json()["id"])
    res = client.get(f"/analyses/{st['id']}/results").json()
    assert res["route"] == "EXPLORATORY" and res["message_lot"].startswith("EXPLORATOIRE")
    assert res["resume"]["bandes_rgb_lues"]["avant"] == [3, 2, 1]
    # bandes choisies par rôle : on retrouve exactement les scores de l'image d'origine
    api = pd.DataFrame(res["arbres"]).sort_values("tree_id")
    assert np.array_equal(api.score.to_numpy().astype(np.float32), np.load(REFERENCE)["principal__score"])


# ============================================================================================ données marocaines réelles
@maroc
def test_coeur_refuse_drone_marocain_sans_score():
    """D1 + D2 de l'audit : le cœur ne lit plus B, G, R comme R, G, B et ne convertit plus la réflectance en silence."""
    assert core.bandes_rgb(FBS_DRONE) == (3, 2, 1)
    faux_modele = SimpleNamespace(calib={"G3_bande": [0.5, 0.9]}, seuil=0.7)
    with pytest.raises(core.ErreurDonnees, match="float32"):
        core.analyser(faux_modele, FBS_DRONE, FBS_DRONE, FBS_ARBRES)
    ref = core.reference_grid(FBS_MN6)
    with pytest.raises(core.ErreurDonnees, match="8 bits"):
        core.read_aligned(FBS_MN6, ref, ((0, 10), (0, 10)), (3, 2, 1))


@maroc
def test_api_drone_et_mn6_marocains(client, storage, exploratoire_active):
    dates = {"date_avant": "2023-10-01", "date_apres": "2025-10-01"}   # paire hypothétique : même fichier aux deux dates
    for f in (FBS_DRONE, STT_DRONE):
        d = _refus(client, storage, {"image_avant": str(f), "image_apres": str(f), "arbres": str(FBS_ARBRES),
                                     "autoriser_exploratoire": True, **dates}, "INFERENCE_NON_AUTORISEE", "EXPLORATORY")
        assert "agrégation spatiale" in d["message"]
        assert "conversion radiométrique" in d["message"]
    d = _refus(client, storage, {"image_avant": str(STT_MN6), "image_apres": str(STT_MN6), "arbres": str(FBS_ARBRES),
                                 "autoriser_exploratoire": True, **dates}, "INFERENCE_NON_AUTORISEE", "EXPLORATORY")
    assert d["compatibilite"]["bandes_rgb"] == [[3, 2, 1], [3, 2, 1]]
    d = _refus(client, storage, {"image_avant": str(FBS_DRONE), "image_apres": str(FBS_MN6), "arbres": str(FBS_ARBRES)},
               "ENTREE_REJETEE", "REJECTED")
    assert {"TYPES_DIFFERENTS", "RESOLUTIONS_INCOMPATIBLES"} <= set(d["compatibilite"]["codes"])


@maroc
def test_api_drone_marocain_desactive_par_defaut(client, storage):
    _refus(client, storage, {"image_avant": str(FBS_DRONE), "image_apres": str(FBS_DRONE), "arbres": str(FBS_ARBRES),
                             "autoriser_exploratoire": True}, "EXPLORATOIRE_DESACTIVE", "EXPLORATORY")


@maroc
def test_agregation_drone_exacte_sans_contamination():
    """Prétraitement drone PRÉPARÉ : moyenne exacte des pixels valides, NaN et fond nul exclus, unités d'origine."""
    from rasterio.transform import from_origin
    p = ms.profiler(FBS_DRONE)
    import geopandas as gpd
    v = gpd.read_file(ROOT / "outputs/validation_maroc/inventaire_geographique.gpkg", layer="vergers").set_index("site")
    x0, y0, x1, y1 = v.loc["fkih_ben_salah"].geometry.buffer(20).bounds
    x0, y1 = np.floor(x0 / 0.5) * 0.5, np.ceil(y1 / 0.5) * 0.5
    w, h = int(np.ceil((x1 - x0) / 0.5)), int(np.ceil((y1 - y0) / 0.5))
    tr = from_origin(x0, y1, 0.5, 0.5)
    arr, masque = ms.grille_reflectance(FBS_DRONE, p, "EPSG:26191", tr, w, h)
    arr2, n = ms.agreger_moyenne(FBS_DRONE, p, tr, w, h, lignes_par_bloc=7)
    assert np.array_equal(arr, arr2, equal_nan=True), "résultat indépendant du découpage en blocs"
    assert masque.any() and (~masque).any()
    vals = arr[:, masque]
    assert np.isfinite(vals).all() and vals.min() > 0 and vals.max() < 1.5     # réflectance, ni 0 de fond ni 8 bits
    plein = n[masque] >= 400                      # (0,5 / 0,0226)² ≈ 490 pixels source par pixel cible intérieur
    assert plein.mean() > 0.8 and n.max() <= 23 * 23   # 0,5 / 0,02258 = 22,1 : au plus 23 × 23 centres
    assert vals.min() > 10 * p.fond_valeur, "aucune valeur de remplissage (1/65536) ne doit subsister après agrégation"
    # bordure : recalcul MANUEL d'un pixel cible en partie dans le remplissage → moyenne de ses seuls pixels valides
    import rasterio
    from rasterio.windows import Window
    ri, ci = np.argwhere(masque & (n > 0) & (n < 300))[0]
    with rasterio.open(FBS_DRONE) as s:
        x0c, y0c = tr * (ci, ri)
        fen = Window(*[int(v) - 2 for v in ~s.transform * (x0c, y0c)], 30, 30)
        bloc = s.read(window=fen).astype(np.float64)
        rr, cc = np.mgrid[0:bloc.shape[1], 0:bloc.shape[2]]
        xs, ys = s.window_transform(fen) * (cc + 0.5, rr + 0.5)
    tc, tl = ~tr * (xs, ys)
    dans = (np.floor(tc) == ci) & (np.floor(tl) == ri)
    valides = dans & ~(bloc == p.fond_valeur).all(0) & np.isfinite(bloc).all(0)
    assert valides.sum() == n[ri, ci] and 0 < valides.sum() < dans.sum()      # le pixel contient bien du remplissage
    assert abs(bloc[2][valides].mean() - arr[0, ri, ci]) < 1e-6               # R = bande 3, moyenne des seuls valides


# ============================================================================================ points d'accès
@maroc
def test_endpoint_profil_et_compatibilite(client):
    r = client.post("/images/profil", json={"chemin": str(FBS_MN6)})
    assert r.status_code == 200
    j = r.json()
    assert j["profil"]["roles_bandes"] == ["B", "G", "R", "NIR"] and j["controles_siamese_v2"]["C4_radiometrie"] == "a_pretraiter"
    assert j["route_si_paire_homogene"]["route"] == "EXPLORATORY" and j["route_si_paire_homogene"]["inference_autorisee"] is False
    c = client.post("/compatibilite", json={"image_avant": str(FBS_MN6)}).json()
    assert c["route"] == "SPECIALIZED_MODEL_REQUIRED" and c["codes"] == ["IMAGE_SEULE"]
    assert client.post("/images/profil", json={"chemin": "C:/Windows/win.ini"}).status_code == 400


def test_endpoint_routes(client):
    j = client.get("/routes").json()
    assert set(j["routes"]) == {"IN_DOMAIN", "EXPLORATORY", "SPECIALIZED_MODEL_REQUIRED", "REJECTED"}
    assert j["mode_exploratoire_activable"] is False
