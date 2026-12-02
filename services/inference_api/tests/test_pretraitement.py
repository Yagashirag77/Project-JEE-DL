"""Phase 2 : prétraitement multi-capteurs, compatibilité capteur, précision des coordonnées.

Tests unitaires sur données synthétiques (comportement exact connu) et tests d'intégration sur données réelles
(extraits OQDS ; orthomosaïques OLEA-PRED, ignorés si donnees_maroc/ est absent). Aucun entraînement ; aucun score
n'est calculé sur une image marocaine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT, attendre

sys.path.insert(0, str(ROOT / "scripts"))
import olv6_coordonnees as co  # noqa: E402
import olv6_inference as core  # noqa: E402
import olv6_multisource as ms  # noqa: E402
import olv6_pretraitement as pt  # noqa: E402

REL = lambda p: str(Path(p).relative_to(Path(p).parents[1]))   # noqa: E731
MA = ROOT / "donnees_maroc" / "extrait"
FBS_DRONE = MA / "olea_pred/FBS images/fbs_drone_sr.tif"
FBS_MN6 = MA / "olea_pred/FBS images/fbs_m6_sr.tif"
STT_DRONE = MA / "satellite_drone/OLEA_PRED_scripts/rast/stt_drone_sr.tif"
REFERENCE = Path(__file__).parent / "reference" / "oqds_reference_avant_phase1.npz"
maroc = pytest.mark.skipif(not FBS_DRONE.exists(), reason="donnees_maroc absent")


def _ecrire_raster(path, arr, crs="EPSG:32633", transform=None, nodata=None, descriptions=None):
    import rasterio
    from affine import Affine
    transform = transform or Affine(0.05, 0, 706500.0, 0, -0.05, 4511000.0)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[2], height=arr.shape[1], count=arr.shape[0],
                       dtype=arr.dtype, crs=crs, transform=transform, nodata=nodata) as o:
        o.write(arr)
        if descriptions:
            o.descriptions = descriptions
    return path


@pytest.fixture(scope="module")
def decale_hors_grille(zone):
    """Copies des extraits OQDS 2019 et 2021 translatées de 0,25 m : même contenu, plus sur la grille OQDS historique."""
    import rasterio
    from affine import Affine
    out = {}
    for an in ("2019", "2021"):
        with rasterio.open(zone[an]) as s:
            a, prof = s.read(), s.profile
        t = prof["transform"]
        p = zone["dossier"] / f"{an}_hors_grille.tif"
        with rasterio.open(p, "w", **(prof | {"transform": Affine(t.a, t.b, t.c + 0.25, t.d, t.e, t.f)})) as o:
            o.write(a)
        out[an] = p
    return out


# ============================================================================================ 1. compatibilité capteur
def test_signature_grille_oqds(zone, decale_hors_grille):
    assert ms.profiler(zone["2019"]).grille_oqds_historique
    assert ms.profiler(ROOT / "data/raw/repository/raster_data/2021_WV2_RGB.tif").grille_oqds_historique
    assert not ms.profiler(decale_hors_grille["2019"]).grille_oqds_historique


def test_ancien_appel_oqds_sans_capteur_mode_historique(client, zone):
    r = client.post("/compatibilite", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"])}).json()
    assert r["route"] == "IN_DOMAIN" and r["mode_entree"] == "COMPATIBILITE_HISTORIQUE_OQDS"
    assert r["capteur_verifie"] is False
    assert all(p["capteur"] is None for p in r["profils"]), "aucune valeur de capteur ne doit être inventée"
    assert any("COMPATIBILITÉ HISTORIQUE" in a for a in r["avertissements"])
    # avec le capteur déclaré : route standard
    r = client.post("/compatibilite", json={"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]),
                                            "capteur_avant": "WV2", "capteur_apres": "WorldView-2"}).json()
    assert r["route"] == "IN_DOMAIN" and r["mode_entree"] == "STANDARD" and r["capteur_verifie"] is True


def test_nouvel_import_capteur_inconnu_pas_in_domain(client, storage, zone, decale_hors_grille):
    corps = {"image_avant": REL(decale_hors_grille["2019"]), "image_apres": REL(decale_hors_grille["2021"]),
             "arbres": REL(zone["arbres"])}
    r = client.post("/compatibilite", json=corps).json()
    assert r["route"] == "EXPLORATORY" and "CAPTEUR_INCONNU" in r["codes"] and r["mode_entree"] == "STANDARD"
    n0 = len(list((storage / "analyses").glob("*/statut.json")))
    rr = client.post("/analyses", json=corps)
    assert rr.status_code == 422 and rr.json()["detail"]["code"] == "EXPLORATOIRE_DESACTIVE"
    assert len(list((storage / "analyses").glob("*/statut.json"))) == n0
    # même image avec le capteur renseigné : contrat satisfait
    r = client.post("/compatibilite", json=corps | {"capteur_avant": "WV2", "capteur_apres": "WV2"}).json()
    assert r["route"] == "IN_DOMAIN" and r["mode_entree"] == "STANDARD"


def test_fichiers_incompatibles_toujours_refuses(client):
    if not FBS_DRONE.exists():
        pytest.skip("donnees_maroc absent")
    r = client.post("/compatibilite", json={"image_avant": str(FBS_DRONE), "image_apres": str(FBS_MN6)}).json()
    assert r["route"] == "REJECTED"


# ============================================================================================ 2. bandes
def test_selection_bandes_par_role(tmp_path):
    a = np.random.default_rng(0).integers(0, 255, (3, 40, 40), dtype=np.uint8)
    bgr = _ecrire_raster(tmp_path / "bgr.tif", a, descriptions=("Blue", "Green", "Red"))
    sel = pt.selection_bandes(ms.profiler(bgr))
    assert sel.indices == (3, 2, 1) and sel.certitude == "metadonnees"
    import rasterio
    sans = tmp_path / "sans.tif"
    with rasterio.open(bgr) as s, rasterio.open(sans, "w", **(s.profile | {"photometric": "MINISBLACK"})) as o:
        o.write(s.read())
    p = ms.profiler(sans)
    assert p.source_roles == "inconnue"
    with pytest.raises(pt.PretraitementRefuse):
        pt.selection_bandes(p)
    q = ms.profiler(sans, bandes=["R", "G", "B"])
    s2 = pt.selection_bandes(q)
    assert s2.indices == (1, 2, 3) and s2.certitude == "declaration" and s2.remarques


def test_verifier_ordre_bandes_detecte_une_permutation():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(4, 80, 80)).astype(np.float32)
    ref = base + 0.1 * rng.normal(size=base.shape).astype(np.float32)
    roles = ("B", "G", "R", "NIR")
    assert pt.verifier_ordre_bandes(base, roles, ref, roles)["statut"] == "confirme"
    r = pt.verifier_ordre_bandes(base[[0, 1, 3, 2]], roles, ref, roles)        # R et NIR intervertis
    assert r["statut"] == "douteux" and r["affectation_meilleure"]["R"] == "NIR"
    autre = rng.normal(size=base.shape).astype(np.float32)                   # images sans rapport
    assert pt.verifier_ordre_bandes(base, roles, autre, roles)["statut"] == "non_concluant"


# ============================================================================================ 3. radiométrie et masquage
def test_radiometrie_aucune_conversion_arbitraire():
    p8, p16, pr = (ms.Profil(chemin="x", radiometrie=r) for r in ("uint8", "entier_16_bits", "reflectance_flottante"))
    a = np.full((3, 4, 4), 1000, np.uint16)
    with pytest.raises(pt.PretraitementRefuse):
        pt.vers_reflectance(a, p16)                       # ni 1/10000 ni 1/65535 supposés
    np.testing.assert_allclose(pt.vers_reflectance(a, p16, gain=[1e-4, 2e-4, 1e-4], offset=0.0)[1], 0.2, rtol=1e-6)
    with pytest.raises(pt.PretraitementRefuse):
        pt.vers_reflectance(a.astype(np.uint8), p8)
    r = np.full((3, 4, 4), 0.25, np.float32)
    assert np.array_equal(pt.vers_reflectance(r, pr), r)
    d = pt.decrire_radiometrie(p16, np.array([0, 2047.0]))
    assert d["profondeur_effective_bits"] == 11 and "non disponible" in d["conversion_vers_8bits"]


def test_masque_validite_et_remplissage():
    a = np.full((4, 10, 10), 0.2, np.float32)
    a += np.random.default_rng(2).normal(0, 0.01, a.shape).astype(np.float32)
    a[:, 0, :] = 1 / 65536          # remplissage non déclaré
    a[1, 1, 0] = np.nan
    a[:, 2, 0] = -9999              # nodata déclaré
    a[0, 3, 0] = -5e-10             # bruit infime : conservé
    a[2, 4, 0] = -0.2               # réflectance nettement négative : masquée
    cand = pt.detecter_remplissage(a)
    assert cand[0]["valeur"] == pytest.approx(1 / 65536) and cand[0]["part"] == pytest.approx(0.1)
    ok, causes = pt.masque_validite(a, nodata=-9999, fond_valeur=1 / 65536)
    assert not ok[0].any() and not ok[1, 0] and not ok[2, 0] and ok[3, 0] and not ok[4, 0]
    assert causes["remplissage"] == 0.1 and causes["total_invalide"] == pytest.approx(0.13)


# ============================================================================================ 4. résolution et grilles
@pytest.mark.parametrize("res, methode", [(0.5, "identite"), (0.505, "identite"), (0.0226, "agregation_exacte"),
                                          (0.3, "moyenne_surfacique"), (0.55, "bilineaire"), (0.7, "refus"), (None, "refus")])
def test_plan_reechantillonnage(res, methode):
    assert pt.plan_reechantillonnage(res)["methode"] == methode


def test_grille_alignee():
    g = pt.grille_alignee((364204.638, 204872.021, 364459.390, 205237.701), "EPSG:26191", 0.5)
    l, b, r, t = g.bounds
    assert l % 0.5 == 0 and t % 0.5 == 0 and l <= 364204.638 and t >= 205237.701 and r >= 364459.390 and b <= 204872.021
    g2 = pt.grille_alignee((706170.3, 4510000.2, 706190.9, 4510010.7), "EPSG:32633", 0.5, origine=(706165.0, 4513574.0))
    assert ((g2.transform.c - 706165.0) / 0.5).is_integer()


def test_agregation_exacte_meme_crs_et_reprojection(tmp_path):
    from affine import Affine
    rng = np.random.default_rng(3)
    a = rng.uniform(0.05, 0.6, (3, 100, 100)).astype(np.float32)       # 0,05 m → ×10 vers 0,5 m
    a[:, :10, :] = 1 / 65536                                             # remplissage (une rangée de mailles)
    a[0, 50, 50] = np.nan
    src = _ecrire_raster(tmp_path / "drone.tif", a, nodata=float("nan"), descriptions=("Red", "Green", "Blue"))
    p = ms.profiler(src)
    assert p.fond_valeur == pytest.approx(1 / 65536)
    g = pt.Grille("EPSG:32633", Affine(0.5, 0, 706500.0, 0, -0.5, 4511000.0), 10, 10)
    arr, j = pt.reechantillonner(src, p, g)
    assert j["methode"] == "agregation_exacte"
    attendu = a[:, 10:, :].reshape(3, 9, 10, 10, 10).astype(np.float64)
    attendu = np.where(np.isfinite(attendu).all(0, keepdims=True), attendu, np.nan)
    attendu = np.nanmean(attendu, axis=(2, 4))
    assert np.isnan(arr[:, 0]).all(), "les mailles de remplissage restent sans donnée (jamais moyennées)"
    np.testing.assert_allclose(arr[:, 1:], attendu, rtol=1e-6)
    # reprojection (fuseau UTM voisin) : valeurs bornées par la source, aucune maille contaminée par le remplissage
    gb = pt.grille_alignee(pt._bounds_dans(src, "EPSG:32634"), "EPSG:32634", 0.5)
    r2, _ = pt.reechantillonner(src, p, gb)
    v = r2[np.isfinite(r2)]
    assert v.size > 0 and v.min() >= 0.05 and v.max() <= 0.6


def test_identite_grille_oqds_bit_pour_bit(zone):
    import rasterio
    p = ms.profiler(zone["2019"])
    with rasterio.open(zone["2019"]) as s:
        direct, t, w, h = s.read(), s.transform, s.width, s.height
    arr, j = pt.reechantillonner(zone["2019"], p, pt.Grille("EPSG:32633", t, w, h))
    assert j["methode"] == "identite" and j["realignement"].startswith("aucun")
    assert np.array_equal(arr, direct.astype(np.float32))


# ============================================================================================ 5. recalage
def test_recalage_detecte_decalage_connu(zone):
    import rasterio
    with rasterio.open(zone["2021"]) as s:
        a21 = s.read().astype(np.float32)
    L = 0.299 * a21[0] + 0.587 * a21[1] + 0.114 * a21[2]
    L[(a21 == 0).all(0)] = np.nan                            # fond hors parcelles masqué (sinon ancrage à 0)
    b = np.roll(L, (3, -2), axis=(0, 1))
    r = pt.verifier_recalage(L, b)
    assert r["verdict"] == "decalage_global" and r["norme_px"] == pytest.approx(np.hypot(3, 2), abs=0.3)
    assert r["decalage_median_px"] == pytest.approx([3, -2], abs=0.3)       # à appliquer à la position dans b
    bruit = np.random.default_rng(4).normal(size=b.shape).astype(np.float32)
    assert pt.verifier_recalage(L, bruit)["verdict"] in ("non_verifiable", "deformation_locale")


def test_recalage_trame_periodique_signalee_ambigue():
    """Plantation régulière (période 14 px) : décalage indéterminé à une période près → tuiles ambiguës, pas de verdict."""
    yy, xx = np.mgrid[0:512, 0:512]
    trame = (np.cos(2 * np.pi * yy / 14) + np.cos(2 * np.pi * xx / 14)).astype(np.float32)
    r = pt.verifier_recalage(trame, np.roll(trame, (3, 0), axis=(0, 1)))
    assert r["tuiles_ambigues_periodicite"] > 0.8 * r["tuiles"] and r["verdict"] == "non_verifiable"


# ============================================================================================ 6. harmonisation radiométrique
def test_harmonisation_corrige_le_global_et_preserve_le_changement_local(zone):
    import rasterio
    with rasterio.open(zone["2019"]) as s:
        ref = s.read().astype(np.float32)
    cible = 1.15 * ref + 8.0
    sol = np.array([200.0, 190.0, 170.0], np.float32)
    zone_chg = (slice(None), slice(300, 420), slice(300, 420))
    cible[zone_chg] = (1.15 * sol + 8.0)[:, None, None]
    h, rap = pt.harmoniser_radiometrie(ref, cible)
    np.testing.assert_allclose(rap["gains"], 1 / 1.15, rtol=0.01)
    np.testing.assert_allclose(rap["offsets"], -8 / 1.15, atol=0.5)
    hors = np.ones(ref.shape[1:], bool); hors[300:420, 300:420] = False
    assert np.abs(h - ref)[:, hors].mean() < 0.5
    chg_vrai = np.abs(sol[:, None, None] - ref[zone_chg]).mean()
    assert np.abs(h[zone_chg] - ref[zone_chg]).mean() == pytest.approx(chg_vrai, rel=0.02), "le changement réel doit subsister"


def test_harmonisation_refus_documente():
    a = np.random.default_rng(5).uniform(0, 1, (3, 20, 20)).astype(np.float32)
    with pytest.raises(pt.PretraitementRefuse):
        pt.harmoniser_radiometrie(a, a)                      # 400 pixels < 1000
    b = np.random.default_rng(6).uniform(0, 1, (3, 100, 100)).astype(np.float32)
    with pytest.raises(pt.PretraitementRefuse):
        pt.harmoniser_radiometrie(b, b * 1.1, part_pif_min=1.01)


# ============================================================================================ 7. précision des coordonnées
def test_decimales_et_tolerance(tmp_path):
    (tmp_path / "a.csv").write_text("tree_id,lon,lat\n1,17.12345678,40.12345678\n2,17.1234567,40.123\n", encoding="utf-8")
    assert co.decimales_coordonnees(tmp_path / "a.csv") == {"min": 3, "median": 7.5, "max": 8, "n": 4}
    gj = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[17.1, 40.12], [17.12, 40.1], [17.1, 40.1]]]}}]}
    (tmp_path / "b.geojson").write_text(json.dumps(gj), encoding="utf-8")
    assert co.decimales_coordonnees(tmp_path / "b.geojson")["min"] == 1
    q8 = co.quantum_metres(8, True, 40.7)
    assert 1.0e-3 < q8 < 1.2e-3
    assert co.tolerance_bord(None) == co.TOL_BORD_HISTORIQUE
    assert co.tolerance_bord(q8) < 0.002
    with pytest.raises(co.PrecisionInsuffisante):
        co.tolerance_bord(co.quantum_metres(6, True, 40.7))
    r, c = co.indices_pixels([9.9995, 10.0005], [3.2, 3.2], 0.001)
    assert list(c) == [10, 10] and list(r) == [3, 3]
    assert list(co.positions_ambigues([9.9995, 10.4], [3.2, 3.2], 0.001)) == [True, False]


def _arrondir_geojson(src, dst, d):
    import geopandas as gpd
    g = gpd.read_file(src)
    feats = ",".join(f'{{"type":"Feature","properties":{{"tree_id":{int(i)}}},"geometry":{{"type":"Point","coordinates":[{x:.{d}f},{y:.{d}f}]}}}}'
                     for i, x, y in zip(g.tree_id, g.geometry.x, g.geometry.y))
    Path(dst).write_text('{"type":"FeatureCollection","features":[' + feats + "]}", encoding="utf-8")
    return dst


def test_correction_isolee_restaure_les_pixels(zone):
    ref = core.reference_grid(zone["2019"])
    exact, _ = core.load_trees(zone["arbres"], None, ref)
    rond = _arrondir_geojson(zone["arbres"], zone["dossier"] / "arbres_8dec.geojson", 8)
    hist, _ = core.load_trees(rond, None, ref)
    assert "position_ambigue" not in hist, "chemin historique : aucune colonne ajoutée"
    e, h = exact.set_index("tree_id"), hist.set_index("tree_id").loc[exact.tree_id]
    n_hist = int(((e.row != h.row) | (e["col"] != h["col"])).sum())
    assert n_hist > 0, "l'arrondi à 8 décimales déplace des arbres d'un pixel avec la règle historique"
    q = co.precision_depuis_fichier(rond, None)["quantum_m"]
    cor, _ = core.load_trees(rond, None, ref, co.tolerance_bord(q))
    c = cor.set_index("tree_id").loc[exact.tree_id]
    diff = (e.row != c.row) | (e["col"] != c["col"])
    # résidu possible : arbre réellement situé dans la bande d'incertitude de l'arrondi (non sur un bord) → signalé
    assert diff.sum() <= max(1, n_hist // 100) and c.position_ambigue[diff].all()
    assert c.position_ambigue.sum() >= n_hist


def test_api_precision_coordonnees(client, storage, zone):
    rond = _arrondir_geojson(zone["arbres"], zone["dossier"] / "arbres_8dec_api.geojson", 8)
    base = {"image_avant": REL(zone["2019"]), "image_apres": REL(zone["2021"]), "arbres": REL(rond)}
    ref = np.load(REFERENCE)["principal__score"]
    scores = {}
    for nom, extra in (("historique", {}), ("correction", {"precision_coordonnees": "auto"})):
        r = client.post("/analyses", json=base | extra)
        assert r.status_code == 202, r.text
        st = attendre(client, r.json()["id"])
        res = client.get(f"/analyses/{st['id']}/results").json()
        arb = pd.DataFrame(res["arbres"]).sort_values("tree_id")
        scores[nom] = arb.score.to_numpy().astype(np.float32)
        if nom == "correction":
            ambigus = arb.position_ambigue.to_numpy()
            assert "position_ambigue" in arb and res["resume"]["precision_coordonnees"]["arbres_position_ambigue"] > 0
        else:
            assert "position_ambigue" not in arb and "precision_coordonnees" not in res["resume"]
    assert (scores["historique"] != ref).sum() > 50
    d = scores["correction"] != ref
    assert d.sum() <= 2, "correction : scores des coordonnées exactes, bit pour bit, hors arbres de la bande d'incertitude"
    assert ambigus[d].all()
    r = client.post("/analyses", json=base | {"precision_coordonnees": 0.2})
    assert r.status_code == 400 and r.json()["detail"]["code"] == "PRECISION_INSUFFISANTE"


# ============================================================================================ 8. données marocaines réelles
@maroc
def test_preparation_paire_marocaine_sans_score():
    out = pt.preparer_paire(FBS_DRONE, FBS_MN6, roles=("R", "G", "B"), harmoniser=True)
    j = out["journal"]
    assert out["grille"].res == 0.5 and out["grille"].crs == "EPSG:26191"
    assert j["reechantillonnage"]["avant"]["methode"] == "agregation_exacte"
    assert j["reechantillonnage"]["apres"]["methode"] == "identite"                        # 0,504–0,506 m ≈ 0,5 m
    assert j["reechantillonnage"]["apres"]["realignement"].startswith("bilinéaire")      # mais grille non alignée
    assert j["reechantillonnage"]["avant"]["bandes"] == {"R": 3, "G": 2, "B": 1}
    assert out["avant"].shape == out["apres"].shape and 0.1 < out["masque"].mean() < 1
    assert j["inference"].startswith("aucune") and "harmonisation" in j and "recalage" in j
    assert np.nanmin(out["avant"]) > 1e-4, "aucune valeur de remplissage (1/65536) après agrégation"


@maroc
def test_incertitudes_capteurs_marocains_signalees():
    for f in (FBS_DRONE, STT_DRONE):
        p = ms.profiler(f)
        s = pt.selection_bandes(p, ("B", "G", "R", "RE", "NIR"))
        assert s.indices == (1, 2, 3, 4, 5) and s.source == "descriptions"
        assert any("anomalies spectrales" in r for r in s.remarques), "l'incertitude sur l'ordre des bandes doit être signalée"
        assert pt.decrire_radiometrie(p)["radiometrie"] == "reflectance_flottante"
        with pytest.raises(pt.PretraitementRefuse, match="sur-échantillonnage"):    # 2,2 cm → 1 cm : refusé
            pt.reechantillonner(f, p, pt.grille_alignee((0, 0, 1, 1), p.crs, 0.01))
