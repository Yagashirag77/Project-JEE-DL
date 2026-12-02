"""OLV-6 — Phase 2 : expériences de prétraitement (sorties dans outputs/architecture_multisource/phase2/).

  python scripts/experiences_phase2.py maroc        # OLEA-PRED Settat et Fkih Ben Salah : prétraitement SEUL, aucun modèle
  python scripts/experiences_phase2.py oqds         # OQDS : recalage, harmonisation, réalignement identité
  python scripts/experiences_phase2.py coordonnees  # coordonnées exactes vs arrondies, règle historique vs correction

Aucun entraînement. Les volets « maroc » et « oqds » ne chargent aucun modèle (vérifié et consigné). Le volet
« coordonnees » score des arbres OQDS (domaine d'entraînement) pour mesurer l'effet de l'arrondi.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import olv6_multisource as ms  # noqa: E402
import olv6_pretraitement as pt  # noqa: E402

OUT = ROOT / "outputs" / "architecture_multisource" / "phase2"
FIG = OUT / "figures"
RAW = ROOT / "data" / "raw" / "repository" / "raster_data"
SITES = {
    "settat": (ROOT / "donnees_maroc/extrait/satellite_drone/OLEA_PRED_scripts/rast/stt_drone_sr.tif",
               ROOT / "donnees_maroc/extrait/satellite_drone/OLEA_PRED_scripts/rast/stt_m6_sr.tif"),
    "fkih_ben_salah": (ROOT / "donnees_maroc/extrait/olea_pred/FBS images/fbs_drone_sr.tif",
                       ROOT / "donnees_maroc/extrait/olea_pred/FBS images/fbs_m6_sr.tif"),
}
CINQ = ("B", "G", "R", "RE", "NIR")


def _ecrire(nom, d):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / nom).write_text(json.dumps(d, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
                           encoding="utf-8")
    print(f"→ {OUT / nom}")


def _apercu(a):
    """Étirement 2–98 % par bande : AFFICHAGE SEULEMENT (jamais utilisé comme prétraitement)."""
    o = np.ones(a.shape[1:] + (3,))
    for k in range(3):
        lo, hi = np.nanpercentile(a[k], [2, 98])
        o[..., k] = np.clip((a[k] - lo) / (hi - lo + 1e-12), 0, 1)
    o[~np.isfinite(a).all(0)] = 1
    return o


def _echantillon_natif(path, cote=1024):
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as s:
        f = max(1, max(s.width, s.height) // cote)
        return s.read(out_shape=(s.count, s.height // f, s.width // f), resampling=Resampling.nearest).astype(np.float64)


# ============================================================================================ Maroc
def correlation_decalages(a, b, rayon=24, n_min=5000):
    """Corrélation normalisée entre a et b décalé, pour tous les décalages entiers |dy|, |dx| ≤ rayon (recherche
    exhaustive, insensible au piège de périodicité de la corrélation de phase)."""
    H, W = a.shape
    C = np.full((2 * rayon + 1, 2 * rayon + 1), np.nan)
    for dy in range(-rayon, rayon + 1):
        for dx in range(-rayon, rayon + 1):
            A = a[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            B = b[max(0, -dy):H + min(0, -dy), max(0, -dx):W + min(0, -dx)]
            ok = np.isfinite(A) & np.isfinite(B)
            if ok.sum() < n_min:
                continue
            x = A[ok] - A[ok].mean(); y = B[ok] - B[ok].mean()
            C[dy + rayon, dx + rayon] = (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())
    iy, ix = np.unravel_index(np.nanargmax(C), C.shape)
    return {"meilleur_decalage_px": [int(iy - rayon), int(ix - rayon)], "ncc_max": round(float(C[iy, ix]), 3),
            "ncc_decalage_nul": round(float(C[rayon, rayon]), 3), "rayon_px": rayon,
            "au_bord_de_la_recherche": bool(abs(iy - rayon) == rayon or abs(ix - rayon) == rayon)}


def spectres_classes(D, roles=CINQ):
    """Spectres moyens (5 bandes) de classes définies SANS supposer quelle bande est le proche infrarouge :
    pixels les plus clairs et les plus sombres dans le visible (B, G, R)."""
    ok = np.isfinite(D).all(0)
    vis = D[:3].mean(0)
    hi, lo = np.nanpercentile(vis[ok], [85, 15])
    out = {}
    for nom, m in (("visible_clair_15pct", ok & (vis >= hi)), ("visible_sombre_15pct", ok & (vis <= lo))):
        out[nom] = {r: round(float(D[k][m].mean()), 4) for k, r in enumerate(roles)}
    if len(roles) < 5:
        return out
    # hypothèses d'ordre : NDVI avec la bande étiquetée NIR (5) ou avec la bande étiquetée RE (4)
    for nom, k in (("ndvi_bande5_NIR_etiquetee", 4), ("ndvi_bande4_RE_etiquetee", 3)):
        nd = (D[k] - D[2]) / (D[k] + D[2])
        out[nom] = {"sur_visible_clair": round(float(np.nanmedian(nd[ok & (vis >= hi)])), 3),
                    "sur_visible_sombre": round(float(np.nanmedian(nd[ok & (vis <= lo)])), 3)}
    return out


def _comparer_agregations(fd, pdr, g, exact):
    """Bande R : agrégation exacte (après) vs méthodes GDAL naïves (avant) et implémentation de la phase 1."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    p1, _ = ms.agreger_moyenne(fd, pdr, g.transform, g.width, g.height)
    with rasterio.open(fd) as s:
        def gdal(rs):
            with WarpedVRT(s, crs=g.crs, transform=g.transform, width=g.width, height=g.height, resampling=rs,
                           src_nodata=np.nan, nodata=np.nan, dtype="float32") as v:
                return v.read(3)
        naif_moy, naif_ppv = gdal(Resampling.average), gdal(Resampling.nearest)
    ok = np.isfinite(exact)

    def ecart(x):
        m = ok & np.isfinite(x)
        rel = np.abs(x[m] - exact[m]) / np.maximum(np.abs(exact[m]), 1e-6)
        return {"pixels_compares": int(m.sum()), "ecart_relatif_median": round(float(np.median(rel)), 5),
                "pixels_ecart_relatif_sup_5pct": int((rel > 0.05).sum()), "part_sup_5pct": round(float((rel > 0.05).mean()), 4),
                "pixels_valides_exact_mais_nan_ici": int((ok & ~np.isfinite(x)).sum()),
                "pixels_nan_exact_mais_valeur_ici": int((~ok & np.isfinite(x)).sum())}
    return {"phase1_agreger_moyenne_identique": bool(np.array_equal(np.nan_to_num(p1[0], nan=-1), np.nan_to_num(exact, nan=-1))),
            "gdal_average_sans_masquage_du_remplissage": ecart(naif_moy), "gdal_plus_proche_voisin": ecart(naif_ppv),
            "lecture": "écart relatif au résultat exact ; avant = rééchantillonnage GDAL naïf, après = agrégation exacte"}


def maroc():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    R = {"avertissement": "Prétraitement seul. Aucun modèle chargé, aucun score, aucune validation marocaine.", "sites": {}}
    fig, ax = plt.subplots(len(SITES), 2, figsize=(11, 5.2 * len(SITES)))
    for i, (site, (fd, fm)) in enumerate(SITES.items()):
        t0 = time.time()
        pdr, pm6 = ms.profiler(fd), ms.profiler(fm)
        S = {"fichiers": [str(fd.relative_to(ROOT)), str(fm.relative_to(ROOT))]}
        cles = ("roles_bandes", "source_roles", "dtype", "radiometrie", "nodata", "crs", "resolution_native_m", "part_invalide",
                "fond_valeur", "date_acquisition", "capteur", "type_retenu", "plausibilite_spectrale", "avertissements")
        S["profils"] = {"drone": {k: getattr(pdr, k) for k in cles}, "mn6": {k: getattr(pm6, k) for k in cles}}
        S["route_paire_drone_mn6"] = {k: v for k, v in ms.evaluer([pdr, pm6]).items() if k in ("route", "codes", "motifs")}
        # 1-2. bandes et radiométrie
        S["selection_rgb"] = {n: vars(pt.selection_bandes(p)) for n, p in (("drone", pdr), ("mn6", pm6))}
        S["radiometrie"] = {"drone": pt.decrire_radiometrie(pdr), "mn6": pt.decrire_radiometrie(pm6)}
        # 3. masquage sur échantillon natif
        for n, f, p in (("drone", fd, pdr), ("mn6", fm, pm6)):
            e = _echantillon_natif(f)
            S.setdefault("masquage_natif", {})[n] = {"remplissage_candidats": pt.detecter_remplissage(e)[:3],
                                                    "causes": pt.masque_validite(e, None, p.fond_valeur)[1]}
        # 4. grilles et rééchantillonnage
        g = pt.grille_commune(fd, fm, res=0.5)
        S["grille_commune"] = {"crs": g.crs, "taille": [g.height, g.width], "bounds": [round(v, 2) for v in g.bounds]}
        S["plans"] = {"drone": pt.plan_reechantillonnage(pdr.resolution_native_m), "mn6": pt.plan_reechantillonnage(pm6.resolution_native_m)}
        cache = OUT / "cache" / f"{site}_grilles.npz"
        etapes = {}
        if cache.exists():           # tableaux à 0,5 m et comparaison d'agrégation déjà calculés (calcul long sur Settat)
            z = np.load(cache, allow_pickle=False)
            D5, M4 = z["D5"], z["M4"]
            jd, jm, comp = (json.loads(str(z[k])) for k in ("jd", "jm", "comp"))
            etapes["cache"] = str(cache.relative_to(ROOT))
        else:
            t = time.time()
            D5, jd = pt.reechantillonner(fd, pdr, g, CINQ)
            etapes["agregation_drone_s"] = round(time.time() - t, 1)
            t = time.time()
            M4, jm = pt.reechantillonner(fm, pm6, g, ("B", "G", "R", "NIR"))
            etapes["reechantillonnage_mn6_s"] = round(time.time() - t, 1)
            t = time.time()
            comp = _comparer_agregations(fd, pdr, g, D5[2])
            etapes["comparaison_agregation_s"] = round(time.time() - t, 1)
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, D5=D5, M4=M4, jd=json.dumps(jd, default=str), jm=json.dumps(jm, default=str),
                                comp=json.dumps(comp))
        S["journal_reechantillonnage"] = {"drone": jd, "mn6": jm}
        S["comparaison_agregation_bande_R"] = comp
        t = time.time()
        # 5. recalage drone agrégé vs MN6 (même grille)
        nd_d = (D5[4] - D5[2]) / (D5[4] + D5[2]); nd_m = (M4[3] - M4[2]) / (M4[3] + M4[2])
        S["recalage_drone_vs_mn6"] = {
            "correlation_phase_R_64px": pt.verifier_recalage(D5[2], M4[2], 0.5, fenetre=64),
            "correlation_phase_R_128px": pt.verifier_recalage(D5[2], M4[2], 0.5, fenetre=128),
            "recherche_exhaustive_ndvi": correlation_decalages(nd_d, nd_m),
            "correlation_R_par_echelle": {f"{k * 0.5:g}_m": round(float(np.corrcoef(*[x[np.isfinite(a) & np.isfinite(b)] for x in (a, b)])[0, 1]), 3)
                                          for k in (1, 4, 20)
                                          for a, b in [(pt.moyenne_par_blocs(D5[[2]], k)[0], pt.moyenne_par_blocs(M4[[2]], k)[0])]}}
        # 6. ordre des bandes : confrontation à MN6 (pixel et blocs de 10 m) et spectres de classes
        S["ordre_bandes"] = {"vs_mn6_pixel": pt.verifier_ordre_bandes(D5, CINQ, M4, ("B", "G", "R", "NIR")),
                             "vs_mn6_blocs_10m": pt.verifier_ordre_bandes(D5, CINQ, M4, ("B", "G", "R", "NIR"), echelle_blocs=20),
                             "spectres_drone": spectres_classes(D5),
                             "spectres_mn6": spectres_classes(M4, ("B", "G", "R", "NIR"))}
        etapes["recalage_ordre_bandes_s"] = round(time.time() - t, 1)
        S["minutage"] = etapes
        # 7. harmonisation drone -> MN6 (diagnostic)
        try:
            _, rh = pt.harmoniser_radiometrie(M4, D5[[0, 1, 2, 4]])
            S["harmonisation_drone_vers_mn6"] = rh
        except pt.PretraitementRefuse as e:
            S["harmonisation_drone_vers_mn6"] = {"refus": str(e)}
        S["duree_s"] = round(time.time() - t0, 1)
        R["sites"][site] = S
        ax[i, 0].imshow(_apercu(D5[[2, 1, 0]])); ax[i, 0].set_title(f"{site} : drone agrégé exactement à 0,5 m (R,G,B)")
        ax[i, 1].imshow(_apercu(M4[[2, 1, 0]])); ax[i, 1].set_title(f"{site} : Mohammed VI rééchantillonné (R,G,B)")
        for a in ax[i]:
            a.set_xticks([]); a.set_yticks([])
        print(site, S["duree_s"], "s", flush=True)
    fig.suptitle("Grilles communes à 0,5 m (étirement 2–98 % pour l'affichage seulement ; blanc = sans donnée)")
    plt.tight_layout(); plt.savefig(FIG / "maroc_grilles_communes.png", dpi=90); plt.close()
    R["modele_charge"] = any(m in sys.modules for m in ("onnxruntime", "torch"))
    _ecrire("maroc_pretraitement.json", R)


# ============================================================================================ OQDS
def oqds():
    import rasterio
    from rasterio.windows import Window
    p19, p21 = ms.profiler(RAW / "2019_WV2_RGB.tif"), ms.profiler(RAW / "2021_WV2_RGB.tif")
    with rasterio.open(RAW / "2019_WV2_RGB.tif") as s:
        w = Window(s.width // 2 - 1024, s.height // 2 - 1024, 2048, 2048)
        a19 = s.read(window=w).astype(np.float32); tw = s.window_transform(w)
    with rasterio.open(RAW / "2021_WV2_RGB.tif") as s:
        a21 = s.read(window=w).astype(np.float32)
    lum = lambda a: 0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2]  # noqa: E731

    def lum_masquee(a):   # fond hors parcelles (0 sur toutes les bandes) -> NaN : il ancrerait la corrélation à 0
        L = lum(a)
        L[(a == 0).all(0)] = np.nan
        return L
    R = {"extrait": {"fenetre": [int(w.row_off), int(w.col_off), 2048, 2048],
                     "part_fond_hors_parcelles": round(float((a19 == 0).all(0).mean()), 3)}}
    R["recalage_2019_2021_tuiles"] = {f: pt.verifier_recalage(lum_masquee(a19), lum_masquee(a21), 0.5, fenetre=f) for f in (64, 128)}
    R["decalage_systematique_apparent"] = _decalage_oqds(lum, lum_masquee)
    sh = np.roll(a21, (3, -2), axis=(1, 2))
    R["recalage_2021_decale_3_-2"] = pt.verifier_recalage(lum(a21), lum(sh), 0.5, fenetre=64)
    # identité : réalignement d'un extrait sur la grille OQDS = copie exacte
    g = pt.Grille("EPSG:32633", tw, 2048, 2048)
    ident, j = pt.reechantillonner(RAW / "2019_WV2_RGB.tif", p19, g)
    R["identite_grille_oqds"] = {"journal": j, "egal_bit_pour_bit_a_la_lecture_directe": bool(np.array_equal(ident, a19))}
    # harmonisation réelle 2019 -> 2021 (diagnostic, jamais appliquée au Siamese v2)
    try:
        R["harmonisation_2019_vers_2021"] = pt.harmoniser_radiometrie(a21, a19)[1]
    except pt.PretraitementRefuse as e:
        R["harmonisation_2019_vers_2021"] = {"refus": str(e)}
    # synthétique : écart radiométrique global + changement local connu
    cible = 1.15 * a19 + 8.0
    r0, c0 = 900, 900
    sol = np.nanmedian(a19.reshape(3, -1)[:, lum(a19).ravel() > np.percentile(lum(a19), 90)], 1)
    cible[:, r0:r0 + 120, c0:c0 + 120] = (1.15 * sol + 8.0)[:, None, None]   # « arbres disparus » : remplacés par du sol
    h, rs = pt.harmoniser_radiometrie(a19, cible)
    patch = (slice(None), slice(r0, r0 + 120), slice(c0, c0 + 120))
    R["harmonisation_synthetique"] = {
        "verite": {"gain": 1.0 / 1.15, "offset": -8.0 / 1.15}, "rapport": rs,
        "changement_moyen_zone_avant": round(float(np.abs(cible[patch] - a19[patch]).mean()), 3),
        "changement_moyen_zone_apres": round(float(np.abs(h[patch] - a19[patch]).mean()), 3),
        "ecart_moyen_hors_zone_apres": round(float(np.abs(h - a19)[:, _hors(a19.shape, patch)].mean()), 3),
        "comparaison_egalisation_histogramme": _egalisation_histogramme(a19, cible, patch)}
    R["modele_charge"] = any(m in sys.modules for m in ("onnxruntime", "torch"))
    _ecrire("oqds_pretraitement.json", R)


EXTRAITS_OQDS = [(4532, 11412), (2506, 12277), (4875, 8228), (2356, 13434), (5448, 7961), (4946, 8015)]


def _decalage_oqds(lum, lum_masquee):
    """Recherche exhaustive (±16 px) du décalage 2019 -> 2021 sur 6 extraits de 512 px (>= 80 % de parcelles, tirés au
    hasard, graine 0), sur la luminance et sur les gradients, fond masqué ; et sans masquage pour montrer l'ancrage."""
    import rasterio
    from rasterio.windows import Window
    from scipy import ndimage

    def grad(a):
        m = ~(a == 0).all(0)
        L = lum(a)
        L = np.where(m, L, L[m].mean())
        g = ndimage.gaussian_filter(np.hypot(ndimage.sobel(L, 0), ndimage.sobel(L, 1)), 1.5)
        g[~ndimage.binary_erosion(m, iterations=3)] = np.nan
        return g
    out = []
    with rasterio.open(RAW / "2019_WV2_RGB.tif") as s19, rasterio.open(RAW / "2021_WV2_RGB.tif") as s21:
        for r, c in EXTRAITS_OQDS:
            w = Window(c, r, 512, 512)
            a = s19.read(window=w).astype(np.float32)
            b = s21.read(window=w).astype(np.float32)
            out.append({"extrait_ligne_colonne": [r, c],
                        "luminance_fond_masque": correlation_decalages(lum_masquee(a), lum_masquee(b), 16, 20000),
                        "gradients_fond_masque": correlation_decalages(grad(a), grad(b), 16, 20000),
                        "luminance_fond_non_masque": correlation_decalages(lum(a), lum(b), 16, 20000)})
    return {"extraits": out, "figure": "figures/oqds_decalage_2019_2021.png",
            "lecture": "indice, non établi : à confirmer par points d'appui stables (bâtiments, routes) ; le contenu des vergers "
                       "change fortement entre 2019 et 2021"}


def _egalisation_histogramme(ref, cible, patch):
    """Contre-exemple documenté : l'égalisation d'histogramme (exclue) répartit le changement local sur toute l'image."""
    out = np.empty_like(cible)
    for k in range(ref.shape[0]):
        rv = np.sort(ref[k].ravel()); o = np.argsort(cible[k].ravel(), kind="stable")
        x = np.empty(rv.size, np.float32); x[o] = rv; out[k] = x.reshape(cible[k].shape)
    return {"changement_moyen_zone_apres": round(float(np.abs(out[patch] - ref[patch]).mean()), 3),
            "ecart_moyen_hors_zone_apres": round(float(np.abs(out - ref)[:, _hors(ref.shape, patch)].mean()), 3)}


def _hors(shape, patch):
    m = np.ones(shape[1:], bool); m[patch[1], patch[2]] = False
    return m


# ============================================================================================ coordonnées
def coordonnees():
    import geopandas as gpd
    import pandas as pd
    import rasterio
    import olv6_coordonnees as co
    import olv6_inference as core
    tmp = OUT / "_coordonnees_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(ROOT / "data/processed/oqds_features_splits.csv", usecols=["tree_id", "x", "y", "split"])
    t = f[f.split == "test"].reset_index(drop=True)
    with rasterio.open(RAW / "2019_WV2_RGB.tif") as s:
        cols, rows = ~s.transform * (t.x.to_numpy(), t.y.to_numpy())
    dist = np.minimum(np.abs(cols - np.round(cols)), np.abs(rows - np.round(rows)))
    R = {"arbres_test": len(t), "distance_au_bord_px": {
        "part_lt_1e-6": round(float((dist < 1e-6).mean()), 4), "part_lt_0.01": round(float((dist < 0.01).mean()), 4),
        "part_lt_0.05": round(float((dist < 0.05).mean()), 4), "mediane_hors_bord": round(float(np.median(dist[dist >= 0.01])), 3)
        if (dist >= 0.01).any() else None}}
    exact = tmp / "exact_utm.geojson"
    gpd.GeoDataFrame({"tree_id": t.tree_id}, geometry=gpd.points_from_xy(t.x, t.y), crs=32633).to_file(exact)
    ll = gpd.GeoSeries(gpd.points_from_xy(t.x, t.y), crs=32633).to_crs(4326)
    variantes = {}
    for d in (9, 8, 7, 6):
        p = tmp / f"wgs84_{d}dec.geojson"
        feats = ",".join(f'{{"type":"Feature","properties":{{"tree_id":{int(i)}}},"geometry":{{"type":"Point","coordinates":[{x:.{d}f},{y:.{d}f}]}}}}'
                         for i, x, y in zip(t.tree_id, ll.x, ll.y))
        p.write_text('{"type":"FeatureCollection","features":[' + feats + "]}", encoding="utf-8")
        variantes[f"wgs84_{d}_decimales"] = p
    p = tmp / "utm_cm.csv"
    pd.DataFrame({"tree_id": t.tree_id, "x": t.x.round(2).map(lambda v: f"{v:.2f}"), "y": t.y.round(2).map(lambda v: f"{v:.2f}")}).to_csv(p, index=False)
    variantes["utm_arrondi_cm"] = p
    m = core.charger_modele(8)
    ref19, ref21 = RAW / "2019_WV2_RGB.tif", RAW / "2021_WV2_RGB.tif"
    t0 = time.time()
    base, _ = core.analyser(m, ref19, ref21, exact)
    base = base.set_index("tree_id")
    step1 = pd.read_csv(ROOT / "outputs/runs/improved_v1/results/test_predictions.csv").set_index("tree_id").loc[base.index, "score_ensemble"]
    R["exact_vs_etape1"] = {"arbres": len(base), "ecart_max": float(np.abs(base.score.to_numpy() - step1.to_numpy()).max()),
                            "duree_s": round(time.time() - t0, 1)}
    R["variantes"] = {}
    for nom, p in variantes.items():
        crs = "EPSG:32633" if p.suffix == ".csv" else None
        info = co.precision_depuis_fichier(p, None)
        V = {"decimales": info["decimales"]["min"], "quantum_m": round(info["quantum_m"], 6)}
        for regle in ("historique", "correction"):
            if regle == "historique":
                tol = None
            else:
                try:
                    tol = co.tolerance_bord(info["quantum_m"], 0.5)
                except co.PrecisionInsuffisante as e:
                    V[regle] = {"refus": str(e)}
                    continue
            tr, rs = core.analyser(m, ref19, ref21, p, crs, tolerance_bord_px=tol)
            tr = tr.set_index("tree_id").loc[base.index]
            d = np.abs(tr.score.to_numpy() - base.score.to_numpy())
            V[regle] = {"tolerance_bord_px": tol if tol is not None else co.TOL_BORD_HISTORIQUE,
                        "pixels_differents": int(((tr.row != base.row) | (tr["col"] != base["col"])).sum()),
                        "scores_differents_1e-5": int((d > 1e-5).sum()), "ecart_max": round(float(d.max()), 5),
                        "decisions_hors_G4_differentes": int((tr.decision_hors_G4 != base.decision_hors_G4).sum()),
                        "positions_ambigues": int(tr.position_ambigue.sum()) if "position_ambigue" in tr else None}
            print(nom, regle, V[regle], flush=True)
        R["variantes"][nom] = V
    for fch in tmp.iterdir():
        fch.unlink()
    tmp.rmdir()
    _ecrire("coordonnees_precision.json", R)


if __name__ == "__main__":
    {"maroc": maroc, "oqds": oqds, "coordonnees": coordonnees}[sys.argv[1]]()
