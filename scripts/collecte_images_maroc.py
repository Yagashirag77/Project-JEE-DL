"""Collecte réelle de métadonnées d'images (satellite / aérien / drone) sur les vergers OLEA-PRED de Settat et Fkih Ben Salah.

But : trouver des images multi-dates (2019-2026), idéalement RGB à 0,3-0,7 m de résolution NATIVE, pour une future
validation externe du Siamese CNN v2. AUCUNE inférence, aucun modèle touché.

Sources interrogées (API publiques documentées, sans authentification ; aucun contournement) :
  1. OpenAerialMap, API historique      https://api.openaerialmap.org/meta
  2. HOT Open Imagery STAC              https://api.imagery.hotosm.org/stac   (openaerialmap, maxar-opendata, vantor-opendata, noaa)
  3. Maxar Open Data, catalogue statique https://maxar-opendata.s3.amazonaws.com/events/catalog.json  (événements « Morocco »)
  4. Microsoft Planetary Computer STAC  https://planetarycomputer.microsoft.com/api/stac/v1  (toutes les collections)
  5. Copernicus Data Space STAC         https://stac.dataspace.copernicus.eu/v1  (dont Copernicus Contributing Missions)
  6. Esri World Imagery Wayback         métadonnées publiques de chaque version (date, capteur, résolution source)
  7. OSM Editor Layer Index             https://osmlab.github.io/editor-layer-index/imagery.geojson

Emprises : polygones exacts des vergers (outputs/validation_maroc/inventaire_geographique.gpkg, couche « vergers »,
EPSG:26191), utilisés tels quels (intersects) et pour calculer la part du verger couverte par chaque image.

Téléchargements : uniquement des métadonnées (JSON) et, si la licence est ouverte, de petites prévisualisations
(< 2 Mo), dans donnees_maroc/collecte/. Aucune image pleine résolution n'est téléchargée.

Sorties : outputs/validation_maroc/resultats_scraping.csv, journal_requetes_scraping.csv, collecte_resume.json
Usage : .venv/Scripts/python scripts/collecte_images_maroc.py
"""
from __future__ import annotations

import csv
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import requests
from requests.adapters import HTTPAdapter
from shapely import wkt
from shapely.geometry import Polygon, box, mapping, shape
from shapely.ops import unary_union
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "outputs" / "validation_maroc" / "inventaire_geographique.gpkg"
OUT = ROOT / "outputs" / "validation_maroc"
COL = ROOT / "donnees_maroc" / "collecte"
DEBUT, FIN = "2019-01-01T00:00:00Z", "2026-12-31T23:59:59Z"
UA = "OliveSmart-OLV6-collecte/1.0 (recherche academique ; metadonnees uniquement)"
PAUSE = 0.25            # politesse entre deux requêtes
RES_CIBLE = (0.3, 0.7)  # résolution native recherchée (m)
RES_MAX_COMPATIBLE = 1.0

JOURNAL: list[dict] = []
RESULTATS: list[dict] = []


# ----------------------------------------------------------------------------------------------- réseau
def session() -> requests.Session:
    s = requests.Session()
    r = Retry(total=4, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504),
              allowed_methods=("GET", "POST", "HEAD"), respect_retry_after_header=True, raise_on_status=False)
    s.mount("https://", HTTPAdapter(max_retries=r))
    s.headers["User-Agent"] = UA
    return s


S = session()


def appel(source, methode, url, params=None, corps=None, timeout=90, journaliser=True):
    """Requête journalisée. Renvoie (json|None, statut_http). Ne lève jamais : les erreurs sont journalisées."""
    t0 = time.time()
    ligne = {"horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source, "methode": methode,
             "url": url, "parametres": json.dumps(params or corps or {}, ensure_ascii=False)[:600],
             "statut_http": None, "n_resultats": None, "duree_s": None, "erreur": ""}
    data = None
    try:
        r = S.request(methode, url, params=params, json=corps, timeout=timeout)
        ligne["statut_http"] = r.status_code
        if r.ok:
            data = r.json() if "json" in r.headers.get("Content-Type", "") or r.text[:1] in "{[" else None
        else:
            ligne["erreur"] = r.text[:300].replace("\n", " ")
    except (requests.RequestException, ValueError) as e:
        ligne["erreur"] = f"{type(e).__name__}: {e}"[:300]
    ligne["duree_s"] = round(time.time() - t0, 2)
    if isinstance(data, dict):
        for k in ("features", "results", "collections"):
            if isinstance(data.get(k), list):
                ligne["n_resultats"] = len(data[k]); break
    if journaliser:
        JOURNAL.append(ligne)
    time.sleep(PAUSE)
    return data, ligne["statut_http"]


def sauver(chemin: Path, data):
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


# ----------------------------------------------------------------------------------------------- géométrie
def charger_sites():
    v = gpd.read_file(GPKG, layer="vergers")
    sites = {}
    for _, r in v.iterrows():
        g26191 = r.geometry
        g4326 = gpd.GeoSeries([g26191], crs=v.crs).to_crs(4326).iloc[0]
        sites[r["site"]] = {"nom": r["nom"], "poly_m": g26191, "poly_ll": g4326, "bbox": list(g4326.bounds),
                            "surface_ha": float(r["surface_ha"]), "crs_source": str(v.crs)}
    return sites


def couverture(site, geom_ll) -> float | None:
    """Part (0-1) du verger couverte par une emprise donnée en WGS84."""
    if geom_ll is None or geom_ll.is_empty:
        return None
    g = gpd.GeoSeries([geom_ll], crs=4326).to_crs(26191).iloc[0]      # même CRS que les polygones de vergers (EPSG:26191)
    return round(site["poly_m"].intersection(g.buffer(0)).area / site["poly_m"].area, 3)


def esri_vers_shapely(geom):
    """Anneaux Esri (horaire = extérieur, antihoraire = trou) → (Multi)Polygon."""
    ext, trous = [], []
    for ring in geom.get("rings", []):
        p = Polygon(ring)
        (trous if p.exterior.is_ccw else ext).append(p)
    if not ext:
        return None
    g = unary_union(ext)
    for t in trous:
        g = g.difference(t)
    return g


def ajouter(site, **k):
    base = {"site": site, "source": "", "collection": "", "identifiant": "", "date_acquisition": "", "annee": "",
            "fournisseur": "", "capteur_plateforme": "", "resolution_m": "", "type_resolution": "", "crs": "",
            "couverture_verger": "", "bandes": "", "licence": "", "lien_officiel": "", "statut": "",
            "comparable_olea_pred_2023": "", "nb_items": "", "remarque": ""}
    base.update(k)
    if base["date_acquisition"] and not base["annee"]:
        base["annee"] = str(base["date_acquisition"])[:4]
    RESULTATS.append(base)


def statut_ouvert(gsd, cov):
    """Statut d'une image sous licence ouverte : téléchargeable seulement si elle couvre le verger ET a une résolution utile."""
    if not cov:
        return "incompatible (hors verger)"
    try:
        g = float(gsd)
    except (TypeError, ValueError):
        return "à vérifier (résolution non renseignée)"
    if g > RES_MAX_COMPATIBLE:
        return f"incompatible (résolution {g:.0f} m)"
    return "téléchargeable"


def comparabilite(res, cov, date):
    """Comparable aux données OLEA-PRED 2023 (orthomosaïques drone, automne 2023) ?"""
    try:
        res = float(res)
    except (TypeError, ValueError):
        return "non (résolution inconnue)"
    if res > RES_MAX_COMPATIBLE:
        return "non (résolution > 1 m)"
    if cov in ("", None) or float(cov) < 0.95:
        return "non (verger couvert < 95 %)"
    an = int(str(date)[:4]) if date else None
    if an is None:
        return "à vérifier (date inconnue)"
    if an == 2023:
        return "même année que OLEA-PRED (référence croisée capteur, pas de paire temporelle)"
    return f"oui comme date {'T0' if an < 2023 else 'T1'} ({an}) face au drone 2023 — mais changement de capteur"


# ----------------------------------------------------------------------------------------------- 1. OpenAerialMap
def source_oam(sites):
    for k, s in sites.items():
        page, tous = 1, []
        while page <= 10:
            d, st = appel("OpenAerialMap API", "GET", "https://api.openaerialmap.org/meta",
                          params={"bbox": ",".join(f"{b:.6f}" for b in s["bbox"]), "acquisition_from": DEBUT[:10],
                                  "acquisition_to": FIN[:10], "limit": 100, "page": page})
            if not d or not d.get("results"):
                break
            tous += d["results"]
            if len(tous) >= d.get("meta", {}).get("found", 0):
                break
            page += 1
        sauver(COL / "openaerialmap" / f"{k}_meta.json", tous)
        for it in tous:
            fp = shape(it["geojson"]) if it.get("geojson") else (wkt.loads(it["footprint"]) if it.get("footprint") else None)
            cov = couverture(s, fp)
            pr = it.get("properties", {})
            ajouter(k, source="OpenAerialMap API", collection="openaerialmap", identifiant=it.get("_id"),
                    date_acquisition=str(it.get("acquisition_start", ""))[:10], fournisseur=it.get("provider", ""),
                    capteur_plateforme=f"{it.get('platform', '')} {it.get('properties', {}).get('sensor', '')}".strip(),
                    resolution_m=it.get("gsd", ""), type_resolution="déclarée par le contributeur (GSD du fichier)",
                    crs=it.get("projection", "")[:60], couverture_verger=cov, bandes="RGB (orthophoto OAM)",
                    licence=pr.get("license", "CC-BY 4.0"), lien_officiel=it.get("uuid", ""),
                    statut=statut_ouvert(it.get("gsd"), cov),
                    comparable_olea_pred_2023=comparabilite(it.get("gsd"), cov, it.get("acquisition_start")))


# ----------------------------------------------------------------------------------------------- 2. HOT STAC
def source_hot_stac(sites):
    base = "https://api.imagery.hotosm.org/stac"
    cols, _ = appel("HOT Open Imagery STAC", "GET", f"{base}/collections")
    ids = [c["id"] for c in (cols or {}).get("collections", []) if c["id"] != "cop-dem-glo-30"]
    sauver(COL / "hot_stac" / "collections.json", cols)
    for k, s in sites.items():
        corps = {"collections": ids, "intersects": mapping(s["poly_ll"]), "datetime": f"{DEBUT}/{FIN}", "limit": 100}
        items, n = [], 0
        while corps and n < 20:
            d, st = appel("HOT Open Imagery STAC", "POST", f"{base}/search", corps=corps)
            if not d:
                break
            items += d.get("features", [])
            nxt = next((l for l in d.get("links", []) if l.get("rel") == "next"), None)
            corps = nxt.get("body") if nxt and d.get("features") else None
            n += 1
        sauver(COL / "hot_stac" / f"{k}_items.json", items)
        for it in items:
            p = it.get("properties", {})
            cov = couverture(s, shape(it["geometry"]) if it.get("geometry") else None)
            gsd = p.get("gsd", "")
            lic = p.get("license") or it.get("license") or ""
            ajouter(k, source="HOT Open Imagery STAC", collection=it.get("collection"), identifiant=it.get("id"),
                    date_acquisition=str(p.get("datetime") or p.get("start_datetime") or "")[:10],
                    fournisseur=p.get("providers", [{}])[0].get("name", "") if p.get("providers") else p.get("provider", ""),
                    capteur_plateforme=f"{p.get('platform', '')} {p.get('instruments', '')}".strip(),
                    resolution_m=gsd, type_resolution="métadonnée STAC « gsd »", crs=p.get("proj:epsg", ""),
                    couverture_verger=cov, bandes=",".join(it.get("assets", {}).keys())[:80], licence=lic,
                    lien_officiel=next((l["href"] for l in it.get("links", []) if l.get("rel") == "self"), ""),
                    statut=statut_ouvert(gsd, cov),
                    comparable_olea_pred_2023=comparabilite(gsd, cov, p.get("datetime")))
        if not items:
            ajouter(k, source="HOT Open Imagery STAC", collection=",".join(ids), statut="aucune image",
                    remarque="Recherche « intersects » sur le polygone du verger, 2019-2026 : 0 résultat.")


# ----------------------------------------------------------------------------------------------- 3. Maxar Open Data (statique)
def source_maxar(sites):
    racine = "https://maxar-opendata.s3.amazonaws.com/events/"
    cat, _ = appel("Maxar Open Data (catalogue statique)", "GET", racine + "catalog.json")
    evts = [l["href"] for l in (cat or {}).get("links", []) if l.get("rel") == "child" and "morocco" in l["href"].lower()]
    for href in evts:
        url = racine + href.lstrip("./")
        c, _ = appel("Maxar Open Data (catalogue statique)", "GET", url)
        if not c:
            continue
        sauver(COL / "maxar_opendata" / f"{c['id']}_collection.json", c)
        bbs = c["extent"]["spatial"]["bbox"]
        t = c["extent"]["temporal"]["interval"][0]
        for k, s in sites.items():
            touche = [b for b in bbs[1:] if box(*b).intersects(s["poly_ll"])]
            ajouter(k, source="Maxar Open Data (catalogue statique)", collection=c["id"], identifiant=c["id"],
                    date_acquisition=f"{t[0][:10]} → {t[1][:10]}", fournisseur="Maxar / Vantor", capteur_plateforme="WorldView / GeoEye",
                    resolution_m="0.3-0.5", type_resolution="produits ARD Maxar (natif 0,3-0,5 m)", licence=c.get("license", ""),
                    lien_officiel=url, nb_items=len(bbs) - 1,
                    couverture_verger=0.0 if not touche else "à détailler",
                    statut="incompatible (hors verger)" if not touche else "à vérifier",
                    remarque=(f"Aucune des {len(bbs) - 1} emprises d'acquisition de l'événement n'intersecte le verger."
                              if not touche else f"{len(touche)} emprise(s) intersectent le verger."))


# ----------------------------------------------------------------------------------------------- 4. Planetary Computer
def source_planetary(sites):
    base = "https://planetarycomputer.microsoft.com/api/stac/v1"
    cols, _ = appel("Microsoft Planetary Computer STAC", "GET", f"{base}/collections")
    meta = {c["id"]: c for c in (cols or {}).get("collections", [])}
    sauver(COL / "planetary_computer" / "collections_ids.json", sorted(meta))
    ids = sorted(meta)
    for k, s in sites.items():
        par_col: dict[str, list] = {}
        for cid in ids:   # une collection par requête : l'API refuse les recherches multi-collections hétérogènes
            corps = {"collections": [cid], "intersects": mapping(s["poly_ll"]), "datetime": f"{DEBUT}/{FIN}", "limit": 1000,
                     "fields": {"include": ["id", "collection", "properties.datetime", "properties.gsd", "properties.platform",
                                            "properties.eo:cloud_cover"], "exclude": ["assets", "links", "geometry"]}}
            pages = 0
            while corps and pages < 5:
                d, st = appel("Microsoft Planetary Computer STAC", "POST", f"{base}/search", corps=corps)
                if not d:
                    break
                for it in d.get("features", []):
                    par_col.setdefault(it["collection"], []).append(it)
                nxt = next((l for l in d.get("links", []) if l.get("rel") == "next"), None)
                corps = nxt.get("body") if nxt and d.get("features") else None
                pages += 1
        sauver(COL / "planetary_computer" / f"{k}_items.json", par_col)
        for cid, its in sorted(par_col.items()):
            c = meta.get(cid, {})
            summ = c.get("summaries", {})
            gsd = summ.get("gsd") or [it.get("properties", {}).get("gsd") for it in its if it.get("properties", {}).get("gsd")][:1]
            gsd_txt = ",".join(str(g) for g in (gsd if isinstance(gsd, list) else [gsd])) if gsd else ""
            dates = sorted(str(it.get("properties", {}).get("datetime") or "")[:10] for it in its)
            try:
                gmin = min(float(g) for g in (gsd if isinstance(gsd, list) else [gsd]))
            except (TypeError, ValueError):
                gmin = None
            ajouter(k, source="Microsoft Planetary Computer STAC", collection=cid, identifiant=f"{len(its)} items",
                    date_acquisition=f"{dates[0]} → {dates[-1]}" if dates else "", annee=f"{dates[0][:4]}-{dates[-1][:4]}" if dates else "",
                    fournisseur=", ".join(p.get("name", "") for p in c.get("providers", [])[:2]),
                    capteur_plateforme=",".join(sorted({str(it.get('properties', {}).get('platform', '')) for it in its}))[:60],
                    resolution_m=gsd_txt, type_resolution="métadonnée STAC « gsd » (native du capteur)" if gsd_txt else "non renseignée",
                    licence=c.get("license", ""), lien_officiel=f"https://planetarycomputer.microsoft.com/dataset/{cid}",
                    nb_items=len(its), couverture_verger="",
                    statut=("incompatible (résolution > 1 m ou produit non image)" if gmin is None or gmin > RES_MAX_COMPATIBLE else "à vérifier"),
                    comparable_olea_pred_2023=("non (résolution > 1 m ou produit dérivé)" if gmin is None or gmin > RES_MAX_COMPATIBLE else "à vérifier"),
                    remarque=c.get("title", "")[:80])


# ----------------------------------------------------------------------------------------------- 5. Copernicus Data Space
def source_cdse(sites):
    base = "https://stac.dataspace.copernicus.eu/v1"
    ids, url = [], f"{base}/collections"
    while url and len(ids) < 500:
        d, _ = appel("Copernicus Data Space STAC", "GET", url)
        if not d:
            break
        ids += [c["id"] for c in d.get("collections", [])]
        url = next((l["href"] for l in d.get("links", []) if l.get("rel") == "next"), None)
    sauver(COL / "cdse" / "collections_ids.json", ids)
    vhr = [c for c in ids if c in ("ccm-optical", "ccm-hyperspectral-ref-vhr", "ccm-atmospheric-rad-vhr")]
    for k, s in sites.items():
        items = []
        corps = {"collections": vhr, "intersects": mapping(s["poly_ll"]), "datetime": f"{DEBUT}/{FIN}", "limit": 100}
        n = 0
        while corps and n < 20:
            d, _ = appel("Copernicus Data Space STAC", "POST", f"{base}/search", corps=corps)
            if not d:
                break
            items += d.get("features", [])
            nxt = next((l for l in d.get("links", []) if l.get("rel") == "next"), None)
            if nxt and d.get("features"):
                corps = nxt.get("body") if nxt.get("body") else None
                if corps is None and nxt.get("href"):
                    d2, _ = appel("Copernicus Data Space STAC", "GET", nxt["href"])
                    items += (d2 or {}).get("features", [])
            else:
                corps = None
            n += 1
        sauver(COL / "cdse" / f"{k}_items.json", items)
        for it in items:
            p = it.get("properties", {})
            gsd = p.get("gsd") or p.get("eo:gsd") or ""
            cov = couverture(s, shape(it["geometry"]) if it.get("geometry") else None)
            ajouter(k, source="Copernicus Data Space STAC", collection=it.get("collection"), identifiant=it.get("id"),
                    date_acquisition=str(p.get("datetime") or p.get("start_datetime") or "")[:10],
                    fournisseur=p.get("constellation", "") or p.get("provider", ""),
                    capteur_plateforme=f"{p.get('platform', '')} {p.get('instruments', '')}".strip(),
                    resolution_m=gsd, type_resolution="métadonnée STAC", crs=p.get("proj:epsg", ""), couverture_verger=cov,
                    bandes=",".join(it.get("assets", {}).keys())[:80], licence=p.get("license", "") or "Copernicus Contributing Missions",
                    lien_officiel=next((l["href"] for l in it.get("links", []) if l.get("rel") == "self"), ""),
                    statut="payante / accès restreint (CCM : utilisateurs éligibles Copernicus)",
                    comparable_olea_pred_2023=comparabilite(gsd, cov, p.get("datetime")))
        if not items:
            ajouter(k, source="Copernicus Data Space STAC", collection=",".join(vhr), statut="aucune image",
                    remarque=f"Recherche « intersects » sur le verger, 2019-2026, collections {vhr} : 0 résultat. "
                             f"({len(ids)} collections listées au total.)")


# ----------------------------------------------------------------------------------------------- 6. Esri Wayback
def source_wayback(sites):
    cfg, _ = appel("Esri World Imagery Wayback", "GET",
                   "https://s3-us-west-2.amazonaws.com/config.maptiles.arcgis.com/waybackconfig.json")
    if not cfg:
        return
    sauver(COL / "esri_wayback" / "waybackconfig.json", cfg)
    versions = sorted(cfg.values(), key=lambda v: v["itemTitle"])
    for k, s in sites.items():
        sources: dict[tuple, dict] = {}
        brut = []
        esri_poly = {"rings": [list(map(list, s["poly_ll"].exterior.coords))], "spatialReference": {"wkid": 4326}}
        b = s["bbox"]
        for v in versions:
            rel = v["itemTitle"].split("Wayback ")[-1].rstrip(")")
            d, st = appel("Esri World Imagery Wayback", "GET", v["metadataLayerUrl"] + "/identify",
                          params={"geometry": json.dumps(esri_poly), "geometryType": "esriGeometryPolygon", "sr": 4326,
                                  "layers": "all:3,4,5,6", "tolerance": 0, "mapExtent": f"{b[0]},{b[1]},{b[2]},{b[3]}",
                                  "imageDisplay": "512,512,96", "returnGeometry": "true", "maxAllowableOffset": 0.00001, "f": "json"})
            for r in (d or {}).get("results", []):
                a = r.get("attributes", {})
                cle = (a.get("SRC_DATE2"), a.get("SRC_DESC"), a.get("SRC_RES"), a.get("NICE_NAME"))
                if a.get("SRC_DATE2") in (None, "Null"):
                    continue
                g = esri_vers_shapely(r.get("geometry", {}))
                e = sources.setdefault(cle, {"attributs": a, "versions": [], "geoms": []})
                e["versions"].append(rel)
                if g is not None:
                    e["geoms"].append(g)
            brut.append({"version": rel, "statut_http": st, "resultats": [x.get("attributes") for x in (d or {}).get("results", [])]})
        sauver(COL / "esri_wayback" / f"{k}_identify.json", brut)
        for (date, desc, res, nom), e in sorted(sources.items(), key=lambda x: str(x[0][0])):
            a = e["attributs"]
            try:
                dt = datetime.strptime(date, "%m/%d/%Y").date().isoformat()
            except (TypeError, ValueError):
                dt = str(date)
            cov = max((couverture(s, g) or 0) for g in e["geoms"]) if e["geoms"] else ""
            ajouter(k, source="Esri World Imagery Wayback", collection="World Imagery (métadonnées)", identifiant=f"{desc} {dt}",
                    date_acquisition=dt, fournisseur=a.get("NICE_DESC", ""), capteur_plateforme=f"{desc} ({nom})",
                    resolution_m=res, type_resolution="SRC_RES = résolution de l'image source (Esri) ; affichage rééchantillonné en tuiles",
                    crs="EPSG:3857 (tuiles)", couverture_verger=cov, bandes="RGB (couleur naturelle)",
                    licence="Esri Master License / conditions World Imagery : affichage seulement, pas d'export pour analyse",
                    lien_officiel="https://livingatlas.arcgis.com/wayback/", nb_items=len(e["versions"]),
                    statut="payante (image source commerciale ; visible dans Wayback, téléchargement non autorisé)",
                    comparable_olea_pred_2023=comparabilite(res, cov, dt),
                    remarque=f"visible dans {len(e['versions'])} version(s) Wayback ({e['versions'][0]} → {e['versions'][-1]}) ; précision annoncée {a.get('SRC_ACC')} m")


# ----------------------------------------------------------------------------------------------- 7. OSM Editor Layer Index
def source_eli(sites):
    d, _ = appel("OSM Editor Layer Index", "GET", "https://osmlab.github.io/editor-layer-index/imagery.geojson", timeout=180)
    if not d:
        return
    sauver(COL / "osm_eli" / "imagery_index_meta.json", {"n_couches": len(d.get("features", []))})
    for k, s in sites.items():
        n_glob = 0
        for f in d.get("features", []):
            p = f.get("properties", {})
            if p.get("type") not in ("tms", "wms", "wmts", "bing"):
                continue
            if not f.get("geometry"):
                n_glob += 1
                continue
            try:
                g = shape(f["geometry"])
            except Exception:
                continue
            if not g.intersects(s["poly_ll"]):
                continue
            ajouter(k, source="OSM Editor Layer Index", collection=p.get("type"), identifiant=p.get("id"),
                    date_acquisition=f"{p.get('start_date', '?')} → {p.get('end_date', '?')}", fournisseur=p.get("attribution", {}).get("text", ""),
                    capteur_plateforme=p.get("name", ""), resolution_m="", type_resolution="non renseignée",
                    couverture_verger=couverture(s, g), licence=p.get("license_url", "") or "voir conditions de la couche",
                    lien_officiel=p.get("url", "")[:200], statut="incompatible (service de fond de carte, licence limitée au traçage OSM)",
                    comparable_olea_pred_2023="non (pas de téléchargement d'analyse ; date unique ou inconnue)")
        ajouter(k, source="OSM Editor Layer Index", collection="couches mondiales", identifiant=f"{n_glob} couches sans emprise",
                statut="non retenu", remarque="Couches mondiales (Bing, Esri, Mapbox, Maxar…) : conditions d'usage limitées au traçage OSM, "
                                              "dates par zone non exposées ; Esri traité via Wayback.")


# ----------------------------------------------------------------------------------------------- prévisualisations
def previsualisations():
    """Télécharge les vignettes (< 2 Mo) des seules images sous licence ouverte qui couvrent le verger."""
    n = 0
    dossier = COL / "previsualisations"
    if dossier.exists():                       # dossier produit par ce script uniquement
        for f in dossier.glob("*.png"):
            f.unlink()
    for r in RESULTATS:
        if r["statut"] != "téléchargeable" or not r.get("couverture_verger"):
            continue
        for src, nom in (("openaerialmap", "meta"), ("hot_stac", "items")):
            f = COL / src / f"{r['site']}_{nom}.json"
            if not f.exists():
                continue
            for it in json.loads(f.read_text(encoding="utf-8")):
                if (it.get("id") or it.get("_id")) != r["identifiant"]:
                    continue
                url = (it.get("assets", {}).get("thumbnail", {}) or {}).get("href") or it.get("properties", {}).get("thumbnail")
                if not url:
                    continue
                h = S.head(url, timeout=30, allow_redirects=True)
                taille = int(h.headers.get("Content-Length", "0") or 0)
                JOURNAL.append({"horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": "prévisualisation",
                                "methode": "HEAD", "url": url, "parametres": "", "statut_http": h.status_code, "n_resultats": None,
                                "duree_s": None, "erreur": ""})
                if h.ok and 0 < taille < 2_000_000:
                    c = S.get(url, timeout=60)
                    (COL / "previsualisations").mkdir(parents=True, exist_ok=True)
                    (COL / "previsualisations" / f"{r['site']}_{r['identifiant']}.png").write_bytes(c.content)
                    n += 1
    return n


def finaliser():
    """Signale les scènes hors de la période demandée (2019-2026) sans les supprimer."""
    for r in RESULTATS:
        if r["source"] == "Microsoft Planetary Computer STAC" and r["statut"] == "incompatible (résolution)":
            r["statut"] = "incompatible (résolution > 1 m ou produit non image)"
        an = str(r.get("annee") or "")[:4]
        if "→" in str(r.get("date_acquisition")):          # intervalle : on regarde la fin
            an = str(r["date_acquisition"]).split("→")[-1].strip()[:4]
        if an.isdigit() and not (2019 <= int(an) <= 2026) and "HORS PÉRIODE" not in str(r.get("remarque")):
            r["remarque"] = (f"HORS PÉRIODE 2019-2026 ({an}). " + str(r.get("remarque") or "")).strip()
            if str(r.get("comparable_olea_pred_2023", "")).startswith("oui"):
                r["comparable_olea_pred_2023"] = "non (hors période 2019-2026)"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default="", help="sous-ensemble à réinterroger, ex. 'oam,hot,pc' (ou 'aucune') ; "
                    "les lignes des autres sources sont reprises du dernier resultats_scraping.csv")
    args = ap.parse_args()
    cles = {"oam": "OpenAerialMap", "hot": "HOT STAC", "maxar": "Maxar Open Data", "pc": "Planetary Computer",
            "cdse": "Copernicus Data Space", "wayback": "Esri Wayback", "eli": "OSM Editor Layer Index"}
    if args.sources == "aucune":                       # aucune requête : re-normalise seulement les résultats existants
        choisies = set()
    else:
        choisies = {cles[c.strip()] for c in args.sources.split(",") if c.strip()} if args.sources else set(cles.values())
    sites = charger_sites()
    COL.mkdir(parents=True, exist_ok=True)
    sauver(COL / "emprises_recherche.json", {k: {"bbox_wgs84": s["bbox"], "polygone_wgs84": mapping(s["poly_ll"]),
                                                 "surface_ha": s["surface_ha"], "crs_source": s["crs_source"]} for k, s in sites.items()})
    etapes = [("OpenAerialMap", source_oam), ("HOT STAC", source_hot_stac), ("Maxar Open Data", source_maxar),
              ("Planetary Computer", source_planetary), ("Copernicus Data Space", source_cdse),
              ("Esri Wayback", source_wayback), ("OSM Editor Layer Index", source_eli)]
    noms_sources = {"OpenAerialMap": "OpenAerialMap API", "HOT STAC": "HOT Open Imagery STAC",
                    "Maxar Open Data": "Maxar Open Data (catalogue statique)", "Planetary Computer": "Microsoft Planetary Computer STAC",
                    "Copernicus Data Space": "Copernicus Data Space STAC", "Esri Wayback": "Esri World Imagery Wayback",
                    "OSM Editor Layer Index": "OSM Editor Layer Index"}
    ancien_csv, ancien_journal = OUT / "resultats_scraping.csv", OUT / "journal_requetes_scraping.csv"
    if choisies != set(cles.values()) and ancien_csv.exists():
        garder = {noms_sources[n] for n in noms_sources if n not in choisies}
        with open(ancien_csv, encoding="utf-8") as fh:
            RESULTATS.extend(r for r in csv.DictReader(fh) if r["source"] in garder)
        with open(ancien_journal, encoding="utf-8") as fh:
            JOURNAL.extend(r for r in csv.DictReader(fh) if r["source"] in garder)
        print(f"Reprises de l'exécution précédente : {len(RESULTATS)} lignes, {len(JOURNAL)} requêtes ({sorted(garder)})")
    for nom, f in etapes:
        if nom not in choisies:
            continue
        t0 = time.time()
        try:
            f(sites)
        except Exception as e:     # une source en panne ne doit pas arrêter les autres
            JOURNAL.append({"horodatage_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": nom, "methode": "-",
                            "url": "-", "parametres": "", "statut_http": None, "n_resultats": None, "duree_s": None,
                            "erreur": f"EXCEPTION {type(e).__name__}: {e}"[:300]})
        print(f"{nom:28s} {time.time() - t0:6.1f} s  résultats cumulés : {len(RESULTATS)}", flush=True)
    n_prev = previsualisations()
    finaliser()
    cols = list(RESULTATS[0].keys()) if RESULTATS else []
    with open(OUT / "resultats_scraping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(RESULTATS)
    with open(OUT / "journal_requetes_scraping.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(JOURNAL[0].keys())); w.writeheader(); w.writerows(JOURNAL)
    resume = {"execution_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "requetes": len(JOURNAL),
              "requetes_en_erreur": sum(1 for j in JOURNAL if j["erreur"]), "resultats": len(RESULTATS), "previsualisations": n_prev,
              "sources_reinterrogees": sorted(choisies)}
    sauver(OUT / "collecte_resume.json", resume)
    print(json.dumps(resume, ensure_ascii=False))


if __name__ == "__main__":
    main()
