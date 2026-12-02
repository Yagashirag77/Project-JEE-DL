"""Étude de compatibilité technique des formats avec le Siamese CNN v2 (sans inférence, sans modèle chargé).

  A. Profilage et routage de fichiers RÉELS du projet : OQDS, OLEA-PRED drone et MN6, photos DJI brutes
     OliveTreeCrownsDb, tuile JPEG, rendu MNT.
  B. Comparaison sur les orthomosaïques marocaines du prétraitement ACTUEL (scripts/olv6_inference.read_aligned) et
     d'un prétraitement proposé (bandes par rôle, agrégation par moyenne, masque nodata, radiométrie commune).
     On mesure uniquement les entrées que recevrait le modèle ; aucun score n'est calculé.

Usage : .venv/Scripts/python outputs/architecture_multisource/prototype/etude_compatibilite.py
Sorties : outputs/architecture_multisource/{profils_et_routage.json, etude_pretraitement.json, figures/*.png}
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ICI = Path(__file__).resolve().parent
ROOT = ICI.parents[2]
OUT = ICI.parent
sys.path.insert(0, str(ICI)); sys.path.insert(0, str(ROOT / "scripts"))
import olv6_multisource as ms  # noqa: E402
import olv6_inference as core  # noqa: E402  (fonctions de lecture uniquement ; charger_modele n'est pas appelé)

OQDS = ROOT / "data/raw/repository/raster_data"
MA = ROOT / "donnees_maroc/extrait"
FICHIERS = {
    "oqds_2019": OQDS / "2019_WV2_RGB.tif",
    "oqds_2021": OQDS / "2021_WV2_RGB.tif",
    "fbs_drone": MA / "olea_pred/FBS images/fbs_drone_sr.tif",
    "fbs_mn6": MA / "olea_pred/FBS images/fbs_m6_sr.tif",
    "stt_drone": MA / "satellite_drone/OLEA_PRED_scripts/rast/stt_drone_sr.tif",
    "stt_mn6": MA / "satellite_drone/OLEA_PRED_scripts/rast/stt_m6_sr.tif",
}
CROWNS = Path(glob.glob(str(ROOT / "data/crownsdb/*/OliveTreeCrownsDb"))[0])
FICHIERS["dji_brute"] = sorted((CROWNS / "1x1/Images").glob("*.JPG"))[0]
FICHIERS["tuile_jpg"] = sorted((CROWNS / "3x3/Images").glob("*.jpg"))[0]
FICHIERS["rendu_mnt"] = CROWNS / "Other File/DEM_Meknas.tif"

SCENARIOS = [  # (nom, [(clé, type déclaré, capteur déclaré, date déclarée)], attendu en clair)
    ("OQDS 2019 → 2021 (référence d'entraînement)", [("oqds_2019", "satellite_rgb", "WV2", "2019"), ("oqds_2021", "satellite_rgb", "WV2", "2021")]),
    ("FBS : drone 2023 seul", [("fbs_drone", "drone_orthomosaique_multispectrale", None, None)]),
    ("FBS : drone → MN6 (changement de capteur)", [("fbs_drone", "drone_orthomosaique_multispectrale", "drone MicaSense?", None),
                                                    ("fbs_mn6", "satellite_multispectrale", "Mohammed VI", None)]),
    ("Settat : MN6 → MN6 (paire hypothétique : même fichier aux deux dates)", [("stt_mn6", "satellite_multispectrale", "Mohammed VI", "2023-a"),
                                                                                ("stt_mn6", "satellite_multispectrale", "Mohammed VI", "2023-b")]),
    ("Settat : drone → drone (paire hypothétique : même fichier aux deux dates)", [("stt_drone", "drone_orthomosaique_multispectrale", "drone", "2023-a"),
                                                                                  ("stt_drone", "drone_orthomosaique_multispectrale", "drone", "2023-b")]),
    ("Photo DJI brute, sans déclaration", [("dji_brute", None, None, None)]),
    ("Photo DJI brute déclarée « feuille »", [("dji_brute", "photo_feuille_branche", None, None)]),
    ("Tuile JPEG déclarée « photo d'arbre au sol »", [("tuile_jpg", "photo_sol_arbre", None, None)]),
    ("Rendu MNT déclaré « satellite RGB »", [("rendu_mnt", "satellite_rgb", None, None)]),
    ("Image OQDS déclarée « orthomosaïque drone »", [("oqds_2019", "drone_orthomosaique_rgb", None, None)]),
]


def partie_a():
    profils, scen = {}, []
    for nom, items in SCENARIOS:
        ps = []
        for cle, t, cap, date in items:
            p = ms.profiler(FICHIERS[cle], t, cap, date)
            profils[f"{cle}|{t}"] = ms.en_dict(p)
            ps.append(p)
        d = ms.router(ps)
        scen.append({"scenario": nom, "fichiers": [str(Path(p.chemin).relative_to(ROOT)).replace("\\", "/") for p in ps],
                     "types_declares": [p.type_declare for p in ps], "types_detectes": [p.type_detecte for p in ps],
                     "coherence": [p.coherence_declaration for p in ps], **d})
        print(f"{d['route']:30s} {nom}")
    for p in profils.values():
        p["chemin"] = str(Path(p["chemin"]).relative_to(ROOT)).replace("\\", "/")
    (OUT / "profils_et_routage.json").write_text(json.dumps({"profils": profils, "scenarios": scen}, indent=1, ensure_ascii=False),
                                                 encoding="utf-8")
    return profils, scen


# ----------------------------------------------------------------------------------------------- B. prétraitement
def lire_propose(path, roles, bounds, resampling="average"):
    """RGB par rôle, grille 0,5 m alignée sur `bounds`, agrégation par moyenne, NaN/0 masqués. Renvoie float (3,h,w) + masque."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    idx = [roles.index(r) + 1 for r in ("R", "G", "B")]
    w, h = int(round((bounds[2] - bounds[0]) / 0.5)), int(round((bounds[3] - bounds[1]) / 0.5))
    with rasterio.open(path) as s:
        with WarpedVRT(s, crs=s.crs, transform=from_origin(bounds[0], bounds[3], 0.5, 0.5), width=w, height=h,
                       resampling=getattr(Resampling, resampling), src_nodata=np.nan, nodata=np.nan, dtype="float32") as v:
            a = v.read(idx).astype(np.float64)
    masque = np.isfinite(a).all(0) & (a > 0).any(0)
    return a, masque


def vers_8bits(a, masque, lo=None, hi=None):
    """Étirement COMMUN aux trois bandes (préserve l'équilibre des couleurs) ; lo/hi imposés pour traiter 2 dates à l'identique."""
    v = a[:, masque]
    if lo is None:
        lo, hi = np.percentile(v, [1, 99])
    out = np.clip((a - lo) / (hi - lo) * 255, 0, 255)
    out[:, ~masque] = 0
    return out.astype(np.uint8), float(lo), float(hi)


def stats(u8, masque):
    v = u8[:, masque].astype(np.float64) / 255
    return {"moyenne_RGB_0_1": [round(float(x), 4) for x in v.mean(1)], "ecart_type_RGB_0_1": [round(float(x), 4) for x in v.std(1)]}


def nettete(u8, masque):
    g = u8.astype(np.float64).mean(0)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    return round(float(lap[masque[1:-1, 1:-1]].mean()), 3)


def partie_b():
    import geopandas as gpd
    import rasterio
    vergers = gpd.read_file(ROOT / "outputs/validation_maroc/inventaire_geographique.gpkg", layer="vergers").set_index("site")
    res, figs = {"normalisation_OQDS_attendue": {"mean": [0.5994, 0.6177, 0.5749], "std": [0.2724, 0.2635, 0.2784]}}, {}
    # référence : un extrait OQDS lu par le cœur actuel (le produit pour lequel il a été écrit)
    with rasterio.open(FICHIERS["oqds_2019"]) as s:
        cx, cy = (s.bounds.left + s.bounds.right) / 2, (s.bounds.bottom + s.bounds.top) / 2
        win = rasterio.windows.from_bounds(cx - 150, cy - 150, cx + 150, cy + 150, s.transform)
        oq = s.read([1, 2, 3], window=win)
    m_oq = oq.sum(0) > 0
    res["oqds_extrait_300m"] = stats(oq, m_oq) | {"nettete_laplacien": nettete(oq, m_oq)}
    figs["OQDS 2019 (WV-2, 0,5 m natif) — référence"] = oq

    for site, cle_d, cle_m in (("fkih_ben_salah", "fbs_drone", "fbs_mn6"), ("settat", "stt_drone", "stt_mn6")):
        b = vergers.loc[site].geometry.buffer(15).bounds
        b = (np.floor(b[0] / 0.5) * 0.5, np.floor(b[1] / 0.5) * 0.5, np.ceil(b[2] / 0.5) * 0.5, np.ceil(b[3] / 0.5) * 0.5)
        r = {}
        for cle, capteur in ((cle_d, "drone"), (cle_m, "MN6")):
            path = FICHIERS[cle]
            prof = ms.profiler(path)
            roles = prof.roles_bandes
            # 1) chemin ACTUEL : bandes 1-3, bilinéaire, étirement par bande avec dénominateur plancher à 1
            ref = core.reference_grid(path)
            inv = ~ref["transform"]
            c0, r0 = inv * (b[0], b[3]); c1, r1 = inv * (b[2], b[1])
            wwin = ((max(0, int(r0)), min(ref["height"], int(r1))), (max(0, int(c0)), min(ref["width"], int(c1))))
            act = core.read_aligned(path, ref, wwin)
            m_act = act.astype(int).sum(0) > 0
            # 2) chemin PROPOSÉ
            a_avg, m = lire_propose(path, roles, b, "average")
            p_avg, lo, hi = vers_8bits(a_avg, m)
            a_bil, m_b = lire_propose(path, roles, b, "bilinear")
            p_bil, _, _ = vers_8bits(a_bil, m_b, lo, hi)
            mm = m & m_b
            r[capteur] = {
                "fichier": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bandes_fichier": roles, "bandes_lues_par_le_coeur_actuel": roles[:3],
                "inversion_rouge_bleu_dans_le_coeur_actuel": roles[:3] == ["B", "G", "R"],
                "resolution_native_m": prof.resolution_native_m,
                "facteur_reduction_vers_0_5m": round(0.5 / prof.resolution_native_m, 1),
                "actuel": stats(act, m_act) | {"part_pixels_satures_255": round(float((act[:, m_act] == 255).mean()), 4),
                                               "valeur_max": int(act.max())},
                "propose_moyenne": stats(p_avg, m) | {"etirement_reflectance": [round(lo, 4), round(hi, 4)], "nettete_laplacien": nettete(p_avg, m)},
                "propose_bilineaire": {"nettete_laplacien": nettete(p_bil, m_b),
                                       "ecart_moyen_absolu_vs_moyenne_0_255": round(float(np.abs(p_bil[:, mm].astype(int) - p_avg[:, mm]).mean()), 2)},
            }
            figs[f"{site} {capteur} — cœur ACTUEL (bandes 1-3, bilinéaire)"] = act
            figs[f"{site} {capteur} — PROPOSÉ (R,G,B, moyenne, étirement commun)"] = p_avg
        res[site] = r
        print(site, json.dumps({k: (v["actuel"]["moyenne_RGB_0_1"], v["propose_moyenne"]["moyenne_RGB_0_1"]) for k, v in r.items()}))
    (OUT / "etude_pretraitement.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    return res, figs


def figure(figs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (OUT / "figures").mkdir(exist_ok=True)
    cles = list(figs)
    ref = cles[0]
    autres = cles[1:]
    fig, ax = plt.subplots(len(autres) // 2 + 1, 2, figsize=(11, 4.2 * (len(autres) // 2 + 1)))
    ax = ax.ravel()
    ax[0].imshow(np.moveaxis(figs[ref], 0, -1)); ax[0].set_title(ref, fontsize=9)
    ax[1].axis("off")
    ax[1].text(0, 0.5, "Lecture : à gauche, ce que le cœur actuel donnerait au modèle ;\nà droite, le prétraitement proposé.\n"
               "Toutes les vignettes sont à 0,5 m. Aucune inférence.", fontsize=10, va="center")
    for i, k in enumerate(autres):
        ax[i + 2].imshow(np.moveaxis(figs[k], 0, -1)); ax[i + 2].set_title(k, fontsize=9)
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "pretraitement_actuel_vs_propose.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    partie_a()
    _, figs = partie_b()
    figure(figs)
