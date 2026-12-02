"""Audit des images drone et Mohammed VI (MN6) d'OLEA-PRED (Settat, Fkih Ben Salah) — AUCUNE inférence.

Pour chaque site :
  - emprises drone / MN6 / arbres échantillonnés et recouvrement ;
  - validité des pixels sous chaque arbre ;
  - drone moyenné sur la grille MN6 (0,5 m) → décalage géométrique (corrélation de phase, même méthode que G5)
    et écart radiométrique par bande (RGB) ;
  - aperçus PNG (site entier + zooms sur 4 arbres).
Sorties : outputs/validation_maroc/audit_images_drone.json et figures/ (le rapport .md est rédigé à partir de ces chiffres).

Usage : .venv/Scripts/python scripts/audit_images_maroc.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from shapely.geometry import box

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from olv6_inference import phase_shift  # noqa: E402  (même estimation de décalage que le garde-fou G5)

X = ROOT / "donnees_maroc" / "extrait"
OUT = ROOT / "outputs" / "validation_maroc"
FIG = OUT / "figures"
SITES = {
    "settat": {"drone": X / "satellite_drone/OLEA_PRED_scripts/rast/stt_drone_sr.tif",
               "mn6": X / "satellite_drone/OLEA_PRED_scripts/rast/stt_m6_sr.tif",
               "arbres": X / "olea_pred/Shapefiles/Selected_Trees_Settat.shp",
               "verger": X / "olea_pred/Shapefiles/Orchad_Settat.shp"},
    "fkih_ben_salah": {"drone": X / "olea_pred/FBS images/fbs_drone_sr.tif",
                       "mn6": X / "olea_pred/FBS images/fbs_m6_sr.tif",
                       "arbres": X / "olea_pred/Shapefiles/Selected_Trees_FBS.shp",
                       "verger": X / "olea_pred/Shapefiles/Orchad_FBS.shp"},
}
RGB_DRONE = (3, 2, 1)   # bandes Red, Green, Blue (descriptions du fichier : Blue, Green, Red, RedEdge, NIR)
RGB_MN6 = (3, 2, 1)     # Blue, Green, Red, NIR


def valide(a):
    return np.isfinite(a) & (a > 1e-4)


def etirer(rgb, masque):
    out = np.zeros_like(rgb)
    for i in range(3):
        v = rgb[i][masque]
        lo, hi = (np.percentile(v, [2, 98]) if v.size else (0, 1))
        out[i] = np.clip((rgb[i] - lo) / max(hi - lo, 1e-6), 0, 1)
    out[:, ~masque] = 1
    return np.moveaxis(out, 0, -1)


def auditer(nom, f):
    r = {}
    arbres = gpd.read_file(f["arbres"])
    verger = gpd.read_file(f["verger"])
    with rasterio.open(f["drone"]) as d, rasterio.open(f["mn6"]) as m:
        crs = m.crs
        a = arbres.to_crs(crs)
        v = verger.to_crs(crs)
        bd, bm = box(*d.bounds), box(*m.bounds)
        r["drone"] = {"resolution_m": round(d.res[0], 4), "taille_px": [d.width, d.height], "bandes": list(d.descriptions),
                      "type": str(d.dtypes[0]), "crs": str(d.crs), "emprise_ha": round(bd.area / 1e4, 2)}
        r["mn6"] = {"resolution_m": [round(m.res[0], 4), round(m.res[1], 4)], "taille_px": [m.width, m.height],
                    "bandes": list(m.descriptions), "type": str(m.dtypes[0]), "crs": str(m.crs), "emprise_ha": round(bm.area / 1e4, 2)}
        r["verger_ha"] = round(float(v.area.sum()) / 1e4, 2)
        r["recouvrement_drone_mn6_ha"] = round(bd.intersection(bm).area / 1e4, 2)
        r["part_mn6_couverte_par_drone"] = round(bd.intersection(bm).area / bm.area, 3)
        r["verger_couvert_par_drone"] = round(float(v.intersection(bd).area.sum() / v.area.sum()), 3)
        r["verger_couvert_par_mn6"] = round(float(v.intersection(bm).area.sum() / v.area.sum()), 3)

        # drone moyenné sur la grille MN6 (moyenne des pixels de 2,2 cm dans chaque pixel de 0,5 m)
        dr = np.full((3, m.height, m.width), np.nan, np.float32)
        for i, b in enumerate(RGB_DRONE):
            src = d.read(b).astype(np.float32)
            src[~valide(src)] = np.nan
            reproject(src, dr[i], src_transform=d.transform, src_crs=d.crs, dst_transform=m.transform, dst_crs=m.crs,
                      resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
            del src
        mn = m.read(list(RGB_MN6)).astype(np.float32)
        mn[~valide(mn)] = np.nan
        commun = np.all(np.isfinite(dr), 0) & np.all(np.isfinite(mn), 0)
        r["pixels_communs_05m"] = int(commun.sum())
        r["part_valide_mn6"] = round(float(np.all(np.isfinite(mn), 0).mean()), 3)

        # arbres : dans l'emprise ? pixels valides dessous ?
        rows, cols = rasterio.transform.rowcol(m.transform, a.geometry.x.values, a.geometry.y.values)
        rows, cols = np.array(rows), np.array(cols)
        dedans = (rows >= 0) & (rows < m.height) & (cols >= 0) & (cols < m.width)
        ok_m = np.zeros(len(a), bool); ok_d = np.zeros(len(a), bool)
        ok_m[dedans] = np.all(np.isfinite(mn[:, rows[dedans], cols[dedans]]), 0)
        ok_d[dedans] = np.all(np.isfinite(dr[:, rows[dedans], cols[dedans]]), 0)
        # patch complet de 32 px (16 m) sans trou dans les deux images (condition de G1)
        h = 16
        patch_ok = np.zeros(len(a), bool)
        for k in np.where(dedans)[0]:
            y0, x0 = rows[k] - h, cols[k] - h
            if y0 >= 0 and x0 >= 0 and y0 + 32 <= m.height and x0 + 32 <= m.width:
                pm, pd_ = mn[:, y0:y0 + 32, x0:x0 + 32], dr[:, y0:y0 + 32, x0:x0 + 32]
                patch_ok[k] = np.isfinite(pm).all(0).mean() >= 0.8 and np.isfinite(pd_).all(0).mean() >= 0.8
        r["arbres"] = {"total": int(len(a)), "dans_emprise_mn6": int(dedans.sum()), "pixel_valide_mn6": int(ok_m.sum()),
                       "pixel_valide_drone": int(ok_d.sum()), "patch_16m_valide_2_images_80pc": int(patch_ok.sum())}

        # radiométrie (réflectance RGB) sur pixels communs
        rad = {}
        for i, c in enumerate("RGB"):
            x, y = dr[i][commun], mn[i][commun]
            rad[c] = {"drone_mediane": round(float(np.median(x)), 4), "mn6_mediane": round(float(np.median(y)), 4),
                      "rapport_medianes_drone_sur_mn6": round(float(np.median(x) / np.median(y)), 3),
                      "correlation_pixels": round(float(np.corrcoef(x, y)[0, 1]), 3)}
        r["radiometrie_rgb"] = rad
        lum_d = np.nanmean(dr, 0); lum_m = np.nanmean(mn, 0)
        # même échelle que G2 (luminosité 0-255) : uniquement pour situer l'ordre de grandeur
        r["dlum_si_conversion_lineaire_x255"] = round(float(np.median((lum_d - lum_m)[commun]) * 255), 2)

        # décalage géométrique drone(0,5 m) / MN6 : corrélation de phase sur la zone commune (méthode de G5)
        ys, xs = np.where(commun)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        g_d = np.nan_to_num(np.nanmean(dr[:, y0:y1, x0:x1], 0)); g_m = np.nan_to_num(np.nanmean(mn[:, y0:y1, x0:x1], 0))
        mk = commun[y0:y1, x0:x1]
        g_d = np.where(mk, g_d - g_d[mk].mean(), 0); g_m = np.where(mk, g_m - g_m[mk].mean(), 0)
        n = min(g_d.shape)                                   # fenêtre carrée centrée (phase_shift attend (N, n, n))
        cy, cx = (g_d.shape[0] - n) // 2, (g_d.shape[1] - n) // 2
        dy, dx, pic = (float(v[0]) for v in phase_shift(g_m[None, cy:cy + n, cx:cx + n], g_d[None, cy:cy + n, cx:cx + n]))
        r["decalage_drone_vs_mn6"] = {"dx_px": round(float(dx), 2), "dy_px": round(float(dy), 2),
                                      "norme_m": round(float(np.hypot(dx, dy)) * 0.5, 2), "pic": round(float(pic), 3),
                                      "fenetre_px": [n, n],
                                      "fiable_selon_G5": bool(pic >= 0.08)}

        # figures
        FIG.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        ext = [m.bounds.left, m.bounds.right, m.bounds.bottom, m.bounds.top]
        for axe, img, titre in [(ax[0], dr, "Drone (5 bandes, 2,2 cm) moyenné à 0,5 m — RGB"),
                                (ax[1], mn, "Mohammed VI 0,5 m — RGB")]:
            ok = np.all(np.isfinite(img), 0)
            axe.imshow(etirer(np.nan_to_num(img), ok), extent=ext)
            v.boundary.plot(ax=axe, color="yellow", lw=1)
            a.plot(ax=axe, color="red", markersize=8)
            axe.set_title(titre, fontsize=10); axe.set_xticks([]); axe.set_yticks([])
        fig.suptitle(f"{nom} — verger (jaune), arbres échantillonnés (rouge). Aucune inférence.", fontsize=11)
        fig.tight_layout(); fig.savefig(FIG / f"{nom}_drone_vs_mn6.png", dpi=110); plt.close(fig)

        idx = [k for k in np.where(patch_ok)[0]][:4] or list(np.where(dedans)[0][:4])
        if idx:
            fig, ax = plt.subplots(3, len(idx), figsize=(3 * len(idx), 9), squeeze=False)
            for j, k in enumerate(idx):
                xk, yk = a.geometry.x.iloc[k], a.geometry.y.iloc[k]
                win_d = rasterio.windows.from_bounds(xk - 8, yk - 8, xk + 8, yk + 8, d.transform)
                full = d.read(list(RGB_DRONE), window=win_d, boundless=False).astype(np.float32)
                ok = np.all(valide(full), 0)
                ax[0, j].imshow(etirer(np.nan_to_num(full), ok)); ax[0, j].set_title(f"arbre {k}: drone 2,2 cm", fontsize=8)
                y0_, x0_ = rows[k] - h, cols[k] - h
                for ligne, img, t in [(1, dr, "drone → 0,5 m"), (2, mn, "Mohammed VI 0,5 m")]:
                    p = img[:, max(y0_, 0):y0_ + 32, max(x0_, 0):x0_ + 32]
                    okp = np.all(np.isfinite(p), 0)
                    ax[ligne, j].imshow(etirer(np.nan_to_num(p), okp), interpolation="nearest"); ax[ligne, j].set_title(t, fontsize=8)
            for axe in ax.ravel():
                axe.set_xticks([]); axe.set_yticks([])
            fig.suptitle(f"{nom} — patchs de 16 m × 16 m (taille d'entrée du modèle). Aucune inférence.", fontsize=10)
            fig.tight_layout(); fig.savefig(FIG / f"{nom}_patchs_arbres.png", dpi=110); plt.close(fig)
    return r


def main():
    res = {k: auditer(k, f) for k, f in SITES.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit_images_drone.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
