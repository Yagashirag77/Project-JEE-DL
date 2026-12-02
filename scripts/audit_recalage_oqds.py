"""OLV-6 — Phase 2.5 : audit scientifique du recalage des rasters OQDS 2019 / 2020 / 2021.

    python scripts/audit_recalage_oqds.py            # tout (≈ 10–20 min)
    python scripts/audit_recalage_oqds.py --rapide   # une tuile sur quatre (contrôle)

Lecture seule : aucun raster, modèle, checkpoint, métrique ni rapport n'est modifié ; aucune correction n'est appliquée.
Sorties : outputs/audit_recalage_oqds/{mesures.csv, resultats.json, figures/}.

Convention de signe (toutes les sorties) : d = (Δligne, Δcolonne) = position d'un objet dans l'image TARDIVE moins sa
position dans l'image ANCIENNE, en pixels de 0,5 m. En mètres : Δest = 0,5·Δcolonne, Δnord = −0,5·Δligne.

Méthodes (indépendantes) :
  A. Métadonnées : CRS, transformées, dimensions, emprises, masques noirs, netteté.
  B. Tuiles de 192 px (96 m) sur tout le raster, fond noir exclu (dilaté de 4 px) : corrélation normalisée EXHAUSTIVE
     (±24 px, sous-pixel par parabole) sur luminance et sur gradients, pour 2019→2020, 2020→2021, 2019→2021.
     Fiabilité : pic ≥ 0,5 et pic ≥ 1,2 × second pic (hors ±3 px) ; auto-similarité du gradient (trame de rangées).
     Tuiles « repères » : contours forts NON végétaux (routes, bâtiments, chemins), faible auto-similarité.
  C. Transitivité : d(2019→2021) ≈ d(2019→2020) + d(2020→2021) tuile par tuile.
  D. Points d'arbres : une seule position par arbre sert aux trois dates. Image moyenne (luminance) autour de 15 000
     arbres sains : la tache sombre du houppier se place là où l'arbre est réellement, pour chaque année.
  E. G5 : estimateur historique (fenêtre 512 px) avec et sans le fond noir, sur des positions d'arbres.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
RAW = ROOT / "data" / "raw" / "repository"
OUT = ROOT / "outputs" / "audit_recalage_oqds"
FIG = OUT / "figures"
ANNEES = (2019, 2020, 2021)
PAIRES = ((2019, 2020), (2020, 2021), (2019, 2021))
RES = 0.5
TUILE, MARGE, PAS = 192, 24, 256
PIC_MIN, RATIO_MIN, EXCL = 0.5, 1.2, 3
AUTOSIM_MAX = 0.45
GRAINE = 20261125


def chemin(an):
    return RAW / "raster_data" / f"{an}_WV2_RGB.tif"


# ============================================================================ outils image
def luminance(a):
    return (0.299 * a[0] + 0.587 * a[1] + 0.114 * a[2]).astype(np.float32)


def gradient(L, sigma=1.0):
    from scipy import ndimage
    g = ndimage.gaussian_filter(L, sigma)
    return np.hypot(ndimage.sobel(g, 0), ndimage.sobel(g, 1)).astype(np.float32)


def exg(a):
    """Excès de vert (2G − R − B) : > 0 sur la végétation."""
    a = a.astype(np.float32)
    return 2 * a[1] - a[0] - a[2]


def fond(a, dilatation=4):
    """Pixels hors parcelles : 0 sur les trois bandes, dilatés (les bords du masque ne sont pas des repères)."""
    from scipy import ndimage
    m = (a == 0).all(0)
    return ndimage.binary_dilation(m, iterations=dilatation) if m.any() else m


def ncc_carte(T, I):
    """Corrélation normalisée du gabarit T (t×t) à toutes les positions entières dans I ((t+2m)²) → ((2m+1)²)."""
    from scipy.signal import fftconvolve
    t = T.shape[0]
    T0 = T - T.mean()
    nT = math.sqrt(float((T0 ** 2).sum())) + 1e-9
    num = fftconvolve(I, T0[::-1, ::-1], mode="valid")
    c1 = np.cumsum(np.cumsum(np.pad(I, ((1, 0), (1, 0))), 0), 1)
    c2 = np.cumsum(np.cumsum(np.pad(I.astype(np.float64) ** 2, ((1, 0), (1, 0))), 0), 1)
    box = lambda c: c[t:, t:] - c[:-t, t:] - c[t:, :-t] + c[:-t, :-t]  # noqa: E731
    s1, s2 = box(c1), box(c2)
    var = np.maximum(s2 - s1 ** 2 / (t * t), 1e-9)
    return (num / (nT * np.sqrt(var))).astype(np.float32)


def ncc_masquee(T, Mt, I, Mi, recouvrement_min=0.5):
    """NCC masquée (Padfield 2012) : seuls les pixels valides du gabarit ET de l'image comptent, à chaque décalage.
    Le fond noir n'intervient donc jamais. Décalages à recouvrement < `recouvrement_min` × pixels valides du gabarit → −1."""
    from scipy.signal import fftconvolve
    Mt, Mi = Mt.astype(np.float64), Mi.astype(np.float64)
    T = np.where(Mt > 0, T, 0).astype(np.float64)
    I = np.where(Mi > 0, I, 0).astype(np.float64)
    cv = lambda a, b: fftconvolve(a, b[::-1, ::-1], mode="valid")  # noqa: E731
    n = cv(Mi, Mt)
    sT, sI = cv(Mi, T), cv(I, Mt)
    sTT, sII, sTI = cv(Mi, T * T), cv(I * I, Mt), cv(I, T)
    n_ = np.maximum(n, 1)
    num = sTI - sT * sI / n_
    den = np.sqrt(np.maximum(sTT - sT ** 2 / n_, 1e-9) * np.maximum(sII - sI ** 2 / n_, 1e-9))
    C = num / den
    C[n < recouvrement_min * Mt.sum()] = -1
    return C.astype(np.float32)


def pic(C):
    """Maximum (sous-pixel), second pic hors ±EXCL px, valeur à décalage nul. Indices → décalage d (tardive − ancienne)."""
    m = (C.shape[0] - 1) // 2
    i, j = np.unravel_index(int(np.argmax(C)), C.shape)
    v = float(C[i, j])

    def para(l, c, r):
        den = l - 2 * c + r
        return 0.5 * (l - r) / den if abs(den) > 1e-9 else 0.0
    di = para(C[i - 1, j], v, C[i + 1, j]) if 0 < i < C.shape[0] - 1 else 0.0
    dj = para(C[i, j - 1], v, C[i, j + 1]) if 0 < j < C.shape[1] - 1 else 0.0
    D = C.copy()
    D[max(0, i - EXCL):i + EXCL + 1, max(0, j - EXCL):j + EXCL + 1] = -np.inf
    k, l2 = np.unravel_index(int(np.argmax(D)), D.shape)
    return {"dl": i - m + di, "dc": j - m + dj, "pic": v, "second": float(D[k, l2]),
            "second_dl": int(k - m), "second_dc": int(l2 - m), "nul": float(C[m, m]),
            "au_bord": bool(i in (0, C.shape[0] - 1) or j in (0, C.shape[1] - 1))}


def auto_similarite(X, excl=4):
    n = X.shape[0]
    han = np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fft2((X - X.mean()) * han)
    ac = np.fft.ifft2(F * np.conj(F)).real
    ac /= ac[0, 0]
    r = np.arange(-excl, excl + 1) % n
    ac[np.ix_(r, r)] = -np.inf
    return float(ac.max())


# ============================================================================ A. métadonnées
def audit_metadonnees():
    import rasterio
    from rasterio.enums import Resampling
    meta, masques = {}, {}
    for an in ANNEES:
        with rasterio.open(chemin(an)) as s:
            meta[an] = {"crs": s.crs.to_string(), "transform": list(s.transform)[:6], "taille": [s.height, s.width],
                        "bounds": list(s.bounds), "dtype": s.dtypes[0], "nodata": s.nodata, "bandes": s.count,
                        "colorinterp": [c.name for c in s.colorinterp], "tags": s.tags(), "gcps": len(s.gcps[0]),
                        "rpc": s.rpcs is not None, "taille_octets": chemin(an).stat().st_size}
            a = s.read(out_shape=(3, s.height // 4, s.width // 4), resampling=Resampling.nearest)
            masques[an] = (a == 0).all(0)
            meta[an]["part_fond_noir"] = round(float(masques[an].mean()), 4)
            L = luminance(a)
            meta[an]["luminance_mediane_parcelles"] = round(float(np.median(L[~masques[an]])), 2)
    ref = meta[2019]
    out = {"par_annee": meta,
           "grilles_identiques": all(meta[a]["crs"] == ref["crs"] and meta[a]["transform"] == ref["transform"]
                                     and meta[a]["taille"] == ref["taille"] for a in ANNEES),
           "masques": {f"{a}_vs_{b}": round(float((masques[a] != masques[b]).mean()), 6) for a, b in PAIRES}}
    out["lecture"] = ("Les métadonnées ne contiennent aucune information de géoréférencement propre à chaque acquisition "
                      "(ni RPC, ni GCP, ni date) : toutes les dates partagent une grille identique. Elles ne permettent "
                      "donc ni de confirmer ni d'exclure un décalage du CONTENU.")
    return out


def nettete(a, m):
    """Énergie des hautes fréquences (gradient moyen / écart-type de luminance) : compare la résolution effective."""
    L = luminance(a)
    g = gradient(L, 0.0)
    ok = ~m
    return float(g[ok].mean() / (L[ok].std() + 1e-9))


# ============================================================================ B. tuiles
def seuil_gradient_global():
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(chemin(2019)) as s:
        a = s.read(out_shape=(3, s.height // 2, s.width // 2), resampling=Resampling.nearest)
    m = (a == 0).all(0)
    g = gradient(luminance(a))
    return float(np.percentile(g[~m], 95))


def mesurer_tuiles(rapide=False):
    import rasterio
    from rasterio.windows import Window
    gthr = seuil_gradient_global()
    srcs = {an: rasterio.open(chemin(an)) for an in ANNEES}
    H, W = srcs[2019].height, srcs[2019].width
    lignes = []
    origines = [(r, c) for r in range(MARGE, H - TUILE - MARGE, PAS) for c in range(MARGE, W - TUILE - MARGE, PAS)]
    if rapide:
        origines = origines[::4]
    t0 = time.time()
    for k, (r, c) in enumerate(origines):
        w = Window(c - MARGE, r - MARGE, TUILE + 2 * MARGE, TUILE + 2 * MARGE)
        im = {an: srcs[an].read(window=w) for an in ANNEES}
        fo = {an: fond(im[an]) for an in ANNEES}
        cen = (slice(MARGE, MARGE + TUILE),) * 2
        valide = {an: ~fo[an] for an in ANNEES}
        if any(valide[an][cen].mean() < 0.5 for an in ANNEES):      # au moins 50 % de parcelle dans la tuile
            continue
        L = {an: luminance(im[an]) for an in ANNEES}
        G = {}
        for an in ANNEES:                                           # gradients sans le saut parcelle / fond
            Lf = np.where(valide[an], L[an], L[an][valide[an]].mean())
            G[an] = gradient(Lf)
        a0 = im[2019][:, cen[0], cen[1]]
        g0 = G[2019][cen]
        v0 = valide[2019][cen]
        fort = (g0 > gthr) & v0
        veg = exg(a0) > 10
        g0n = np.where(v0, g0, g0[v0].mean())
        ligne = {"ligne": r, "colonne": c, "x_centre": 706165.0 + (c + TUILE / 2) * RES, "y_centre": 4513574.0 - (r + TUILE / 2) * RES,
                 "part_parcelle": round(float(v0.mean()), 3),
                 "part_contours_forts": round(float(fort.sum() / v0.sum()), 4),
                 "part_contours_non_vegetaux": round(float((fort & ~veg).sum() / v0.sum()), 4),
                 "part_vegetation": round(float((veg & v0).sum() / v0.sum()), 4),
                 "auto_similarite_gradient": round(auto_similarite(g0n), 3)}
        for an in ANNEES:
            ligne[f"nettete_{an}"] = round(nettete(im[an][:, cen[0], cen[1]], fo[an][cen]), 4)
        for a, b in PAIRES:
            for nom, X in (("lum", L), ("grad", G)):
                p = pic(ncc_masquee(X[a][cen], valide[a][cen], X[b], valide[b]))
                pre = f"{nom}_{a}_{b}"
                for kk, v in p.items():
                    ligne[f"{pre}_{kk}"] = round(v, 4) if isinstance(v, float) else v
        lignes.append(ligne)
        if k % 200 == 0:
            print(f"  tuile {k}/{len(origines)} ({len(lignes)} retenues) {time.time() - t0:.0f} s", flush=True)
    for s in srcs.values():
        s.close()
    df = pd.DataFrame(lignes)
    for a, b in PAIRES:
        for nom in ("lum", "grad"):
            pre = f"{nom}_{a}_{b}"
            df[f"{pre}_fiable"] = ((df[f"{pre}_pic"] >= PIC_MIN) & (df[f"{pre}_pic"] >= RATIO_MIN * df[f"{pre}_second"])
                                   & ~df[f"{pre}_au_bord"])
    q = df.part_contours_non_vegetaux.quantile(0.8)
    df["repere"] = (df.part_contours_non_vegetaux >= q) & (df.auto_similarite_gradient < AUTOSIM_MAX)
    return df, {"seuil_gradient_p95": gthr, "seuil_repere_contours_non_vegetaux_p80": float(q),
                "tuiles_examinees": len(origines), "tuiles_retenues_parcelle_50pct": len(df),
                "tuiles_repere": int(df.repere.sum())}


def synthese(df, masque, pre):
    """Médiane, MAD, IC95 % par bootstrap de la médiane, part des tuiles proches de la médiane."""
    d = df[masque]
    if len(d) < 5:
        return {"n": int(len(d)), "verdict": "insuffisant"}
    dl, dc = d[f"{pre}_dl"].to_numpy(), d[f"{pre}_dc"].to_numpy()
    rng = np.random.default_rng(GRAINE)
    bs = np.array([[np.median(dl[i]), np.median(dc[i])] for i in rng.integers(0, len(d), (2000, len(d)))])
    mdl, mdc = float(np.median(dl)), float(np.median(dc))
    ecart = np.hypot(dl - mdl, dc - mdc)
    return {"n": int(len(d)), "mediane_px": [round(mdl, 2), round(mdc, 2)],
            "mediane_m_est_nord": [round(0.5 * mdc, 2), round(-0.5 * mdl, 2)],
            "mad_px": [round(float(1.4826 * np.median(np.abs(dl - mdl))), 2), round(float(1.4826 * np.median(np.abs(dc - mdc))), 2)],
            "ic95_mediane_px": [[round(float(np.percentile(bs[:, 0], 2.5)), 2), round(float(np.percentile(bs[:, 0], 97.5)), 2)],
                                [round(float(np.percentile(bs[:, 1], 2.5)), 2), round(float(np.percentile(bs[:, 1], 97.5)), 2)]],
            "part_a_moins_de_1px_de_la_mediane": round(float((ecart < 1).mean()), 3),
            "part_a_moins_de_2px_de_la_mediane": round(float((ecart < 2).mean()), 3),
            "part_decalage_nul_le_meilleur": round(float((np.hypot(dl, dc) < 1).mean()), 3),
            "pic_median": round(float(d[f"{pre}_pic"].median()), 3),
            "pic_sur_nul_median": round(float((d[f"{pre}_pic"] / d[f"{pre}_nul"].clip(lower=1e-3)).median()), 2)}


def analyse_spatiale(df, masque, pre):
    """Le décalage varie-t-il dans l'espace ? Ajustement affine d = a + b·x + c·y (rotation / échelle) et dispersion par km²."""
    d = df[masque]
    if len(d) < 10:
        return None
    X = np.c_[np.ones(len(d)), (d.x_centre - d.x_centre.mean()) / 1000, (d.y_centre - d.y_centre.mean()) / 1000]
    out = {}
    for comp in ("dl", "dc"):
        y = d[f"{pre}_{comp}"].to_numpy()
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        out[comp] = {"constante_px": round(float(coef[0]), 2), "pente_px_par_km_est": round(float(coef[1]), 3),
                     "pente_px_par_km_nord": round(float(coef[2]), 3), "residu_mad_px": round(float(1.4826 * np.median(np.abs(res - np.median(res)))), 2)}
    cel = (d.x_centre // 1000).astype(int).astype(str) + "_" + (d.y_centre // 1000).astype(int).astype(str)
    g = d.groupby(cel).agg(n=(f"{pre}_dl", "size"), dl=(f"{pre}_dl", "median"), dc=(f"{pre}_dc", "median"))
    g = g[g.n >= 3]
    out["cellules_1km"] = {k: {"n": int(v.n), "mediane_px": [round(float(v.dl), 2), round(float(v.dc), 2)]} for k, v in g.iterrows()}
    return out


# ============================================================================ D. points d'arbres
def _tache(M, demi):
    """Position (sous-pixel) de la tache sombre du houppier dans une image moyenne : barycentre pondéré de la composante
    connexe du minimum, sous le 5e centile."""
    from scipy import ndimage
    S = ndimage.gaussian_filter(M, 1.0)
    i, j = np.unravel_index(int(np.argmin(S)), S.shape)
    z = S <= np.percentile(S, 5)
    lab, _ = ndimage.label(z)
    blob = lab == lab[i, j]
    yy, xx = np.nonzero(blob)
    w = (S.max() - S)[blob]
    return ([round(float((yy * w).sum() / w.sum() - demi), 2), round(float((xx * w).sum() / w.sum() - demi), 2)],
            round(float(S[demi, demi] - np.median(S)), 2), round(float(S[i, j] - np.median(S)), 2))


def audit_points_arbres(demi=30, groupes=20, cellule_m=1000, n_min_cellule=400):
    """Les points du shapefile (une position par arbre, communes aux trois dates) servent de repères indépendants :
    image moyenne de luminance autour des arbres SAINS (is.infect = False, a priori présents aux trois dates).
    Le houppier forme une tache sombre ; sa position dans l'image moyenne donne, par année, l'écart entre le point
    et l'arbre visible. Incertitude : 20 sous-groupes aléatoires disjoints ; variabilité spatiale : cellules de 1 km."""
    import geopandas as gpd
    import rasterio
    from scipy.spatial import cKDTree
    g = gpd.read_file(RAW / "vector_data" / "pts_OQDS.shp")
    xy_tous = np.c_[g.geometry.x, g.geometry.y]
    dist, _ = cKDTree(xy_tous).query(xy_tous, k=2)
    espacement = {"plus_proche_voisin_median_m": round(float(np.median(dist[:, 1])), 2),
                  "p10_m": round(float(np.percentile(dist[:, 1], 10)), 2), "p90_m": round(float(np.percentile(dist[:, 1], 90)), 2)}
    g = g[~g["is.infect"]]
    with rasterio.open(chemin(2019)) as s:
        T = s.transform
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
    cols, rows = ~T * (x, y)
    rows, cols = np.floor(rows + 1e-4).astype(int), np.floor(cols + 1e-4).astype(int)
    rng = np.random.default_rng(GRAINE)
    grp = rng.integers(0, groupes, len(rows))
    cel = ((x // cellule_m).astype(int) * 10000 + (y // cellule_m).astype(int))
    cels = np.unique(cel)
    out = {"espacement_plantation": espacement, "arbres_sains": int(len(rows)), "par_annee": {}, "cellules": {}}
    moyennes = {}
    n = 2 * demi + 1
    for an in ANNEES:
        with rasterio.open(chemin(an)) as s:
            a = s.read()
        H, W = a.shape[1:]
        acc_g = np.zeros((groupes, n, n)); k_g = np.zeros(groupes)
        acc_c = {c: np.zeros((n, n)) for c in cels}; k_c = {c: 0 for c in cels}
        for r, c, gg, cc in zip(rows, cols, grp, cel):
            if r < demi or c < demi or r >= H - demi or c >= W - demi:
                continue
            win = a[:, r - demi:r + demi + 1, c - demi:c + demi + 1]
            if (win == 0).all(0).any():
                continue
            L = luminance(win)
            acc_g[gg] += L; k_g[gg] += 1
            acc_c[cc] += L; k_c[cc] += 1
        del a
        M = acc_g.sum(0) / k_g.sum()
        moyennes[an] = M
        pos, centre, minimum = _tache(M, demi)
        sous = np.array([_tache(acc_g[q] / max(k_g[q], 1), demi)[0] for q in range(groupes)])
        out["par_annee"][an] = {"arbres": int(k_g.sum()), "tache_px": pos, "contraste_au_point": centre, "contraste_tache": minimum,
                                "ecart_type_sous_groupes_px": [round(float(sous[:, 0].std(ddof=1)), 2), round(float(sous[:, 1].std(ddof=1)), 2)],
                                "erreur_type_px": [round(float(sous[:, 0].std(ddof=1) / math.sqrt(groupes)), 3),
                                                   round(float(sous[:, 1].std(ddof=1) / math.sqrt(groupes)), 3)]}
        for c in cels:
            if k_c[c] >= n_min_cellule:
                p_, ce, mi = _tache(acc_c[c] / k_c[c], demi)
                out["cellules"].setdefault(str(c), {"x_km": int(c // 10000), "y_km": int(c % 10000)})
                out["cellules"][str(c)][str(an)] = {"arbres": int(k_c[c]), "tache_px": p_, "contraste_au_point": ce, "contraste_tache": mi}
    for a_, b_ in PAIRES:
        pa, pb = out["par_annee"][a_]["tache_px"], out["par_annee"][b_]["tache_px"]
        out[f"{a_}_vers_{b_}_px"] = [round(pb[0] - pa[0], 2), round(pb[1] - pa[1], 2)]
    return out, moyennes


# ============================================================================ E. G5 et fond noir
def audit_g5(n=40):
    import geopandas as gpd
    import rasterio
    from rasterio.windows import Window
    from olv6_inference import REG_WIN, gray, phase_shift
    g = gpd.read_file(RAW / "vector_data" / "pts_OQDS.shp").sample(4000, random_state=GRAINE + 1)
    res = []
    with rasterio.open(chemin(2019)) as s19, rasterio.open(chemin(2021)) as s21:
        T = s19.transform
        for x, y in zip(g.geometry.x, g.geometry.y):
            c, r = ~T * (x, y)
            r, c = int(r) - REG_WIN // 2, int(c) - REG_WIN // 2
            if r < 0 or c < 0 or r + REG_WIN > s19.height or c + REG_WIN > s19.width:
                continue
            w = Window(c, r, REG_WIN, REG_WIN)
            a, b = s19.read(window=w), s21.read(window=w)
            m = (a == 0).all(0) | (b == 0).all(0)
            if not (0.2 < m.mean() < 0.6):          # fenêtres avec bords de masque, comme la plupart des blocs G5
                continue
            A, B = gray(a[None].astype(np.float32))[0], gray(b[None].astype(np.float32))[0]
            dy0, dx0, p0 = phase_shift(A[None], B[None])      # vérifié sur décalage synthétique : renvoie tardive − ancienne
            Am, Bm = A.copy(), B.copy()
            Am[m] = A[~m].mean(); Bm[m] = B[~m].mean()
            dy1, dx1, p1 = phase_shift(Am[None], Bm[None])
            res.append({"part_fond": round(float(m.mean()), 3),
                        "g5_fond_inclus_d": [round(float(dy0[0]), 2), round(float(dx0[0]), 2)], "g5_fond_inclus_pic": round(float(p0[0]), 3),
                        "g5_fond_neutralise_d": [round(float(dy1[0]), 2), round(float(dx1[0]), 2)], "g5_fond_neutralise_pic": round(float(p1[0]), 3)})
            if len(res) >= n:
                break
    f = pd.DataFrame(res)
    nrm = lambda col: f[col].map(lambda v: math.hypot(*v))  # noqa: E731
    return {"fenetres": len(f), "convention": "d = tardive − ancienne (px), signe vérifié sur décalage synthétique",
            "fond_inclus_norme_mediane_px": round(float(nrm("g5_fond_inclus_d").median()), 2),
            "fond_inclus_pic_median": round(float(f.g5_fond_inclus_pic.median()), 3),
            "fond_neutralise_norme_mediane_px": round(float(nrm("g5_fond_neutralise_d").median()), 2),
            "fond_neutralise_d_median": [round(float(f.g5_fond_neutralise_d.map(lambda v: v[0]).median()), 2),
                                         round(float(f.g5_fond_neutralise_d.map(lambda v: v[1]).median()), 2)],
            "fond_neutralise_pic_median": round(float(f.g5_fond_neutralise_pic.median()), 3), "detail": res}


# ============================================================================ D bis. structure et conséquences
def structure_cellules(P):
    """Décalages par cellule (vers 2020 et 2021, relatifs à 2019) : amplitude, direction principale (ACP), ajustement plan."""
    out = {}
    for an in (2020, 2021):
        d = []
        for k, v in P["cellules"].items():
            if "2019" in v and str(an) in v:
                d.append([v[str(an)]["tache_px"][0] - v["2019"]["tache_px"][0], v[str(an)]["tache_px"][1] - v["2019"]["tache_px"][1],
                          v[str(an)]["contraste_tache"], int(k) // 10000, int(k) % 10000])
        d = np.array(d, dtype=float)
        if len(d) < 4:
            continue
        D = d[:, :2]
        c = D - D.mean(0)
        val, vec = np.linalg.eigh(np.cov(c.T))
        axe = vec[:, -1] * (1 if vec[0, -1] <= 0 else -1)
        X = np.c_[np.ones(len(d)), d[:, 3] - d[:, 3].mean(), d[:, 4] - d[:, 4].mean()]
        coef = [np.linalg.lstsq(X, D[:, q], rcond=None)[0] for q in (0, 1)]
        resid = [D[:, q] - X @ coef[q] for q in (0, 1)]
        nrm = np.hypot(D[:, 0], D[:, 1])
        out[str(an)] = {"cellules": int(len(d)), "norme_min_px": round(float(nrm.min()), 1),
                        "norme_mediane_px": round(float(np.median(nrm)), 1), "norme_max_px": round(float(nrm.max()), 1),
                        "moyenne_px": [round(float(D[:, 0].mean()), 2), round(float(D[:, 1].mean()), 2)],
                        "axe_principal_ligne_colonne": [round(float(axe[0]), 3), round(float(axe[1]), 3)],
                        "part_variance_axe_principal": round(float(val[-1] / val.sum()), 3),
                        "ecart_type_perpendiculaire_px": round(float(math.sqrt(max(val[0], 0))), 2),
                        "ecart_type_le_long_axe_px": round(float(math.sqrt(val[-1])), 2),
                        "plan_pente_px_par_km_est": [round(float(coef[0][1]), 2), round(float(coef[1][1]), 2)],
                        "plan_pente_px_par_km_nord": [round(float(coef[0][2]), 2), round(float(coef[1][2]), 2)],
                        "plan_residu_ecart_type_px": [round(float(resid[0].std()), 2), round(float(resid[1].std()), 2)],
                        "detail": [{"cellule_km": [int(r[3]), int(r[4])], "d_px": [round(float(r[0]), 2), round(float(r[1]), 2)],
                                    "contraste_tache": round(float(r[2]), 1)} for r in d]}
    return out


def accord_tuiles_points(df, P, pre="lum_2019_2021"):
    """Méthode B (tuiles, image contre image) vs méthode D (points d'arbres) dans la même cellule de 1 km."""
    ok = df[f"{pre}_fiable"]
    cel = (df.x_centre // 1000).astype(int) * 10000 + (df.y_centre // 1000).astype(int)
    lignes = []
    for k, sous in df[ok].groupby(cel[ok]):
        v = P["cellules"].get(str(k))
        if not v or "2019" not in v or "2021" not in v or len(sous) < 3:
            continue
        dp = [v["2021"]["tache_px"][q] - v["2019"]["tache_px"][q] for q in (0, 1)]
        dt = [float(sous[f"{pre}_dl"].median()), float(sous[f"{pre}_dc"].median())]
        lignes.append({"cellule": int(k), "tuiles": int(len(sous)), "tuiles_d_px": [round(dt[0], 2), round(dt[1], 2)],
                       "points_d_px": [round(dp[0], 2), round(dp[1], 2)], "ecart_px": round(math.hypot(dt[0] - dp[0], dt[1] - dp[1]), 2)})
    e = np.array([x["ecart_px"] for x in lignes])
    return {"cellules": len(lignes), "ecart_median_px": round(float(np.median(e)), 2) if len(e) else None,
            "part_ecart_inf_3px": round(float((e < 3).mean()), 3) if len(e) else None, "detail": lignes}


def diagnostic_predictions(P):
    """DIAGNOSTIC EXPLORATOIRE (pas une métrique officielle) : les scores DÉJÀ produits à l'Étape 1 sur le test
    (test_predictions.csv, lus sans modification) dépendent-ils de l'amplitude du décalage local 2019→2021 ?"""
    import geopandas as gpd
    from scipy.stats import spearmanr
    f = ROOT / "outputs" / "runs" / "improved_v1" / "results" / "test_predictions.csv"
    if not f.exists():
        return None
    t = pd.read_csv(f)
    g = gpd.read_file(RAW / "vector_data" / "pts_OQDS.shp")[["fid", "geometry"]]
    g["cellule"] = (g.geometry.x // 1000).astype(int) * 10000 + (g.geometry.y // 1000).astype(int)
    t = t.merge(g[["fid", "cellule"]], left_on="tree_id", right_on="fid", how="left")
    norme = {}
    for k, v in P["cellules"].items():
        if "2019" in v and "2021" in v:
            norme[int(k)] = math.hypot(v["2021"]["tache_px"][0] - v["2019"]["tache_px"][0], v["2021"]["tache_px"][1] - v["2019"]["tache_px"][1])
    t["decalage_px"] = t.cellule.map(norme)
    t = t.dropna(subset=["decalage_px"])
    seuil = 0.718514
    sains = t[t.y_true == 0]
    agg = t.groupby("cellule").agg(decalage_px=("decalage_px", "first"), arbres=("y_true", "size"), positifs=("y_true", "sum"))
    agg["score_moyen_sains"] = sains.groupby("cellule").score_ensemble.mean()
    agg["part_sains_au_dessus_seuil"] = sains.groupby("cellule").score_ensemble.apply(lambda s: float((s >= seuil).mean()))
    agg = agg[agg.arbres - agg.positifs >= 50]
    if len(agg) >= 5:
        rho, pv = spearmanr(agg.decalage_px, agg.score_moyen_sains)
        rho2, pv2 = spearmanr(agg.decalage_px, agg.part_sains_au_dessus_seuil)
    else:
        rho = pv = rho2 = pv2 = float("nan")
    return {"avertissement": "diagnostic exploratoire sur les prédictions existantes ; aucune métrique officielle recalculée",
            "arbres_test_avec_cellule": int(len(t)), "cellules_50_sains": int(len(agg)),
            "spearman_decalage_vs_score_moyen_sains": [round(float(rho), 3), round(float(pv), 4)],
            "spearman_decalage_vs_part_sains_au_dessus_seuil": [round(float(rho2), 3), round(float(pv2), 4)],
            "detail": [{"cellule": int(k), "decalage_px": round(float(r.decalage_px), 2), "arbres": int(r.arbres),
                        "positifs": int(r.positifs), "score_moyen_sains": round(float(r.score_moyen_sains), 4),
                        "part_sains_au_dessus_seuil": round(float(r.part_sains_au_dessus_seuil), 4)} for k, r in agg.iterrows()]}


# ============================================================================ figures
def figures(df, moyennes, P, pre="lum_2019_2021"):
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.windows import Window
    from scipy import ndimage
    FIG.mkdir(parents=True, exist_ok=True)
    for f in FIG.glob("repere_*.png"):
        f.unlink()
    pts = gpd.read_file(RAW / "vector_data" / "pts_OQDS.shp")
    px, py = pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy()
    # 1. repères : 2019 | 2021 même fenêtre (avant) | 2021 décalée de l'estimation de la tuile (après)
    #    en niveaux de gris ; contours forts de 2019 en rouge ; points d'arbres du shapefile en cyan
    sel = df[df.repere & df[f"{pre}_fiable"]].sort_values(f"{pre}_pic", ascending=False)
    sel = sel.iloc[np.linspace(0, len(sel) - 1, min(8, len(sel))).astype(int)] if len(sel) else sel
    noms = []
    with rasterio.open(chemin(2019)) as s19, rasterio.open(chemin(2021)) as s21:
        T = s19.transform
        for k, (_, t) in enumerate(sel.iterrows()):
            r, c = int(t.ligne), int(t.colonne)
            dl, dc = int(round(t[f"{pre}_dl"])), int(round(t[f"{pre}_dc"]))
            a = s19.read(window=Window(c, r, TUILE, TUILE))
            b = s21.read(window=Window(c, r, TUILE, TUILE))
            bs = s21.read(window=Window(c + dc, r + dl, TUILE, TUILE))
            La = luminance(a)
            va = ~fond(a, 2)
            g = gradient(np.where(va, La, La[va].mean()), 1.5)
            cont = (g > np.percentile(g[va], 90)) & va
            cont = cont & ~ndimage.binary_erosion(cont)          # bord des zones de fort gradient : trait fin
            cc_, rr_ = ~T * (px, py)
            dedans = (rr_ >= r) & (rr_ < r + TUILE) & (cc_ >= c) & (cc_ < c + TUILE)
            fig, ax = plt.subplots(1, 3, figsize=(16, 5.8))
            for x_, im, tt in zip(ax, (a, b, bs), ("2019", "2021, même fenêtre (AVANT)", f"2021 décalée de d = ({dl}, {dc}) px (APRÈS)")):
                x_.imshow(luminance(im), cmap="gray", vmin=0, vmax=255)
                yy, xx = np.nonzero(cont)
                x_.scatter(xx, yy, s=1.2, c="red", alpha=0.7, linewidths=0)
                x_.scatter(cc_[dedans] - c, rr_[dedans] - r, s=7, facecolors="none", edgecolors="cyan", linewidths=0.6)
                x_.set_title(tt); x_.set_xticks([]); x_.set_yticks([])
            fig.suptitle(f"Tuile ({r}, {c}) — rouge : contours 2019 — cyan : points d'arbres du shapefile — "
                         f"NCC masquée : pic {t[f'{pre}_pic']:.2f}, second {t[f'{pre}_second']:.2f}, à décalage nul {t[f'{pre}_nul']:.2f}",
                         fontsize=10)
            plt.tight_layout()
            nom = f"repere_{k + 1}_l{r}_c{c}.png"
            plt.savefig(FIG / nom, dpi=80); plt.close(); noms.append(nom)
    # 2. carte des décalages : tuiles (luminance, fiables) et cellules de 1 km (points d'arbres)
    with rasterio.open(chemin(2019)) as s:
        f = 16
        ap = s.read(out_shape=(3, s.height // f, s.width // f))
        T = s.transform
    fig, ax = plt.subplots(figsize=(14, 9.5))
    ax.imshow(np.moveaxis(ap, 0, -1))
    ok = df[df[f"{pre}_fiable"]]
    ax.quiver((ok.colonne + TUILE / 2) / f, (ok.ligne + TUILE / 2) / f, ok[f"{pre}_dc"], -ok[f"{pre}_dl"],
              color="yellow", scale=300, width=0.0016, label="tuiles (NCC masquée, luminance)")
    for k, v in P["cellules"].items():
        if "2019" in v and "2021" in v:
            k = int(k)
            cx, cy = (k // 10000) * 1000 + 500, (k % 10000) * 1000 + 500
            cc_, rr_ = ~T * (cx, cy)
            d = [v["2021"]["tache_px"][q] - v["2019"]["tache_px"][q] for q in (0, 1)]
            ax.quiver(cc_ / f, rr_ / f, d[1], -d[0], color="red", scale=300, width=0.004)
    ax.quiver([], [], [], [], color="red", label="cellules 1 km (points d'arbres)")
    ax.legend(loc="lower left")
    ax.set_title("Décalage 2019 → 2021 (tardive − ancienne) : tuiles et cellules de 1 km")
    plt.tight_layout(); plt.savefig(FIG / "carte_vecteurs_2019_2021.png", dpi=70); plt.close()
    # 3. nuages de décalages par paire (luminance, tuiles fiables) + cellules
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.3))
    for x_, (a, b) in zip(ax, PAIRES):
        p = f"lum_{a}_{b}"
        for sous, coul, lab in ((df[~df.repere & df[f"{p}_fiable"]], "0.6", "tuiles vergers"),
                                (df[df.repere & df[f"{p}_fiable"]], "red", "tuiles repères")):
            x_.scatter(sous[f"{p}_dc"], sous[f"{p}_dl"], s=6, c=coul, label=lab, alpha=0.6)
        cel = [[v[str(b)]["tache_px"][q] - v[str(a)]["tache_px"][q] for q in (0, 1)]
               for v in P["cellules"].values() if str(a) in v and str(b) in v]
        if cel:
            cel = np.array(cel)
            x_.scatter(cel[:, 1], cel[:, 0], s=40, marker="x", c="blue", label="cellules 1 km (points d'arbres)")
        x_.axhline(0, c="k", lw=0.5); x_.axvline(0, c="k", lw=0.5)
        x_.set_xlim(-MARGE, MARGE); x_.set_ylim(MARGE, -MARGE); x_.set_xlabel("Δcolonne (px)"); x_.set_ylabel("Δligne (px)")
        x_.set_title(f"{a} → {b}"); x_.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "nuages_decalages.png", dpi=80); plt.close()
    # 4. image moyenne autour des points d'arbres
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.2))
    for x_, an in zip(ax, ANNEES):
        M = moyennes[an]; d = (M.shape[0] - 1) // 2
        x_.imshow(M, cmap="gray"); x_.axhline(d, c="c", lw=0.6); x_.axvline(d, c="c", lw=0.6)
        x_.set_title(f"{an} : luminance moyenne autour de\n{P['par_annee'][an]['arbres']} arbres sains (centre = point)", fontsize=10)
    plt.tight_layout(); plt.savefig(FIG / "points_arbres_image_moyenne.png", dpi=80); plt.close()
    return noms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapide", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    R = {"convention": "d = (Δligne, Δcolonne) = position tardive − position ancienne, px de 0,5 m ; "
                       "Δest = 0,5·Δcolonne, Δnord = −0,5·Δligne",
         "parametres": {"tuile_px": TUILE, "marge_recherche_px": MARGE, "pas_px": PAS, "pic_min": PIC_MIN,
                        "ratio_second_pic_min": RATIO_MIN, "exclusion_second_pic_px": EXCL, "auto_similarite_max_repere": AUTOSIM_MAX,
                        "rapide": a.rapide}}
    print("A. métadonnées", flush=True)
    R["metadonnees"] = audit_metadonnees()
    print("B. tuiles", flush=True)
    df, R["tuiles"] = mesurer_tuiles(a.rapide)
    df.to_csv(OUT / "mesures.csv", index=False)
    R["syntheses"] = {}
    for x, y in PAIRES:
        for nom in ("grad", "lum"):
            pre = f"{nom}_{x}_{y}"
            R["syntheses"][pre] = {"toutes_tuiles_fiables": synthese(df, df[f"{pre}_fiable"], pre),
                                   "reperes_fiables": synthese(df, df.repere & df[f"{pre}_fiable"], pre),
                                   "vergers_fiables": synthese(df, ~df.repere & df[f"{pre}_fiable"], pre),
                                   "part_tuiles_fiables": round(float(df[f"{pre}_fiable"].mean()), 3)}
    R["spatial_reperes_grad_2019_2021"] = analyse_spatiale(df, df.repere & df.grad_2019_2021_fiable, "grad_2019_2021")
    R["spatial_toutes_grad_2019_2021"] = analyse_spatiale(df, df.grad_2019_2021_fiable, "grad_2019_2021")
    # stabilité entre méthodes (même tuile, luminance vs gradients)
    m = df.grad_2019_2021_fiable & df.lum_2019_2021_fiable
    R["accord_lum_grad_2019_2021"] = {"n": int(m.sum()), "part_ecart_inf_1px": round(float(
        (np.hypot(df.grad_2019_2021_dl - df.lum_2019_2021_dl, df.grad_2019_2021_dc - df.lum_2019_2021_dc)[m] < 1).mean()), 3) if m.any() else None}
    # C. transitivité
    R["transitivite"] = {}
    for nom in ("lum", "grad"):
        m = df[f"{nom}_2019_2020_fiable"] & df[f"{nom}_2020_2021_fiable"] & df[f"{nom}_2019_2021_fiable"]
        e = np.hypot(df[f"{nom}_2019_2020_dl"] + df[f"{nom}_2020_2021_dl"] - df[f"{nom}_2019_2021_dl"],
                     df[f"{nom}_2019_2020_dc"] + df[f"{nom}_2020_2021_dc"] - df[f"{nom}_2019_2021_dc"])
        R["transitivite"][nom] = {"n": int(m.sum()), "ecart_median_px": round(float(e[m].median()), 3) if m.any() else None,
                                  "part_ecart_inf_1px": round(float((e[m] < 1).mean()), 3) if m.any() else None,
                                  "n_reperes": int((m & df.repere).sum()),
                                  "ecart_median_reperes_px": round(float(e[m & df.repere].median()), 3) if (m & df.repere).any() else None}
    # netteté (résolution effective)
    R["nettete_mediane"] = {an: round(float(df[f"nettete_{an}"].median()), 4) for an in ANNEES}
    print("D. points d'arbres", flush=True)
    R["points_arbres"], moyennes = audit_points_arbres()
    R["points_arbres"]["structure_spatiale"] = structure_cellules(R["points_arbres"])
    R["accord_tuiles_points"] = accord_tuiles_points(df, R["points_arbres"])
    R["diagnostic_predictions_existantes"] = diagnostic_predictions(R["points_arbres"])
    lignes = []
    for k, v in sorted(R["points_arbres"]["cellules"].items()):
        L = {"cellule_x_km": int(k) // 10000, "cellule_y_km": int(k) % 10000}
        for an in ANNEES:
            if str(an) in v:
                L[f"arbres_{an}"] = v[str(an)]["arbres"]
                L[f"tache_dl_{an}"], L[f"tache_dc_{an}"] = v[str(an)]["tache_px"]
                L[f"contraste_tache_{an}"] = v[str(an)]["contraste_tache"]
        lignes.append(L)
    pd.DataFrame(lignes).to_csv(OUT / "mesures_cellules_points_arbres.csv", index=False)
    print("E. G5", flush=True)
    R["g5"] = audit_g5()
    print("figures", flush=True)
    R["figures_reperes"] = figures(df, moyennes, R["points_arbres"])
    R["duree_s"] = round(time.time() - t0, 1)
    (OUT / "resultats.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"→ {OUT}  ({R['duree_s']} s)")


if __name__ == "__main__":
    main()
