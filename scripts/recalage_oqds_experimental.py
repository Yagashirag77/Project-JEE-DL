"""OLV-6 — Phase 2.6 : étude de faisabilité d'une correction géométrique des rasters OQDS 2020 / 2021 vers 2019.

    python scripts/recalage_oqds_experimental.py mesurer    # mesures denses de décalage (images seules) → cache CSV
    python scripts/recalage_oqds_experimental.py comparer   # modèles de champ, validation croisée, validation par points
    python scripts/recalage_oqds_experimental.py tout

LECTURE SEULE : aucun raster n'est écrit ni modifié ; les images « corrigées » n'existent qu'en mémoire, échantillonnées
autour des points de validation. Aucun modèle n'est chargé, aucune étiquette (is.infect, year, target) n'est lue.

Protocole (séparation stricte) :
  1. ESTIMATION du champ de déplacement : uniquement des appariements image contre image (2019 ↔ 2020/2021), sur des tuiles
     sans fond noir (NCC masquée de l'audit), filtrées contre la périodicité. Ni points d'arbres, ni étiquettes.
  2. CHOIX des hyperparamètres : validation croisée spatiale par groupes de 500 m sur les TUILES (images seules).
  3. VALIDATION INDÉPENDANTE : géométrie des points d'arbres du shapefile (calés sur 2019, cf. audit), jamais utilisée
     pour ajuster. Pas d'étiquette : tous les points sont utilisés (≈ 97 % sains). Les points des blocs du TEST historique
     sont rapportés séparément.
Critères d'acceptation, fixés AVANT les résultats (constantes CRITERES ci-dessous).

Convention : d = (Δligne, Δcolonne) = position dans l'image tardive − position dans 2019 (px de 0,5 m). Corriger 2021
vers la géométrie de 2019 = lire 2021 en p + d(p).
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
import audit_recalage_oqds as au  # noqa: E402  (estimateurs de l'audit, réutilisés sans modification)

OUT = ROOT / "outputs" / "recalage_oqds_experimental"
FIG = OUT / "figures"
CACHE = OUT / "cache_mesures_denses.csv"
X0, Y0, RES = 706165.0, 4513574.0, 0.5
TUILE, PAS, MARGE = 160, 128, 32          # tuiles de 80 m tous les 64 m, recherche ±32 px (16 m)
PAIRES = ((2019, 2021), (2019, 2020), (2020, 2021))
PIC_MIN, RATIO_MIN, AUTOSIM_MAX = 0.5, 1.2, 0.6
GROUPE_CV_M = 500.0
GRAINE = 20261126
N_POINTS_VALIDATION = 30000
DEMI = 20                                  # fenêtre 41 × 41 px autour des points

CRITERES = {
    "cv_mediane_max_px": 1.0,              # erreur de prédiction médiane sur tuiles tenues à l'écart (0,5 m)
    "cv_p90_max_px": 2.0,                  # 90 % des erreurs ≤ 1 m
    "points_residu_global_max_px": 1.0,    # tache du houppier en 2021 corrigée vs 2019
    "points_part_cellules_residu_inf_1_5px_min": 0.8,
    "couverture_points_min": 0.9,          # part des points pour lesquels la méthode fournit une correction
}


# ============================================================================ 1. mesures denses (images seules)
def mesurer():
    import rasterio
    from rasterio.windows import Window
    gthr = au.seuil_gradient_global()
    srcs = {an: rasterio.open(au.chemin(an)) for an in (2019, 2020, 2021)}
    H, W = srcs[2019].height, srcs[2019].width
    origines = [(r, c) for r in range(MARGE, H - TUILE - MARGE, PAS) for c in range(MARGE, W - TUILE - MARGE, PAS)]
    lignes, t0 = [], time.time()
    cen = (slice(MARGE, MARGE + TUILE),) * 2
    for k, (r, c) in enumerate(origines):
        w = Window(c - MARGE, r - MARGE, TUILE + 2 * MARGE, TUILE + 2 * MARGE)
        im = {an: s.read(window=w) for an, s in srcs.items()}
        val = {an: ~au.fond(im[an]) for an in im}
        if any(val[an][cen].mean() < 0.5 for an in im):
            continue
        L = {an: au.luminance(im[an]) for an in im}
        L0 = np.where(val[2019], L[2019], L[2019][val[2019]].mean())
        g0 = au.gradient(L0)[cen]
        v0 = val[2019][cen]
        fort = (g0 > gthr) & v0
        veg = au.exg(im[2019][:, cen[0], cen[1]]) > 10
        ligne = {"ligne": r, "colonne": c, "x": X0 + (c + TUILE / 2) * RES, "y": Y0 - (r + TUILE / 2) * RES,
                 "part_parcelle": round(float(v0.mean()), 3),
                 "part_contours_non_vegetaux": round(float((fort & ~veg).sum() / v0.sum()), 4),
                 "auto_similarite_gradient": round(au.auto_similarite(np.where(v0, g0, g0[v0].mean())), 3)}
        for a, b in PAIRES:
            p = au.pic(au.ncc_masquee(L[a][cen], val[a][cen], L[b], val[b]))
            for kk in ("dl", "dc", "pic", "second", "nul", "au_bord"):
                v = p[kk]
                ligne[f"{a}_{b}_{kk}"] = round(float(v), 4) if not isinstance(v, bool) else v
        lignes.append(ligne)
        if k % 1000 == 0:
            print(f"  {k}/{len(origines)} positions, {len(lignes)} tuiles, {time.time() - t0:.0f} s", flush=True)
    for s in srcs.values():
        s.close()
    df = pd.DataFrame(lignes)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, index=False)
    print(f"→ {CACHE} ({len(df)} tuiles, {time.time() - t0:.0f} s)")


def fiables(df, a, b):
    """Tuiles utilisables : pic net, non ambigu, non au bord, et pas de trame dominante (anti-périodicité)."""
    p = f"{a}_{b}"
    return ((df[f"{p}_pic"] >= PIC_MIN) & (df[f"{p}_pic"] >= RATIO_MIN * df[f"{p}_second"]) & ~df[f"{p}_au_bord"].astype(bool)
            & (df.auto_similarite_gradient < AUTOSIM_MAX))


# ============================================================================ 2. modèles de champ
class Modele:
    """fit(X (n,2) en km, D (n,2) px) ; predict(Xq) → (m,2) px, NaN = pas de correction possible à cet endroit."""
    nom = "?"
    parametre = None

    def fit(self, X, D):
        raise NotImplementedError

    def predict(self, Xq):
        raise NotImplementedError


class AucuneCorrection(Modele):
    nom = "M0_aucune_correction"

    def fit(self, X, D):
        return self

    def predict(self, Xq):
        return np.zeros((len(Xq), 2))


class Translation(Modele):
    nom = "M1_translation_globale"

    def fit(self, X, D):
        self.t = np.median(D, 0)
        return self

    def predict(self, Xq):
        return np.repeat(self.t[None], len(Xq), 0)


def _irls_affine(A, D, w=None, it=10):
    """Moindres carrés pondérés robustes (Huber, seuil 1,5 px) ; A (n,k)."""
    w0 = np.ones(len(A)) if w is None else w
    coef = np.zeros((A.shape[1], 2))
    ww = w0.copy()
    for _ in range(it):
        Aw = A * ww[:, None]
        coef = np.linalg.lstsq(Aw.T @ A + 1e-6 * np.eye(A.shape[1]), Aw.T @ D, rcond=None)[0]
        r = np.hypot(*(D - A @ coef).T)
        ww = w0 * np.where(r <= 1.5, 1.0, 1.5 / np.maximum(r, 1e-9))
    return coef


class AffineGlobale(Modele):
    nom = "M2_affine_globale"

    def fit(self, X, D):
        self.m = X.mean(0)
        self.coef = _irls_affine(np.c_[np.ones(len(X)), X - self.m], D)
        return self

    def predict(self, Xq):
        return np.c_[np.ones(len(Xq)), Xq - self.m] @ self.coef


class Blocs(Modele):
    """Recalage par blocs : médiane des tuiles du bloc carré ; NaN si < n_min tuiles (zone non corrigible)."""
    nom = "M3_blocs"

    def __init__(self, taille_m=500.0, n_min=3):
        self.parametre, self.n_min = taille_m, n_min

    def _cle(self, X):
        k = np.floor(X * 1000 / self.parametre).astype(int)
        return k[:, 0] * 100000 + k[:, 1]

    def fit(self, X, D):
        cle = self._cle(X)
        self.table = {}
        for c in np.unique(cle):
            m = cle == c
            if m.sum() >= self.n_min:
                self.table[c] = np.median(D[m], 0)
        return self

    def predict(self, Xq):
        return np.array([self.table.get(c, (np.nan, np.nan)) for c in self._cle(Xq)], dtype=float)


class AffineLocale(Modele):
    """Affine locale pondérée (noyau gaussien de largeur h km), robuste ; NaN si < 6 tuiles « effectives »."""
    nom = "M4_affine_locale"

    def __init__(self, h_km=0.3):
        self.parametre = h_km

    def fit(self, X, D):
        self.X, self.D = X, D
        return self

    def predict(self, Xq):
        out = np.full((len(Xq), 2), np.nan)
        h = self.parametre
        for i0 in range(0, len(Xq), 2000):
            q = Xq[i0:i0 + 2000]
            d2 = ((q[:, None, :] - self.X[None]) ** 2).sum(-1)
            W = np.exp(-d2 / (2 * h * h))
            for j in range(len(q)):
                w = W[j]
                if w.sum() ** 2 / max((w ** 2).sum(), 1e-12) < 6:      # taille effective
                    continue
                sel = w > 1e-4 * w.max()
                A = np.c_[np.ones(sel.sum()), self.X[sel] - q[j]]
                out[i0 + j] = _irls_affine(A, self.D[sel], w[sel], it=4)[0]
        return out


class ChampRBF(Modele):
    """Champ de déplacement régulier : spline plaque mince lissée (scipy RBFInterpolator), une par composante."""
    nom = "M5_champ_regulier_tps"

    def __init__(self, lissage=1.0, rayon_max_km=0.3):
        self.parametre, self.rayon = lissage, rayon_max_km

    def fit(self, X, D):
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial import cKDTree
        self.f = RBFInterpolator(X, D, kernel="thin_plate_spline", smoothing=self.parametre)
        self.arbre = cKDTree(X)
        return self

    def predict(self, Xq):
        out = np.vstack([self.f(Xq[i:i + 20000]) for i in range(0, len(Xq), 20000)]) if len(Xq) else np.zeros((0, 2))
        dist, _ = self.arbre.query(Xq)
        out[dist > self.rayon] = np.nan            # pas d'extrapolation loin des mesures
        return out


class ChampAxe(ChampRBF):
    """Champ contraint par la physique observée (audit) : déplacement le long d'un axe fixe (ACP sur l'apprentissage),
    amplitude interpolée (TPS lissée) ; composante perpendiculaire = médiane globale."""
    nom = "M6_champ_axe_fixe"

    def fit(self, X, D):
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial import cKDTree
        c = D - np.median(D, 0)
        val, vec = np.linalg.eigh(np.cov(c.T))
        self.u, self.v = vec[:, -1], vec[:, 0]
        a, b = D @ self.u, D @ self.v
        self.b = np.median(b)
        self.f = RBFInterpolator(X, a[:, None], kernel="thin_plate_spline", smoothing=self.parametre)
        self.arbre = cKDTree(X)
        return self

    def predict(self, Xq):
        a = np.concatenate([self.f(Xq[i:i + 20000])[:, 0] for i in range(0, len(Xq), 20000)]) if len(Xq) else np.zeros(0)
        out = a[:, None] * self.u[None] + self.b * self.v[None]
        dist, _ = self.arbre.query(Xq)
        out[dist > self.rayon] = np.nan
        return out


class ChampReperes(ChampRBF):
    """Approche « points de contrôle » : TPS ajustée UNIQUEMENT sur les tuiles repères (contours non végétaux)."""
    nom = "M7_points_controle_reperes"


def candidats():
    yield AucuneCorrection(), None
    yield Translation(), None
    yield AffineGlobale(), None
    for t in (250.0, 500.0, 1000.0):
        yield Blocs(t), None
    for h in (0.07, 0.1, 0.2, 0.4):
        yield AffineLocale(h), None
    for s in (0.0, 0.01, 0.1, 1.0, 10.0):
        yield ChampRBF(s), None
    for s in (0.0, 0.01, 0.1, 1.0):
        yield ChampAxe(s), None
    for s in (0.0, 0.1, 1.0):
        yield ChampReperes(s), "reperes"


def _copie(m):
    import copy
    return copy.deepcopy(m)


# ============================================================================ 3. validation croisée spatiale (tuiles)
def validation_croisee(X, D, groupes, modele, masque_apprentissage=None):
    """Chaque groupe de 500 m est prédit par un modèle ajusté sur les autres groupes. Renvoie les prédictions hors-groupe."""
    pred = np.full_like(D, np.nan, dtype=float)
    for g in np.unique(groupes):
        test = groupes == g
        app = ~test if masque_apprentissage is None else (~test & masque_apprentissage)
        if app.sum() < 10:
            continue
        pred[test] = _copie(modele).fit(X[app], D[app]).predict(X[test])
    return pred


def resume_erreurs(D, P, pre="cv"):
    ok = np.isfinite(P).all(1)
    e = np.hypot(*(D[ok] - P[ok]).T)
    if not len(e):
        return {f"{pre}_n": 0}
    return {f"{pre}_n": int(ok.sum()), f"{pre}_couverture": round(float(ok.mean()), 3),
            f"{pre}_mediane_px": round(float(np.median(e)), 2), f"{pre}_p90_px": round(float(np.percentile(e, 90)), 2),
            f"{pre}_part_inf_1px": round(float((e < 1).mean()), 3), f"{pre}_part_inf_2px": round(float((e < 2).mean()), 3)}


def schemas_cv(X):
    """Trois schémas de validation croisée sur les tuiles (images seules) :
    - interp : 10 plis aléatoires de tuiles → interpolation à la densité réelle des mesures (usage) ;
    - g250 / g500 : groupes spatiaux de 250 m / 500 m → extrapolation sur des trous de plus en plus grands (pessimiste)."""
    rng = np.random.default_rng(GRAINE)
    out = {"interp": rng.integers(0, 10, len(X))}
    for t in (250.0, 500.0):
        k = np.floor(X * 1000 / t).astype(int)
        out[f"g{int(t)}"] = k[:, 0] * 100000 + k[:, 1]
    return out


def distance_plus_proche(Xa, Xq):
    from scipy.spatial import cKDTree
    return cKDTree(Xa).query(Xq)[0] * 1000.0     # m


BINS_M = np.array([0, 40, 70, 100, 150, 250, 400, 1e9])


def courbe_erreur_distance(X, D, modele, schemas):
    """Erreur hors pli en fonction de la distance (m) de la tuile tenue à l'écart à la tuile d'apprentissage la plus proche,
    cumulée sur les trois schémas. Sert à attribuer une incertitude à chaque arbre selon SA distance aux mesures."""
    dist, err = [], []
    for g in schemas.values():
        P = np.full_like(D, np.nan, dtype=float)
        dd = np.full(len(D), np.nan)
        for v in np.unique(g):
            te = g == v
            m = _copie(modele).fit(X[~te], D[~te])
            P[te] = m.predict(X[te])
            dd[te] = distance_plus_proche(X[~te], X[te])
        ok = np.isfinite(P).all(1)
        dist.append(dd[ok]); err.append(np.hypot(*(D[ok] - P[ok]).T))
    dist, err = np.concatenate(dist), np.concatenate(err)
    lignes = []
    for lo, hi in zip(BINS_M[:-1], BINS_M[1:]):
        m = (dist >= lo) & (dist < hi)
        if m.sum() >= 20:
            lignes.append({"distance_m": [float(lo), float(hi) if hi < 1e8 else None], "n": int(m.sum()),
                           "mediane_px": round(float(np.median(err[m])), 2), "p90_px": round(float(np.percentile(err[m], 90)), 2)})
    return lignes


def p90_selon_distance(courbe, d):
    """p90 d'erreur attendu selon la distance. Les distances plus courtes que la première classe mesurable (la CV ne
    peut pas tenir à l'écart une tuile à moins d'un pas de grille, 64 m) reçoivent la première classe : borne
    CONSERVATRICE, l'erreur croissant avec la distance sur toute la courbe."""
    out = np.full(len(d), np.nan)
    for c in courbe:
        lo, hi = c["distance_m"][0], c["distance_m"][1] or 1e9
        out[(d >= lo) & (d < hi)] = c["p90_px"]
    if courbe:
        out[d < courbe[0]["distance_m"][0]] = courbe[0]["p90_px"]
    return out


def residus_arbre_par_arbre(P, L, F, an, D, rayon=4):
    """Contrôle à l'échelle de l'arbre (sans étiquette) : autour de la position corrigée, meilleur décalage résiduel δ
    (|δ| ≤ 4 px) maximisant la NCC 32 × 32 entre 2019 et l'année corrigée. Si la correction est juste, δ ≈ 0 pour les
    arbres bien appariés (NCC max ≥ 0,6). Mesure de cohérence locale, distincte de l'ajustement du champ (tuiles de 80 m)."""
    ok = np.isfinite(D).all(1)
    best_d, best_v, v0s = [], [], []
    offs = [(i, j) for i in range(-rayon, rayon + 1) for j in range(-rayon, rayon + 1)]
    for i0 in range(0, len(P), 3000):
        sl = np.arange(i0, min(i0 + 3000, len(P)))
        sl = sl[ok[sl]]
        if not len(sl):
            continue
        r, c = P.r.to_numpy()[sl], P.c.to_numpy()[sl]
        v, f1 = fenetres(L[an], F[an], r, c, D[sl])
        w0, f0 = fenetres(L[2019], F[2019], r, c)
        bon = ~f1 & ~f0
        v, w0 = v[bon], w0[bon]
        a = w0[:, DEMI - 16:DEMI + 16, DEMI - 16:DEMI + 16].reshape(len(w0), -1)
        a = a - a.mean(1, keepdims=True)
        na = np.sqrt((a * a).sum(1)) + 1e-9
        scores = np.empty((len(a), len(offs)), dtype=np.float32)
        for k, (di, dj) in enumerate(offs):
            b = v[:, DEMI - 16 + di:DEMI + 16 + di, DEMI - 16 + dj:DEMI + 16 + dj].reshape(len(v), -1)
            b = b - b.mean(1, keepdims=True)
            scores[:, k] = (a * b).sum(1) / (na * (np.sqrt((b * b).sum(1)) + 1e-9))
        kb = scores.argmax(1)
        best_d.append(np.array(offs)[kb]); best_v.append(scores.max(1)); v0s.append(scores[:, offs.index((0, 0))])
    if not best_v:
        return {"arbres": 0}
    bd, bv = np.concatenate(best_d), np.concatenate(best_v)
    nrm = np.hypot(bd[:, 0], bd[:, 1])
    nets = bv >= 0.6
    return {"arbres": int(len(bv)), "arbres_bien_apparies_ncc_ge_0_6": int(nets.sum()),
            "part_bien_apparies": round(float(nets.mean()), 3),
            "ncc32_a_la_position_corrigee_mediane": round(float(np.median(np.concatenate(v0s))), 3),
            "residu_mediane_px": round(float(np.median(nrm[nets])), 2) if nets.any() else None,
            "residu_part_inf_1px": round(float((nrm[nets] <= 1.0).mean()), 3) if nets.any() else None,
            "residu_part_inf_2px": round(float((nrm[nets] <= 2.0 + 1e-9).mean()), 3) if nets.any() else None,
            "residu_part_au_bord_4px": round(float((np.abs(bd[nets]) == rayon).any(1).mean()), 3) if nets.any() else None,
            "residu_moyen_px": [round(float(bd[nets, 0].mean()), 2), round(float(bd[nets, 1].mean()), 2)] if nets.any() else None}


# ============================================================================ 4. validation indépendante par points d'arbres
def charger_points():
    import geopandas as gpd
    g = gpd.read_file(au.RAW / "vector_data" / "pts_OQDS.shp")[["fid", "geometry"]]   # AUCUNE étiquette lue
    s = pd.read_csv(ROOT / "data" / "processed" / "oqds_splits.csv", usecols=["tree_id", "split"])  # partition seulement
    g = g.merge(s, left_on="fid", right_on="tree_id", how="left")
    g["split"] = g.split.fillna("hors_partition")
    g = g.sample(min(N_POINTS_VALIDATION, len(g)), random_state=GRAINE)
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
    return pd.DataFrame({"x": x, "y": y, "r": (Y0 - y) / RES, "c": (x - X0) / RES, "split": g.split.to_numpy(),
                         "cellule": (x // 1000).astype(int) * 10000 + (y // 1000).astype(int)})


def charger_luminances():
    import rasterio
    L, F = {}, {}
    for an in (2019, 2020, 2021):
        with rasterio.open(au.chemin(an)) as s:
            a = s.read()
        F[an] = (a == 0).all(0)
        L[an] = au.luminance(a)
        del a
    return L, F


def fenetres(L, F, r, c, d=None):
    """Fenêtres 41 × 41 (bilinéaire) de L centrées en (r, c) + d ; None où le fond noir intervient."""
    from scipy import ndimage
    off = np.arange(-DEMI, DEMI + 1)
    rr = np.floor(r)[:, None, None] + 0.5 + off[None, :, None]     # centre du pixel du point (règle historique : floor)
    cc = np.floor(c)[:, None, None] + 0.5 + off[None, None, :]
    if d is not None:
        rr = rr + d[:, 0][:, None, None]
        cc = cc + d[:, 1][:, None, None]
    rr, cc = np.broadcast_arrays(rr, cc)
    coords = np.stack([rr.ravel() - 0.5, cc.ravel() - 0.5])
    v = ndimage.map_coordinates(L, coords, order=1, mode="constant", cval=0).reshape(rr.shape)
    f = ndimage.map_coordinates(F.view(np.uint8), np.round(coords), order=0, mode="constant", cval=1).reshape(rr.shape)
    return v, f.any((1, 2))


def tache(M):
    pos, centre, minimum = au._tache(M, DEMI)
    return pos, centre, minimum


def evaluer_points(P, L, F, an, D, ref=None):
    """D : décalage prédit (n,2) aux points (NaN = non corrigé → exclu). Image moyenne de L[an] lue en p + D, par cellule.
    Résidu = tache(an corrigée) − tache(2019) : 0 si la correction ramène les houppiers sous les points comme en 2019."""
    ok = np.isfinite(D).all(1)
    acc, n = {}, {}
    nccs = []
    for i0 in range(0, len(P), 4000):
        sl = slice(i0, i0 + 4000)
        m = ok[sl]
        if not m.any():
            continue
        r, c = P.r.to_numpy()[sl][m], P.c.to_numpy()[sl][m]
        v, fond = fenetres(L[an], F[an], r, c, D[sl][m])
        v0, fond0 = fenetres(L[2019], F[2019], r, c)
        bon = ~fond & ~fond0
        cel = P.cellule.to_numpy()[sl][m]
        spl = P.split.to_numpy()[sl][m]
        # NCC 32 × 32 arbre par arbre (2019 vs an corrigée) : qualité locale à l'échelle du patch du modèle
        a = v0[:, DEMI - 16:DEMI + 16, DEMI - 16:DEMI + 16].reshape(len(v0), -1)
        b = v[:, DEMI - 16:DEMI + 16, DEMI - 16:DEMI + 16].reshape(len(v), -1)
        a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
        ncc = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-9)
        for j in np.flatnonzero(bon):
            for k in (cel[j], "tout", f"split_{spl[j]}"):
                if k not in acc:
                    acc[k] = np.zeros((2 * DEMI + 1,) * 2); n[k] = 0
                acc[k] += v[j]; n[k] += 1
            nccs.append((spl[j], ncc[j]))
    res = {"points_corriges": int(ok.sum()), "couverture_points": round(float(ok.mean()), 3)}
    moy = {k: acc[k] / n[k] for k in acc if n[k] >= (300 if not isinstance(k, str) else 1)}
    ref = ref or {}
    for k, M in moy.items():
        pos, cen, mi = tache(M)
        res.setdefault("detail", {})[str(k)] = {"n": int(n[k]), "tache_px": pos, "contraste_au_point": cen, "contraste_tache": mi}
    if ref and "tout" in res.get("detail", {}):
        resid = []
        for k, v in res.get("detail", {}).items():
            if k.isdigit() and k in ref:
                resid.append(math.hypot(v["tache_px"][0] - ref[k]["tache_px"][0], v["tache_px"][1] - ref[k]["tache_px"][1]))
        resid = np.array(resid)
        t = res["detail"]["tout"]
        res.update({"points_residu_global_px": round(math.hypot(t["tache_px"][0] - ref["tout"]["tache_px"][0],
                                                                t["tache_px"][1] - ref["tout"]["tache_px"][1]), 2),
                    "points_contraste_au_point": t["contraste_au_point"],
                    "points_cellules": int(len(resid)),
                    "points_residu_cellule_median_px": round(float(np.median(resid)), 2) if len(resid) else None,
                    "points_part_cellules_residu_inf_1_5px": round(float((resid < 1.5).mean()), 3) if len(resid) else None})
        for s in ("train", "val", "test"):
            k = f"split_{s}"
            if k in res["detail"] and f"split_{s}" in ref:
                v = res["detail"][k]
                res[f"points_residu_{s}_px"] = round(math.hypot(v["tache_px"][0] - ref[k]["tache_px"][0],
                                                                v["tache_px"][1] - ref[k]["tache_px"][1]), 2)
    nc = pd.DataFrame(nccs, columns=["split", "ncc"])
    if len(nc):
        res["ncc32_mediane"] = round(float(nc.ncc.median()), 3)
        for s in ("train", "val", "test"):
            if (nc.split == s).any():
                res[f"ncc32_mediane_{s}"] = round(float(nc.ncc[nc.split == s].median()), 3)
    return res


# ============================================================================ 5. comparaison
def comparer():
    t0 = time.time()
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(CACHE)
    X_all = np.c_[(df.x - X0) / 1000, (Y0 - df.y) / 1000]      # km, axes (est, sud) arbitraires mais cohérents
    grp = (np.floor((df.x - X0) / GROUPE_CV_M).astype(int) * 1000 + np.floor((Y0 - df.y) / GROUPE_CV_M).astype(int)).to_numpy()
    repere = (df.part_contours_non_vegetaux >= df.part_contours_non_vegetaux.quantile(0.8)).to_numpy()
    print("chargement des luminances…", flush=True)
    L, F = charger_luminances()
    P = charger_points()
    Xp = np.c_[(P.x - X0) / 1000, (Y0 - P.y) / 1000]
    ref = evaluer_points(P, L, F, 2019, np.zeros((len(P), 2)))["detail"]   # 2019 tel quel = référence
    R = {"criteres": CRITERES, "tuiles_mesurees": int(len(df)), "reference_2019": {k: ref[k] for k in ("tout", "split_test") if k in ref},
         "paires": {}}
    lignes = []
    for a, b in ((2019, 2021), (2019, 2020)):
        p = f"{a}_{b}"
        ok = fiables(df, a, b).to_numpy()
        X, D, G = X_all[ok], np.c_[df[f"{p}_dl"], df[f"{p}_dc"]][ok], grp[ok]
        rep = repere[ok]
        info = {"tuiles_fiables": int(ok.sum()), "part_fiables": round(float(ok.mean()), 3), "tuiles_reperes_fiables": int(rep.sum())}
        # bruit de mesure : transitivité sur les tuiles fiables des trois paires
        tr = fiables(df, 2019, 2020) & fiables(df, 2020, 2021) & fiables(df, 2019, 2021)
        e = np.hypot(df["2019_2020_dl"] + df["2020_2021_dl"] - df["2019_2021_dl"], df["2019_2020_dc"] + df["2020_2021_dc"] - df["2019_2021_dc"])[tr]
        info["bruit_mesure_transitivite"] = {"n": int(tr.sum()), "mediane_px": round(float(e.median()), 3),
                                             "ecart_type_par_mesure_estime_px": round(float(np.median(e) / math.sqrt(3) * 1.2), 3)}
        print(f"== {p} : {ok.sum()} tuiles fiables ({rep.sum()} repères)", flush=True)
        schemas = schemas_cv(X)
        # distances « d'usage » (points → tuile fiable la plus proche) vs distances testées par chaque schéma de CV
        dp = distance_plus_proche(X, Xp)
        info["distance_points_a_la_tuile_la_plus_proche_m"] = {"mediane": round(float(np.median(dp)), 1),
                                                                "p90": round(float(np.percentile(dp, 90)), 1),
                                                                "p99": round(float(np.percentile(dp, 99)), 1)}
        info["distance_testee_par_schema_m"] = {}
        for nom_s, g in schemas.items():
            dd = np.concatenate([distance_plus_proche(X[g != v], X[g == v]) for v in np.unique(g)])
            info["distance_testee_par_schema_m"][nom_s] = {"mediane": round(float(np.median(dd)), 1), "p90": round(float(np.percentile(dd, 90)), 1)}
        meilleurs = {}
        for modele, restriction in candidats():
            masque = rep if restriction == "reperes" else None
            ligne = {"paire": p, "methode": modele.nom, "parametre": modele.parametre,
                     "donnees_ajustement": "tuiles repères" if restriction else ("aucune" if isinstance(modele, AucuneCorrection) else "toutes tuiles fiables"),
                     "applicable_donnees_actuelles": True}
            for nom_s, g in schemas.items():
                ligne.update(resume_erreurs(D, validation_croisee(X, D, g, modele, masque), f"cv_{nom_s}"))
            lignes.append(ligne)
            # paramètre retenu par méthode : CV d'interpolation (densité d'usage), p90 puis médiane, couverture ≥ 0,9.
            # (Le protocole initial prévoyait la CV par groupes de 500 m ; elle ne peut pas évaluer des blocs ≤ 500 m et
            #  mesure une extrapolation éloignée de l'usage — changement documenté dans le rapport.)
            score = (ligne.get("cv_interp_p90_px", 99) if ligne.get("cv_interp_couverture", 0) >= 0.9 else 99, ligne.get("cv_interp_mediane_px", 99))
            if modele.nom not in meilleurs or score < meilleurs[modele.nom][0]:
                meilleurs[modele.nom] = (score, modele, masque, ligne)
            print(f"   {modele.nom:32s} {str(modele.parametre):>7s}  interp {ligne.get('cv_interp_mediane_px')} / {ligne.get('cv_interp_p90_px')}"
                  f"  g500 {ligne.get('cv_g500_mediane_px')} / {ligne.get('cv_g500_p90_px')} px", flush=True)
        # validation indépendante par points, méthode par méthode (paramètre retenu sur tuiles uniquement)
        info["validation_points"] = {}
        for nom, (score, modele, masque, ligne) in meilleurs.items():
            m = _copie(modele).fit(X if masque is None else X[masque], D if masque is None else D[masque])
            Dp = m.predict(Xp)
            v = evaluer_points(P, L, F, b, Dp, ref)
            ligne.update({k: v.get(k) for k in ("couverture_points", "points_residu_global_px", "points_contraste_au_point",
                                                "points_residu_cellule_median_px", "points_part_cellules_residu_inf_1_5px",
                                                "points_residu_test_px", "ncc32_mediane", "ncc32_mediane_train", "ncc32_mediane_test")})
            ra = residus_arbre_par_arbre(P, L, F, b, Dp)
            ligne.update({f"arbre_{k}": ra[k] for k in ("part_bien_apparies", "ncc32_a_la_position_corrigee_mediane",
                                                         "residu_mediane_px", "residu_part_inf_1px", "residu_part_inf_2px", "residu_part_au_bord_4px")})
            ligne["parametre_retenu"] = True
            points_ok = bool((v.get("points_residu_global_px") or 99) <= CRITERES["points_residu_global_max_px"]
                             and (v.get("points_part_cellules_residu_inf_1_5px") or 0) >= CRITERES["points_part_cellules_residu_inf_1_5px_min"]
                             and v.get("couverture_points", 0) >= CRITERES["couverture_points_min"])
            for nom_s in ("g500", "interp"):
                ligne[f"criteres_satisfaits_cv_{nom_s}"] = bool(
                    ligne.get(f"cv_{nom_s}_mediane_px", 99) <= CRITERES["cv_mediane_max_px"]
                    and ligne.get(f"cv_{nom_s}_p90_px", 99) <= CRITERES["cv_p90_max_px"] and points_ok)
            ligne["criteres_points_satisfaits"] = points_ok
            info["validation_points"][nom] = {k: v2 for k, v2 in v.items() if k != "detail"}
            info["validation_points"][nom]["arbre_par_arbre"] = ra
            info["validation_points"][nom]["detail_cellules"] = {k: v2 for k, v2 in v.get("detail", {}).items()}
            print(f"   points {nom:32s} résidu {v.get('points_residu_global_px')} px, cellules<1,5px {v.get('points_part_cellules_residu_inf_1_5px')}, "
                  f"NCC32 {v.get('ncc32_mediane')}, couverture {v.get('couverture_points')} | arbre : résidu méd. {ra['residu_mediane_px']} px, "
                  f"≤1px {ra['residu_part_inf_1px']}, bien appariés {ra['part_bien_apparies']}", flush=True)
        R["paires"][p] = info
        R["paires"][p]["meilleurs_parametres"] = {n: mm[3]["parametre"] for n, mm in meilleurs.items()}
        R["paires"][p]["incertitude"] = incertitude_et_zones(p, b, X, D, schemas, Xp, P, L, F, ref, meilleurs)
        if p == "2019_2021":
            figures(df, X, D, ok, meilleurs, P, Xp, L, F, R["paires"][p]["incertitude"])
    tab = pd.DataFrame(lignes)
    tab.to_csv(OUT / "comparaison_methodes.csv", index=False)
    R["duree_s"] = round(time.time() - t0, 1)
    (OUT / "resultats.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"→ {OUT} ({R['duree_s']} s)")


# ============================================================================ 6. incertitude et zones (scénario B)
def incertitude_et_zones(p, an, X, D, schemas, Xp, P, L, F, ref, meilleurs, seuil_p90=2.0):
    """Meilleur champ (CV d'interpolation) : courbe erreur–distance (tuiles seulement), incertitude attribuée à chaque
    arbre selon sa distance à la tuile fiable la plus proche. Zone « fiable » définie A PRIORI par la règle
    p90 prédit ≤ 2 px (1 m), SANS regarder les points ; puis validation par points dedans / dehors."""
    nom = min((n for n in meilleurs if n.startswith(("M3", "M4", "M5", "M6", "M7"))), key=lambda n: meilleurs[n][0])
    modele = meilleurs[nom][1]
    courbe = courbe_erreur_distance(X, D, modele, schemas)
    dp = distance_plus_proche(X, Xp)
    p90 = p90_selon_distance(courbe, dp)
    final = _copie(modele).fit(X, D)
    Dp = final.predict(Xp)
    zone = (p90 <= seuil_p90) & np.isfinite(Dp).all(1)
    dedans = Dp.copy(); dedans[~zone] = np.nan
    dehors = Dp.copy(); dehors[zone] = np.nan
    v_in = evaluer_points(P, L, F, an, dedans, ref)
    v_out = evaluer_points(P, L, F, an, dehors, ref) if (~zone).sum() >= 300 else None
    a_in = residus_arbre_par_arbre(P, L, F, an, dedans)
    a_out = residus_arbre_par_arbre(P, L, F, an, dehors) if (~zone).sum() >= 300 else None
    spl = P.split.to_numpy()
    out = {"methode": nom, "parametre": modele.parametre, "courbe_erreur_distance": courbe,
           "regle_zone": f"p90 d'erreur prédit par la courbe erreur–distance ≤ {seuil_p90} px (1 m), définie sur les tuiles",
           "part_points_en_zone_fiable": round(float(zone.mean()), 3),
           "part_points_en_zone_fiable_par_split": {s: round(float(zone[spl == s].mean()), 3) for s in ("train", "val", "test")},
           "validation_dans_zone": {k: v for k, v in v_in.items() if k != "detail"}, "arbre_par_arbre_dans_zone": a_in,
           "validation_hors_zone": ({k: v for k, v in v_out.items() if k != "detail"} if v_out else None),
           "arbre_par_arbre_hors_zone": a_out}
    # sensibilité au seuil (information pour le scénario B ; le seuil de décision reste 2 px, fixé a priori)
    out["sensibilite_seuil"] = []
    for s in (3.0, 4.0):
        zs = (p90 <= s) & np.isfinite(Dp).all(1)
        d_s = Dp.copy(); d_s[~zs] = np.nan
        a_s = residus_arbre_par_arbre(P, L, F, an, d_s) if zs.sum() >= 300 else None
        out["sensibilite_seuil"].append({"seuil_p90_px": s, "part_points": round(float(zs.mean()), 3),
                                         "part_points_test": round(float(zs[spl == "test"].mean()), 3), "arbre_par_arbre": a_s})
    np.savez_compressed(OUT / f"incertitude_points_{p}.npz", x=P.x.to_numpy(), y=P.y.to_numpy(), p90=p90, dist_m=dp, zone=zone, d=Dp,
                        split=spl.astype(str))
    return out


# ============================================================================ 7. figures
def figures(df, X, D, ok, meilleurs, P, Xp, L, F, inc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    tab = None
    # 1. erreurs CV par méthode (paramètre retenu)
    noms = list(meilleurs)
    sch = schemas_cv(X)
    fig, axs = plt.subplots(1, 2, figsize=(16, 5.5), sharey=True)
    for ax, nom_s, tt in ((axs[0], "interp", "CV d'interpolation (10 plis aléatoires de tuiles)"),
                          (axs[1], "g500", "CV par groupes spatiaux de 500 m (extrapolation)")):
        for n in noms:
            m, masque = meilleurs[n][1], meilleurs[n][2]
            Pcv = validation_croisee(X, D, sch[nom_s], m, masque)
            e = np.sort(np.hypot(*(D - Pcv).T)[np.isfinite(Pcv).all(1)])
            ax.plot(e, np.arange(1, len(e) + 1) / len(D), label=f"{n} ({m.parametre})")
        ax.axvline(1, c="k", lw=0.6, ls="--"); ax.axvline(2, c="k", lw=0.6, ls=":")
        ax.set_xlim(0, 12); ax.set_xlabel("erreur de prédiction hors pli (px de 0,5 m)"); ax.set_title(f"2019 → 2021 : {tt}", fontsize=10)
    axs[0].set_ylabel("part cumulée des tuiles"); axs[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(FIG / "cv_erreurs_methodes.png", dpi=85); plt.close()
    # 2. champ retenu + incertitude
    figure_champ("2019_2021", inc["methode"])
    # 3. image moyenne autour des points : 2019 | 2021 brute | 2021 translation | 2021 champ retenu
    from scipy import ndimage  # noqa: F401
    cas = [("2019", 2019, np.zeros((len(P), 2))), ("2021 brute", 2021, np.zeros((len(P), 2)))]
    for n in ("M1_translation_globale", inc["methode"]):
        m, masque = meilleurs[n][1], meilleurs[n][2]
        cas.append((f"2021 corrigée : {n}", 2021, _copie(m).fit(X, D).predict(Xp)))
    fig, ax = plt.subplots(1, len(cas), figsize=(5 * len(cas), 5))
    for x_, (tt, an, Dp) in zip(ax, cas):
        okp = np.isfinite(Dp).all(1)
        acc = np.zeros((2 * DEMI + 1,) * 2); k = 0
        for i0 in range(0, okp.sum(), 4000):
            idx = np.flatnonzero(okp)[i0:i0 + 4000]
            v, fo = fenetres(L[an], F[an], P.r.to_numpy()[idx], P.c.to_numpy()[idx], None if an == 2019 else Dp[idx])
            acc += v[~fo].sum(0); k += (~fo).sum()
        x_.imshow(acc / max(k, 1), cmap="gray"); x_.axhline(DEMI, c="c", lw=0.6); x_.axvline(DEMI, c="c", lw=0.6)
        x_.set_title(tt, fontsize=9)
    plt.tight_layout(); plt.savefig(FIG / "points_image_moyenne_avant_apres.png", dpi=80); plt.close()
    figure_exemples(df, X, D, ok, meilleurs[inc["methode"]][1], L)
    return tab


def figure_exemples(df, X, D, ok, m, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for f in FIG.glob("exemple_correction_*.png"):
        f.unlink()
    sch = schemas_cv(X)
    # 4. exemples avant / après sur tuiles repères, correction PRÉDITE HORS PLI (la tuile montrée est exclue de l'ajustement)
    Pcv = validation_croisee(X, D, sch["interp"], m)
    dfo = df[ok].reset_index(drop=True)
    rep = (dfo.part_contours_non_vegetaux >= df.part_contours_non_vegetaux.quantile(0.8)).to_numpy() & np.isfinite(Pcv).all(1)
    idx = np.flatnonzero(rep)
    idx = idx[np.linspace(0, len(idx) - 1, min(4, len(idx))).astype(int)] if len(idx) else idx
    for k, i in enumerate(idx):
        r, c = int(dfo.ligne[i]), int(dfo.colonne[i])
        T = TUILE
        a19 = L[2019][r:r + T, c:c + T]
        rr, cc = np.mgrid[r:r + T, c:c + T].astype(float)
        from scipy import ndimage as nd
        brut = L[2021][r:r + T, c:c + T]
        corr = nd.map_coordinates(L[2021], [rr + Pcv[i, 0], cc + Pcv[i, 1]], order=1)
        g = au.gradient(a19, 1.5)
        cont = g > np.percentile(g, 90)
        cont = cont & ~nd.binary_erosion(cont)
        fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
        for x_, im, tt in zip(ax, (a19, brut, corr), ("2019", "2021 brute (AVANT)", f"2021 corrigée par le champ prédit hors pli (tuile exclue)\nd = ({Pcv[i,0]:.1f}, {Pcv[i,1]:.1f}) px ; mesuré ({D[i,0]:.1f}, {D[i,1]:.1f})")):
            x_.imshow(im, cmap="gray", vmin=0, vmax=255)
            yy, xx = np.nonzero(cont)
            x_.scatter(xx, yy, s=1.2, c="red", alpha=0.7, linewidths=0)
            x_.set_title(tt, fontsize=9); x_.set_xticks([]); x_.set_yticks([])
        plt.tight_layout(); plt.savefig(FIG / f"exemple_correction_{k + 1}_l{r}_c{c}.png", dpi=75); plt.close()


def figure_champ(p, methode, seuil_b=3.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    z = np.load(OUT / f"incertitude_points_{p}.npz")
    with rasterio.open(au.chemin(2019)) as s:
        f = 16
        ap = s.read(out_shape=(3, s.height // f, s.width // f))
    fig, ax = plt.subplots(1, 2, figsize=(20, 7))
    for x_, val, tt, cm, vmax in ((ax[0], np.hypot(z["d"][:, 0], z["d"][:, 1]), f"{p} : amplitude du champ ({methode}) aux points (px)", "viridis", 25),
                                  (ax[1], z["p90"], "p90 d'erreur prédit selon la distance aux mesures (px)", "magma", 8)):
        x_.imshow(np.moveaxis(ap, 0, -1), alpha=0.5)
        sc = x_.scatter((z["x"] - X0) / RES / f, (Y0 - z["y"]) / RES / f, c=val, s=1, cmap=cm, vmin=0, vmax=vmax)
        plt.colorbar(sc, ax=x_, fraction=0.03); x_.set_title(tt)
    hz = ~(z["p90"] <= seuil_b)
    ax[1].scatter(((z["x"] - X0) / RES / f)[hz], ((Y0 - z["y"]) / RES / f)[hz], s=1, c="red", alpha=0.3,
                  label=f"exclus du scénario B (p90 prédit > {seuil_b} px)")
    ax[1].legend(loc="lower left")
    plt.tight_layout(); plt.savefig(FIG / f"champ_et_incertitude_{p}.png", dpi=65); plt.close()


def zones():
    """Recalcule uniquement l'incertitude / les zones (méthode M5 TPS exacte, retenue par la CV d'interpolation)
    et met à jour resultats.json ; ne refait pas la comparaison des méthodes."""
    df = pd.read_csv(CACHE)
    X_all = np.c_[(df.x - X0) / 1000, (Y0 - df.y) / 1000]
    L, F = charger_luminances()
    P = charger_points()
    Xp = np.c_[(P.x - X0) / 1000, (Y0 - P.y) / 1000]
    ref = evaluer_points(P, L, F, 2019, np.zeros((len(P), 2)))["detail"]
    R = json.loads((OUT / "resultats.json").read_text(encoding="utf-8"))
    for a, b in ((2019, 2021), (2019, 2020)):
        p = f"{a}_{b}"
        ok = fiables(df, a, b).to_numpy()
        X, D = X_all[ok], np.c_[df[f"{p}_dl"], df[f"{p}_dc"]][ok]
        m = ChampRBF(0.0)
        meilleurs = {m.nom: ((0, 0), m, None, {})}
        R["paires"][p]["incertitude"] = incertitude_et_zones(p, b, X, D, schemas_cv(X), Xp, P, L, F, ref, meilleurs)
        figure_champ(p, m.nom)
        if p == "2019_2021":
            figure_exemples(df, X, D, ok, m, L)
        print(p, R["paires"][p]["incertitude"]["part_points_en_zone_fiable"], flush=True)
    (OUT / "resultats.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def exporter_zones(seuil_b=3.0):
    """Liste par arbre (77 086 points, AUCUNE étiquette) : distance à la tuile fiable 2019→2021 la plus proche,
    p90 d'erreur prédit par la courbe erreur–distance, appartenance aux zones (seuil a priori 2 px ; scénario B 3 px)."""
    import geopandas as gpd
    df = pd.read_csv(CACHE)
    ok = fiables(df, 2019, 2021).to_numpy()
    X = np.c_[(df.x - X0) / 1000, (Y0 - df.y) / 1000][ok]
    R = json.loads((OUT / "resultats.json").read_text(encoding="utf-8"))
    courbe = R["paires"]["2019_2021"]["incertitude"]["courbe_erreur_distance"]
    g = gpd.read_file(au.RAW / "vector_data" / "pts_OQDS.shp")[["fid", "geometry"]]
    x, y = g.geometry.x.to_numpy(), g.geometry.y.to_numpy()
    d = distance_plus_proche(X, np.c_[(x - X0) / 1000, (Y0 - y) / 1000])
    p90 = p90_selon_distance(courbe, d)
    out = pd.DataFrame({"fid": g.fid.astype(int), "x": x, "y": y, "distance_mesure_fiable_m": np.round(d, 1), "p90_predit_px": p90,
                        "zone_seuil_a_priori_2px": p90 <= 2.0, f"zone_scenario_B_{seuil_b:g}px": p90 <= seuil_b})
    out.to_csv(OUT / "zones_exclusion_2021.csv", index=False)
    print(f"→ zones_exclusion_2021.csv : {out[f'zone_scenario_B_{seuil_b:g}px'].mean():.3f} des arbres en zone B")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etape", choices=["mesurer", "comparer", "zones", "tout"])
    a = ap.parse_args()
    if a.etape in ("mesurer", "tout"):
        mesurer()
    if a.etape in ("comparer", "tout"):
        comparer()
    if a.etape == "zones":
        zones()
        exporter_zones()


if __name__ == "__main__":
    main()
