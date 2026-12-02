"""OLV-6 — Phase 2 : composants de prétraitement multi-capteurs (satellite et orthomosaïques drone).

Chaque composant est indépendant et testable. AUCUN ne produit de score, ne charge de modèle ni ne modifie le chemin
d'inférence historique (scripts/olv6_inference.py) : ils préparent des grilles et produisent des diagnostics.

  1. Bandes        selection_bandes, verifier_ordre_bandes (correspondance spectrale avec une image de référence)
  2. Radiométrie   decrire_radiometrie, vers_reflectance (jamais de conversion sans gain/offset explicites)
  3. Masquage      masque_validite (NaN, nodata, remplissage suspect, saturation, réflectance négative)
  4. Résolution    plan_reechantillonnage, grille_alignee, grille_commune, reechantillonner
  5. Recalage      verifier_recalage (corrélation de phase par tuiles, même méthode que G5)
  6. Radiométrie   harmoniser_radiometrie (régression orthogonale sur pixels invariants, globale par bande)
  7. Chaîne        preparer_paire : enchaîne 1 à 6 et journalise chaque décision

Principes : rôles des bandes lus dans les métadonnées (jamais déduits de l'ordre) ; aucune normalisation arbitraire ;
pas de sur-échantillonnage ; harmonisation globale affine seulement (elle ne peut pas effacer un changement local).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import permutations
from pathlib import Path

import numpy as np

import olv6_multisource as ms

RES_CIBLE = 0.5
TOL_IDENTITE = 0.02          # |res/cible - 1| ≤ 2 % : grille d'origine conservée (réalignement seul)
FACTEUR_AGREGATION = 2.0     # réduction ≥ ×2 : agrégation exacte par moyenne
RAPPORT_SURECH_MAX = 1.2     # résolution native > 1,2 × cible : sur-échantillonnage refusé


class PretraitementRefuse(ValueError):
    """Le prétraitement demandé n'a pas de fondement (métadonnée absente, conversion non documentée…)."""


# =============================================================================================== 1. bandes
@dataclass
class SelectionBandes:
    roles: tuple
    indices: tuple            # indices GDAL 1-based
    source: str               # descriptions | colorinterp | declaration
    certitude: str            # metadonnees | declaration
    remarques: list = field(default_factory=list)


def selection_bandes(profil: ms.Profil, roles=("R", "G", "B")) -> SelectionBandes:
    """Indices des bandes `roles`, d'après les rôles du profil (métadonnées ou déclaration tracée). Jamais par position."""
    if profil.source_roles == "inconnue":
        raise PretraitementRefuse("Rôles des bandes absents des métadonnées et non déclarés : aucune sélection par position.")
    idx = []
    for r in roles:
        if profil.roles_bandes.count(r) != 1:
            raise PretraitementRefuse(f"Rôle {r} {'absent' if r not in profil.roles_bandes else 'ambigu'} "
                                      f"dans {profil.roles_bandes} ({profil.source_roles}).")
        idx.append(profil.roles_bandes.index(r) + 1)
    rem = []
    if profil.source_roles == "declaration":
        rem.append("rôles déclarés par l'utilisateur, non vérifiables dans le fichier")
    if profil.plausibilite_spectrale.get("statut") == "a_confirmer":
        rem.append("anomalies spectrales : " + ", ".join(profil.plausibilite_spectrale.get("anomalies", [])))
    return SelectionBandes(tuple(roles), tuple(idx), profil.source_roles,
                           "declaration" if profil.source_roles == "declaration" else "metadonnees", rem)


def moyenne_par_blocs(arr: np.ndarray, k: int, part_valide_min: float = 0.5) -> np.ndarray:
    """Moyenne par blocs k×k (NaN ignorés ; NaN si moins de `part_valide_min` de pixels valides). [b, h, w] → [b, h//k, w//k]."""
    b, h, w = arr.shape
    a = arr[:, :h // k * k, :w // k * k].reshape(b, h // k, k, w // k, k)
    ok = np.isfinite(a)
    n = ok.sum((2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(ok, a, 0).sum((2, 4)) / n
    m[n < part_valide_min * k * k] = np.nan
    return m.astype(np.float32)


def verifier_ordre_bandes(cible: np.ndarray, roles_cible, reference: np.ndarray, roles_ref, masque=None,
                          ecart_min: float = 0.05, echelle_blocs: int = 1, correlation_min: float = 0.5) -> dict:
    """Confronte les rôles déclarés d'une image à ceux d'une image de référence de la MÊME zone, sur la MÊME grille.

    Pour chaque rôle commun, corrélation de Pearson entre la bande cible et chaque bande de référence. L'ordre est
    « confirmé » si l'affectation de corrélation totale maximale (toutes permutations) est l'affectation déclarée,
    « douteux » si une autre permutation fait mieux de plus de `ecart_min` (corrélation moyenne), « indécis » sinon ;
    « non_concluant » si même la meilleure affectation a une corrélation moyenne < `correlation_min`.
    Le résultat dépend de la différence de date et de capteur entre les deux images : c'est un indice, pas une preuve.
    `echelle_blocs` > 1 : comparaison des moyennes par blocs (réduit l'effet d'un recalage imparfait et d'une trame
    de plantation périodique, au prix de moins d'échantillons).
    """
    if echelle_blocs > 1:
        if masque is not None:
            cible = np.where(masque, cible, np.nan); reference = np.where(masque, reference, np.nan); masque = None
        cible, reference = moyenne_par_blocs(cible, echelle_blocs), moyenne_par_blocs(reference, echelle_blocs)
    communs = [r for r in roles_cible if r in roles_ref and r is not None]
    if len(communs) < 2:
        return {"statut": "non_verifiable", "motif": "moins de deux rôles communs"}
    ok = np.isfinite(cible).all(0) & np.isfinite(reference).all(0)
    if masque is not None:
        ok &= masque
    if ok.sum() < (50 if echelle_blocs > 1 else 500):
        return {"statut": "non_verifiable", "motif": f"{int(ok.sum())} pixels communs valides"}
    ic = [list(roles_cible).index(r) for r in communs]
    ir = [list(roles_ref).index(r) for r in communs]
    a = np.stack([cible[i][ok] for i in ic]).astype(np.float64)
    b = np.stack([reference[i][ok] for i in ir]).astype(np.float64)
    a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-12)
    corr = a @ b.T / a.shape[1]                    # corr[i, j] : bande cible de rôle communs[i] vs référence communs[j]
    n = len(communs)
    declaree = float(np.trace(corr)) / n
    meilleure, perm = max((sum(corr[i, p[i]] for i in range(n)) / n, p) for p in permutations(range(n)))
    if max(meilleure, declaree) < correlation_min:
        statut = "non_concluant"      # aucune affectation n'explique les données : images non comparables pixel à pixel
    elif perm == tuple(range(n)):
        statut = "confirme"
    elif meilleure - declaree > ecart_min:
        statut = "douteux"
    else:
        statut = "indecis"
    return {"statut": statut, "roles": communs, "correlations": np.round(corr, 3).tolist(),
            "correlation_moyenne_declaree": round(declaree, 3), "correlation_moyenne_meilleure": round(float(meilleure), 3),
            "affectation_meilleure": {communs[i]: communs[perm[i]] for i in range(n)}, "pixels": int(ok.sum())}


# =============================================================================================== 2. radiométrie
def decrire_radiometrie(profil: ms.Profil, echantillon: np.ndarray | None = None) -> dict:
    """Nature des valeurs et conversions admissibles. Pour les entiers 16 bits, la profondeur effective est estimée
    (ex. 11 bits pour WorldView-2) mais aucune échelle physique n'est supposée."""
    d = {"radiometrie": profil.radiometrie, "dtype": profil.dtype, "plage_p2_p98": profil.plage_valeurs_p2_p98}
    if profil.radiometrie == "uint8":
        d |= {"nature": "produit d'affichage 8 bits (étirement inconnu, irréversible)",
              "conversions_admises": ["identite (chemin historique Siamese v2)"]}
    elif profil.radiometrie == "entier_16_bits":
        if echantillon is not None and np.isfinite(echantillon).any():
            vmax = float(np.nanmax(echantillon))
            d["profondeur_effective_bits"] = int(math.ceil(math.log2(vmax + 1))) if vmax > 0 else None
        d |= {"nature": "comptes numériques (DN) ou réflectance mise à l'échelle : échelle non déterminable sans métadonnées",
              "conversions_admises": ["reflectance si gain et offset explicites (métadonnées fournisseur)"]}
    elif profil.radiometrie == "reflectance_flottante":
        d |= {"nature": "réflectance de surface (0–1), à confirmer par le fournisseur",
              "conversions_admises": ["identite", "harmonisation relative documentée (harmoniser_radiometrie)"]}
    else:
        d |= {"nature": "inconnue", "conversions_admises": []}
    d["conversion_vers_8bits"] = "non disponible : aucune conversion validée vers l'espace d'entrée du Siamese v2"
    return d


def vers_reflectance(arr: np.ndarray, profil: ms.Profil, gain=None, offset=None) -> np.ndarray:
    """Réflectance en float32. Identité pour une réflectance ; entiers seulement avec gain ET offset explicites
    (par bande ou scalaires) ; refus pour le 8 bits (étirement d'affichage irréversible)."""
    if profil.radiometrie == "reflectance_flottante":
        return arr.astype(np.float32)
    if profil.radiometrie == "uint8":
        raise PretraitementRefuse("Produit 8 bits : l'étirement d'affichage est inconnu, aucune réflectance ne peut en être déduite.")
    if profil.radiometrie == "entier_16_bits":
        if gain is None or offset is None:
            raise PretraitementRefuse("Entiers 16 bits : gain et offset explicites requis (aucune échelle supposée, "
                                      "ni 1/10000, ni 1/65535).")
        g = np.asarray(gain, np.float64).reshape(-1, *([1] * (arr.ndim - 1)))
        o = np.asarray(offset, np.float64).reshape(-1, *([1] * (arr.ndim - 1)))
        return (arr.astype(np.float64) * g + o).astype(np.float32)
    raise PretraitementRefuse(f"Radiométrie {profil.radiometrie} : conversion impossible.")


# =============================================================================================== 3. masquage
def masque_validite(arr: np.ndarray, nodata=None, fond_valeur=None, saturation=None, negatif_max: float = -0.01) -> tuple:
    """Masque des pixels valides (True = valide) et décompte par cause, sur un tableau [bandes, h, w].

    - NaN / infini sur une bande au moins ;
    - nodata déclaré (toutes bandes) ;
    - remplissage suspect non déclaré `fond_valeur` (toutes bandes), cf. detecter_remplissage ;
    - saturation (valeur maximale du capteur sur une bande au moins), si fournie ;
    - réflectance nettement négative (< negatif_max) : signalée et masquée ; les négatifs infimes (bruit de correction
      atmosphérique, ex. -5,7e-10 à Settat) sont conservés.
    """
    a = arr
    causes = {}
    m_nan = ~np.isfinite(a).all(0)
    causes["nan"] = m_nan
    if nodata is not None and not (isinstance(nodata, float) and math.isnan(nodata)):
        causes["nodata"] = (a == nodata).all(0) & ~m_nan
    if fond_valeur is not None:
        causes["remplissage"] = (a == fond_valeur).all(0) & ~m_nan
    if saturation is not None:
        causes["saturation"] = (a >= saturation).any(0) & ~m_nan
    if np.issubdtype(a.dtype, np.floating):
        with np.errstate(invalid="ignore"):
            causes["reflectance_negative"] = (a < negatif_max).any(0) & ~m_nan
    invalide = np.zeros(a.shape[1:], bool)
    for m in causes.values():
        invalide |= m
    n = invalide.size
    return ~invalide, {k: round(float(v.sum()) / n, 5) for k, v in causes.items()} | {"total_invalide": round(float(invalide.sum()) / n, 5)}


def detecter_remplissage(arr: np.ndarray, part_min: float = 0.001) -> list[dict]:
    """Valeurs candidates au remplissage non déclaré : valeur IDENTIQUE sur toutes les bandes et fréquente.
    Une scène réelle ne donne jamais la même valeur sur 3 à 5 bandes pour une part notable des pixels."""
    if arr.shape[0] < 2:
        return []
    fin = np.isfinite(arr).all(0)
    egal = (arr == arr[:1]).all(0) & fin
    if egal.mean() <= part_min:
        return []
    vals, cnt = np.unique(arr[0][egal], return_counts=True)
    out = [{"valeur": float(v), "part": round(float(c) / egal.size, 5)} for v, c in zip(vals, cnt) if c / egal.size > part_min]
    return sorted(out, key=lambda d: -d["part"])


# =============================================================================================== 4. résolution et grilles
@dataclass
class Grille:
    crs: str
    transform: object         # affine.Affine
    width: int
    height: int

    @property
    def res(self):
        return abs(self.transform.a)

    @property
    def bounds(self):
        l, t = self.transform * (0, 0)
        r, b = self.transform * (self.width, self.height)
        return l, b, r, t


def _entier(v, tol=1e-6):
    return abs(v - round(v)) < tol


def plan_reechantillonnage(res_native: float | None, res_cible: float = RES_CIBLE) -> dict:
    """Méthode admissible pour passer de `res_native` à `res_cible` (mètres) :
    identite (≤ 2 %), agregation_exacte (≥ ×2), moyenne_surfacique (×1,02 à ×2), bilineaire (cible un peu plus fine,
    jusqu'à ×1,2), refus au-delà (sur-échantillonnage : invente du détail)."""
    if not res_native:
        return {"methode": "refus", "motif": "résolution native inconnue"}
    f = res_cible / res_native
    if abs(1 / f - 1) <= TOL_IDENTITE:
        return {"methode": "identite", "facteur": round(f, 4), "motif": "résolution native ≈ cible : réalignement seul"}
    if f >= FACTEUR_AGREGATION:
        return {"methode": "agregation_exacte", "facteur": round(f, 2),
                "motif": "moyenne des pixels source valides dont le centre tombe dans la maille (fond jamais moyenné)"}
    if f > 1:
        return {"methode": "moyenne_surfacique", "facteur": round(f, 3),
                "motif": "réduction < ×2 : moyenne pondérée par la surface (GDAL average), pixels invalides mis à NaN avant"}
    if res_native <= res_cible * RAPPORT_SURECH_MAX:
        return {"methode": "bilineaire", "facteur": round(f, 3), "motif": "résolution native légèrement plus grossière : interpolation bilinéaire"}
    return {"methode": "refus", "facteur": round(f, 3),
            "motif": f"résolution native {res_native:.3f} m > {res_cible * RAPPORT_SURECH_MAX:.2f} m : pas de sur-échantillonnage"}


def grille_alignee(bounds, crs, res: float = RES_CIBLE, origine=(0.0, 0.0)) -> Grille:
    """Grille de pas `res` couvrant `bounds` (gauche, bas, droite, haut), alignée sur `origine` (ex. coin d'une grille de
    référence) : deux images préparées sur des grilles alignées partagent exactement les mêmes mailles."""
    from affine import Affine
    l, b, r, t = bounds
    ox, oy = origine
    gl = ox + math.floor((l - ox) / res + 1e-9) * res
    gt = oy + math.ceil((t - oy) / res - 1e-9) * res
    w = int(math.ceil((r - gl) / res - 1e-9))
    h = int(math.ceil((gt - b) / res - 1e-9))
    return Grille(str(crs), Affine(res, 0, gl, 0, -res, gt), w, h)


def _bounds_dans(path, crs_cible):
    import rasterio
    from rasterio.warp import transform_bounds
    with rasterio.open(path) as s:
        return transform_bounds(s.crs, crs_cible, *s.bounds, densify_pts=21) if str(s.crs) != str(crs_cible) else tuple(s.bounds)


def grille_commune(avant, apres, crs=None, res: float = RES_CIBLE, origine=(0.0, 0.0)) -> Grille:
    """Intersection des emprises des deux images, dans le CRS de l'image avant (ou `crs`), alignée."""
    import rasterio
    with rasterio.open(avant) as s:
        crs = crs or s.crs.to_string()
    a, b = _bounds_dans(avant, crs), _bounds_dans(apres, crs)
    inter = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    if inter[0] >= inter[2] or inter[1] >= inter[3]:
        raise PretraitementRefuse("Les deux images ne se recouvrent pas.")
    return grille_alignee(inter, crs, res, origine)


def _agreger(path, profil: ms.Profil, grille: Grille, indices, lignes_par_bloc: int = 16):
    """Agrégation exacte (centre du pixel source dans la maille cible), reprojection des centres si les CRS diffèrent."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window
    from rasterio.warp import transform_bounds
    out = np.full((len(indices), grille.height, grille.width), np.nan, np.float32)
    n_src = np.zeros((grille.height, grille.width), np.int32)
    T = grille.transform
    with rasterio.open(path) as s:
        meme_crs = s.crs.to_string() == grille.crs
        tr = None if meme_crs else Transformer.from_crs(s.crs, grille.crs, always_xy=True)
        nd = s.nodata
        for r0 in range(0, grille.height, lignes_par_bloc):
            r1 = min(grille.height, r0 + lignes_par_bloc)
            gauche, haut = T * (0, r0)
            droite, bas = T * (grille.width, r1)
            if not meme_crs:
                gauche, bas, droite, haut = transform_bounds(grille.crs, s.crs, gauche, bas, droite, haut, densify_pts=21)
            inv = ~s.transform
            cs, ls = zip(*(inv * (x, y) for x in (gauche, droite) for y in (bas, haut)))
            c0, l0 = max(0, math.floor(min(cs)) - 1), max(0, math.floor(min(ls)) - 1)
            c1, l1 = min(s.width, math.ceil(max(cs)) + 1), min(s.height, math.ceil(max(ls)) + 1)
            if c1 <= c0 or l1 <= l0:
                continue
            w = Window(c0, l0, c1 - c0, l1 - l0)
            bloc = s.read(list(range(1, s.count + 1)), window=w).astype(np.float64)
            ok = ms._valides(bloc, nd, profil.fond_valeur)
            rr, cc = np.nonzero(ok)
            xs, ys = s.window_transform(w) * (cc + 0.5, rr + 0.5)
            if tr is not None:
                xs, ys = tr.transform(xs, ys)
            ci, ri = ~T * (np.asarray(xs), np.asarray(ys))
            ci, ri = np.floor(ci).astype(np.int64), np.floor(ri).astype(np.int64)
            dedans = (ci >= 0) & (ci < grille.width) & (ri >= r0) & (ri < r1)
            ri, ci, rr, cc = ri[dedans], ci[dedans], rr[dedans], cc[dedans]
            lin = (ri - r0) * grille.width + ci
            taille = (r1 - r0) * grille.width
            cnt = np.bincount(lin, minlength=taille)
            n_src[r0:r1] = cnt.reshape(r1 - r0, grille.width)
            for k, b in enumerate(indices):
                som = np.bincount(lin, weights=bloc[b - 1][rr, cc], minlength=taille)
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[k, r0:r1] = np.where(cnt > 0, som / np.maximum(cnt, 1), np.nan).reshape(r1 - r0, grille.width)
    return out, n_src


def _warp(path, profil: ms.Profil, grille: Grille, indices, resampling):
    """GDAL (WarpedVRT) après mise à NaN des pixels invalides (nodata, remplissage) : aucun fond n'est interpolé."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.vrt import WarpedVRT
    with rasterio.open(path) as s:
        if profil.fond_valeur is not None or (s.nodata is not None and not math.isnan(s.nodata)):
            # copie en mémoire avec les invalides à NaN (images concernées : petites, ex. MN6 à 0,5 m)
            a = s.read(list(range(1, s.count + 1))).astype(np.float32)
            a[:, ~ms._valides(a, s.nodata, profil.fond_valeur)] = np.nan
            prof = s.profile | {"dtype": "float32", "nodata": np.nan}
            with MemoryFile() as mf, mf.open(**prof) as m:
                m.write(a)
                with WarpedVRT(m, crs=grille.crs, transform=grille.transform, width=grille.width, height=grille.height,
                               resampling=resampling, src_nodata=np.nan, nodata=np.nan, dtype="float32") as v:
                    return v.read(list(indices)).astype(np.float32)
        src_nd = s.nodata if s.nodata is not None else (np.nan if s.dtypes[0].startswith("float") else None)
        with WarpedVRT(s, crs=grille.crs, transform=grille.transform, width=grille.width, height=grille.height,
                       resampling=resampling, src_nodata=src_nd, nodata=np.nan, dtype="float32") as v:
            return v.read(list(indices)).astype(np.float32)


def reechantillonner(path, profil: ms.Profil, grille: Grille, roles=("R", "G", "B"), methode: str | None = None) -> tuple:
    """Bandes `roles` (choisies par rôle) sur `grille`, en unités d'origine, NaN sans donnée. Aucune normalisation.
    Renvoie (tableau float32 [k, h, w], journal)."""
    from rasterio.enums import Resampling
    sel = selection_bandes(profil, roles)
    plan = plan_reechantillonnage(profil.resolution_native_m, grille.res)
    methode = methode or plan["methode"]
    if methode == "refus":
        raise PretraitementRefuse(plan["motif"])
    journal = {"bandes": dict(zip(sel.roles, sel.indices)), "source_roles": sel.source, "plan": plan, "methode": methode}
    if methode == "agregation_exacte":
        arr, n = _agreger(path, profil, grille, sel.indices)
        journal["pixels_source_par_maille"] = {"min_non_nul": int(n[n > 0].min()) if (n > 0).any() else 0, "max": int(n.max())}
    else:
        rs = {"identite": Resampling.nearest, "moyenne_surfacique": Resampling.average, "bilineaire": Resampling.bilinear,
              "plus_proche": Resampling.nearest}[methode]
        if methode == "identite":
            import rasterio
            with rasterio.open(path) as s:
                t = s.transform
                aligne = (s.crs.to_string() == grille.crs and abs(t.a - grille.transform.a) < 1e-9
                          and abs(t.e - grille.transform.e) < 1e-9
                          and _entier((t.c - grille.transform.c) / grille.res) and _entier((t.f - grille.transform.f) / grille.res))
            journal["realignement"] = "aucun (grilles alignées : copie exacte)" if aligne else "bilinéaire (grille décalée ou CRS différent)"
            if not aligne:
                rs = Resampling.bilinear
        arr = _warp(path, profil, grille, sel.indices, rs)
    journal["part_maille_sans_donnee"] = round(float((~np.isfinite(arr).all(0)).mean()), 4)
    return arr, journal


# =============================================================================================== 5. recalage
def _second_pic(A, B, dy, dx, exclusion: int = 2):
    """Hauteur du second pic de la surface de corrélation de phase, hors voisinage (±exclusion px) du pic principal.
    Une plantation régulière produit des pics secondaires presque aussi hauts : le décalage y est ambigu."""
    n = A.shape[-1]
    han = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    FA = np.fft.fft2((A - A.mean((1, 2), keepdims=True)) * han)
    FB = np.fft.fft2((B - B.mean((1, 2), keepdims=True)) * han)
    R = FA * np.conj(FB); R /= np.abs(R) + 1e-9
    c = np.fft.ifft2(R).real
    py, px = np.rint(-dy).astype(int) % n, np.rint(-dx).astype(int) % n
    out = np.empty(len(c))
    for i in range(len(c)):
        m = c[i].copy()
        ry = (np.arange(py[i] - exclusion, py[i] + exclusion + 1)) % n
        rx = (np.arange(px[i] - exclusion, px[i] + exclusion + 1)) % n
        m[np.ix_(ry, rx)] = -np.inf
        out[i] = m.max()
    return out


def _auto_similarite(A, exclusion: int = 3):
    """Pic secondaire de l'autocorrélation normalisée de chaque tuile (hors voisinage de l'origine). Proche de 1 : la
    tuile ressemble à elle-même décalée (trame de plantation), donc tout décalage mesuré y est ambigu."""
    n = A.shape[-1]
    han = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    F = np.fft.fft2((A - A.mean((1, 2), keepdims=True)) * han)
    ac = np.fft.ifft2(F * np.conj(F)).real
    ac /= ac[:, :1, :1]
    r = np.arange(-exclusion, exclusion + 1) % n
    ac[:, r[:, None], r[None, :]] = -np.inf
    return ac.reshape(len(ac), -1).max(1)


def verifier_recalage(a: np.ndarray, b: np.ndarray, res_m: float = RES_CIBLE, fenetre: int = 64, pas: int | None = None,
                      pic_min: float = 0.08, valide_min: float = 0.95, tolerance_px: float = 0.5,
                      ratio_max: float = 0.7, auto_similarite_max: float = 0.6) -> dict:
    """Décalage de b par rapport à a (deux bandes 2D sur la MÊME grille), par corrélation de phase sur tuiles.

    Même estimateur que le garde-fou G5 (olv6_inference.phase_shift, importé, non modifié), avec deux filtres de
    fiabilité : pic ≥ pic_min ; pas d'ambiguïté périodique, c'est-à-dire second pic ≤ ratio_max × pic principal ET
    auto-similarité de la tuile de référence ≤ auto_similarite_max (pic secondaire de son autocorrélation).
    Les pixels sans donnée (NaN) doivent être masqués par l'appelant : un fond identique aux deux dates (masque de
    parcelles, bords noirs) ancrerait artificiellement la corrélation sur un décalage nul. Verdict :
    aligne (médiane et dispersion ≤ tolérance), decalage_global (translation cohérente, corrigeable),
    deformation_locale (décalages dispersés : orthorectification différente, correction non triviale),
    non_verifiable (moins de 3 tuiles fiables)."""
    from olv6_inference import phase_shift
    if a.shape != b.shape:
        raise ValueError("verifier_recalage : les deux bandes doivent être sur la même grille.")
    pas = pas or fenetre
    tuiles, pos = [], []
    for r in range(0, a.shape[0] - fenetre + 1, pas):
        for c in range(0, a.shape[1] - fenetre + 1, pas):
            ta, tb = a[r:r + fenetre, c:c + fenetre], b[r:r + fenetre, c:c + fenetre]
            ok = np.isfinite(ta) & np.isfinite(tb)
            if ok.mean() < valide_min or np.nanstd(ta) == 0 or np.nanstd(tb) == 0:
                continue
            ta = np.where(ok, ta, np.nanmean(ta[ok])); tb = np.where(ok, tb, np.nanmean(tb[ok]))
            tuiles.append((ta, tb)); pos.append((r, c))
    if not tuiles:
        return {"verdict": "non_verifiable", "tuiles": 0, "tuiles_fiables": 0}
    A = np.stack([t[0] for t in tuiles]).astype(np.float32)
    B = np.stack([t[1] for t in tuiles]).astype(np.float32)
    dy, dx, pk = phase_shift(A, B)
    second = _second_pic(A, B, dy, dx)
    ratio = second / np.maximum(pk, 1e-9)
    autosim = _auto_similarite(A)
    ambigu = (ratio > ratio_max) | (autosim > auto_similarite_max)
    f = (pk >= pic_min) & ~ambigu
    out = {"tuiles": len(tuiles), "tuiles_fiables": int(f.sum()), "tuiles_pic_faible": int((pk < pic_min).sum()),
           "tuiles_ambigues_periodicite": int(((pk >= pic_min) & ambigu).sum()), "fenetre_px": fenetre, "pic_min": pic_min,
           "ratio_second_pic_max": ratio_max, "auto_similarite_max": auto_similarite_max,
           "auto_similarite_mediane": round(float(np.median(autosim)), 3)}
    if f.sum() < 3:
        return out | {"verdict": "non_verifiable",
                      "motif": "moins de 3 tuiles à pic net (texture insuffisante, changement ou trame de plantation périodique)"}
    mdy, mdx = float(np.median(dy[f])), float(np.median(dx[f]))
    disp = float(np.median(np.hypot(dy[f] - mdy, dx[f] - mdx)))
    norme = math.hypot(mdy, mdx)
    verdict = ("deformation_locale" if disp > tolerance_px else "aligne" if norme <= tolerance_px else "decalage_global")
    return out | {"verdict": verdict, "decalage_median_px": [round(mdy, 3), round(mdx, 3)],
                  "decalage_median_m": [round(mdy * res_m, 3), round(mdx * res_m, 3)], "norme_px": round(norme, 3),
                  "dispersion_px": round(disp, 3), "pic_median": round(float(np.median(pk[f])), 3),
                  "convention": "décalage (lignes, colonnes) à appliquer à la position dans b pour retrouver a"}


# =============================================================================================== 6. harmonisation radiométrique
def _regression_orthogonale(x, y):
    """Droite y = o + g·x minimisant les distances orthogonales (axe majeur) : symétrique en x et y, adaptée quand les
    deux images sont bruitées (régression ordinaire biaisée vers 0)."""
    mx, my = x.mean(), y.mean()
    sxx, syy, sxy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean(), ((x - mx) * (y - my)).mean()
    if abs(sxy) < 1e-15:
        return 1.0, my - mx
    g = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4 * sxy ** 2)) / (2 * sxy)
    return g, my - g * mx


def harmoniser_radiometrie(reference: np.ndarray, cible: np.ndarray, masque=None, k_sigma: float = 2.5, iterations: int = 6,
                           part_pif_min: float = 0.3, echantillon_max: int = 400_000, graine: int = 0,
                           correlation_min: float = 0.6) -> tuple:
    """Normalisation radiométrique RELATIVE de `cible` vers `reference` ([bandes, h, w], même grille, mêmes rôles).

    Méthode : pour chaque bande, cible' = offset + gain × cible, estimé par régression orthogonale sur les pixels
    pseudo-invariants (PIF), sélectionnés itérativement : un pixel est invariant si ses résidus standardisés (MAD) sont
    < k_sigma sur TOUTES les bandes. Transformation globale et affine par bande : elle corrige un écart d'étalonnage,
    d'atmosphère ou d'éclairement uniforme, mais ne peut pas effacer un changement local (arbre disparu). Exclus à
    dessein : égalisation d'histogramme, appariement moyenne/écart-type par image, normalisation locale — ils absorbent
    une partie des changements réels. Refus si moins de `part_pif_min` des pixels sont invariants (changement trop étendu
    ou images non comparables), ou si la corrélation cible/référence sur les PIF est < `correlation_min` pour une
    bande (images non recalées ou contenus différents : une droite ajustée sur un nuage sans relation écraserait tout
    contraste). Les pixels de valeur identique sur toutes les bandes (fond noir, saturation, remplissage) sont exclus de
    l'ajustement : ils formeraient un amas dégénéré. Renvoie (cible harmonisée float32, rapport)."""
    if reference.shape != cible.shape:
        raise ValueError("harmoniser_radiometrie : mêmes dimensions requises.")
    ok = np.isfinite(reference).all(0) & np.isfinite(cible).all(0)
    if reference.shape[0] >= 2:
        ok &= ~(reference == reference[:1]).all(0) & ~(cible == cible[:1]).all(0)
    if masque is not None:
        ok &= masque
    idx = np.flatnonzero(ok)
    if idx.size < 1000:
        raise PretraitementRefuse(f"Harmonisation : {idx.size} pixels communs valides (< 1000).")
    rng = np.random.default_rng(graine)
    if idx.size > echantillon_max:
        idx = rng.choice(idx, echantillon_max, replace=False)
    nb = reference.shape[0]
    X = cible.reshape(nb, -1)[:, idx].astype(np.float64)
    Y = reference.reshape(nb, -1)[:, idx].astype(np.float64)
    pif = np.ones(idx.size, bool)
    gains, offsets = np.ones(nb), np.zeros(nb)
    for _ in range(iterations):
        z = np.zeros((nb, idx.size))
        for k in range(nb):
            gains[k], offsets[k] = _regression_orthogonale(X[k, pif], Y[k, pif])
            r = (Y[k] - (offsets[k] + gains[k] * X[k])) / math.sqrt(1 + gains[k] ** 2)
            mad = max(1.4826 * np.median(np.abs(r[pif] - np.median(r[pif]))), 1e-3 * float(np.std(r[pif]))) + 1e-12
            z[k] = np.abs(r - np.median(r[pif])) / mad
        nouveau = (z < k_sigma).all(0)
        if nouveau.sum() < 100 or (nouveau == pif).all():
            pif = nouveau if nouveau.sum() >= 100 else pif
            break
        pif = nouveau
    part = float(pif.mean())
    rapport = {"methode": "regression orthogonale sur pixels pseudo-invariants (globale, affine, par bande)",
               "gains": np.round(gains, 5).tolist(), "offsets": np.round(offsets, 6).tolist(), "part_pif": round(part, 4),
               "pixels_utilises": int(idx.size), "k_sigma": k_sigma}
    corr = [float(np.corrcoef(X[k, pif], Y[k, pif])[0, 1]) for k in range(nb)]
    rapport["correlation_pif"] = [round(c, 3) for c in corr]
    if min(corr) < correlation_min:
        raise PretraitementRefuse(f"Harmonisation refusée : corrélation cible/référence sur les pixels invariants "
                                  f"{[round(c, 2) for c in corr]} < {correlation_min} (images non recalées ou contenus "
                                  "différents) : aucune relation radiométrique fiable.")
    if part < part_pif_min:
        raise PretraitementRefuse(f"Harmonisation refusée : {part:.0%} de pixels invariants (< {part_pif_min:.0%}) ; "
                                  "changement trop étendu ou images non comparables.")
    rmse = lambda m, Xh: [round(float(np.sqrt(np.mean((Y[k, m] - Xh[k, m]) ** 2))), 6) for k in range(nb)]  # noqa: E731
    Xh = offsets[:, None] + gains[:, None] * X
    rapport |= {"rmse_pif_avant": rmse(pif, X), "rmse_pif_apres": rmse(pif, Xh),
                "ecart_moyen_hors_pif_avant": [round(float(np.mean(np.abs(Y[k, ~pif] - X[k, ~pif]))), 6) if (~pif).any() else None for k in range(nb)],
                "ecart_moyen_hors_pif_apres": [round(float(np.mean(np.abs(Y[k, ~pif] - Xh[k, ~pif]))), 6) if (~pif).any() else None for k in range(nb)]}
    out = (offsets[:, None, None] + gains[:, None, None] * cible.astype(np.float64)).astype(np.float32)
    return out, rapport


# =============================================================================================== 7. chaîne complète
def preparer_paire(avant, apres, roles=("R", "G", "B"), res: float = RES_CIBLE, profils=None, harmoniser: bool = False,
                   grille: Grille | None = None, verifier_bandes_avec: tuple | None = None) -> dict:
    """Prépare deux images sur une grille commune alignée à `res`, SANS inférence. Chaque étape est journalisée.

    Renvoie {"grille", "avant", "apres" (tableaux float32 [k, h, w], unités d'origine), "masque", "journal"}.
    `harmoniser=True` ajoute "apres_harmonise" (référence = avant) ; jamais appliqué au chemin Siamese v2."""
    pa, pb = profils or (ms.profiler(avant), ms.profiler(apres))
    journal = {"profils": [pa.resume(), pb.resume()]}
    grille = grille or grille_commune(avant, apres, res=res)
    journal["grille"] = {"crs": grille.crs, "res_m": grille.res, "taille": [grille.height, grille.width],
                         "bounds": [round(v, 3) for v in grille.bounds]}
    A, ja = reechantillonner(avant, pa, grille, roles)
    B, jb = reechantillonner(apres, pb, grille, roles)
    journal["reechantillonnage"] = {"avant": ja, "apres": jb}
    journal["radiometrie"] = {"avant": decrire_radiometrie(pa), "apres": decrire_radiometrie(pb)}
    ma, ca = masque_validite(A)
    mb, cb = masque_validite(B)
    m = ma & mb
    journal["masquage"] = {"avant": ca, "apres": cb, "part_commune_valide": round(float(m.mean()), 4)}
    A[:, ~m] = np.nan; B[:, ~m] = np.nan
    bande = roles.index("R") if "R" in roles else 0
    journal["recalage"] = verifier_recalage(A[bande], B[bande], grille.res)
    out = {"grille": grille, "avant": A, "apres": B, "masque": m, "journal": journal}
    if harmoniser:
        try:
            out["apres_harmonise"], journal["harmonisation"] = harmoniser_radiometrie(A, B, m)
        except PretraitementRefuse as e:
            journal["harmonisation"] = {"refus": str(e)}
    journal["inference"] = "aucune : prétraitement seul (phase 2)"
    return out
