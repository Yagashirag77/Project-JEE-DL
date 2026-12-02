"""Adaptateur entre l'API et le contrôle d'entrée multi-source scripts/olv6_multisource.py (aucune logique dupliquée)."""
from __future__ import annotations

import copy

from . import config
from .inference import CheminRefuse, resoudre_chemin  # noqa: F401 — sys.path vers scripts/ est posé par .inference

import olv6_multisource as ms  # noqa: E402

CODES_HTTP = {  # code d'erreur renvoyé par POST /analyses selon la route
    ms.REJECTED: "ENTREE_REJETEE",
    ms.SPECIALIZED: "MODELE_SPECIALISE_REQUIS",
}


def profil_compact(p: ms.Profil) -> dict:
    """Résumé lisible d'un profil (le profil complet est renvoyé par /images/profil)."""
    return {"fichier": p.chemin.replace("\\", "/").split("/")[-1], "type_detecte": p.type_detecte, "type_declare": p.type_declare,
            "type_retenu": p.type_retenu, "coherence_declaration": p.coherence_declaration, "n_bandes": p.n_bandes,
            "roles_bandes": p.roles_bandes, "source_roles": p.source_roles, "dtype": p.dtype, "radiometrie": p.radiometrie,
            "nodata": p.nodata, "part_invalide": p.part_invalide, "crs": p.crs, "resolution_native_m": p.resolution_native_m,
            "date_acquisition": p.date_acquisition, "source_date": p.source_date, "capteur": p.capteur,
            "source_capteur": p.source_capteur, "plausibilite_spectrale": p.plausibilite_spectrale.get("statut")}


def profiler_chemin(chemin: str, type_declare=None, capteur=None, date=None, bandes=None) -> ms.Profil:
    return ms.profiler(resoudre_chemin(chemin), type_declare, capteur, date, bandes)


def decision_illisible(cote: str, err: Exception) -> dict:
    return {"route": ms.REJECTED, "description_route": ms.ROUTES[ms.REJECTED], "codes": ["FICHIER_ILLISIBLE"],
            "motifs": [f"image {cote} : {err}"], "avertissements": [], "controles": [], "paire": {}, "bandes_rgb": [],
            "modele_requis": None, "inference_autorisee": False, "raison_inference": "fichier illisible", "pretraitements": [],
            "profils": []}


def evaluer_images(images: list[dict]) -> dict:
    """images : [{chemin, type_declare, capteur, date, bandes}, …] → décision de routage + profils compacts."""
    profils = []
    for i, im in enumerate(images):
        try:
            profils.append(profiler_chemin(im["chemin"], im.get("type_declare"), im.get("capteur"), im.get("date"), im.get("bandes")))
        except ms.EntreeIllisible as e:
            return decision_illisible(str(i + 1), e)
    d = ms.evaluer(profils)
    d["profils"] = [profil_compact(p) for p in profils]
    d["mode_exploratoire_activable"] = config.EXPLORATOIRE_ACTIVABLE
    return d


def route_si_paire_homogene(p: ms.Profil) -> dict:
    """Route qu'obtiendrait cette image associée à une seconde image du même type et du même capteur (date inconnue)."""
    q = copy.deepcopy(p)
    q.date_acquisition, q.source_date = None, None
    d = ms.evaluer([p, q])
    return {k: d[k] for k in ("route", "codes", "motifs", "inference_autorisee", "raison_inference", "modele_requis")}
