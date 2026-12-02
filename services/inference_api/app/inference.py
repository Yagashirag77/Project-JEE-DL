"""Adaptateur entre l'API et le module d'inférence unique scripts/olv6_inference.py (aucune logique dupliquée)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from . import config

sys.path.insert(0, str(config.SCRIPTS))
import olv6_inference as core  # noqa: E402

DECISIONS_ALERTE = {"alerte_forte", "alerte_a_verifier"}
DECISIONS_NON_EVALUABLE = {"image_non_exploitable", "bloc_atypique", "recalage_douteux"}
AVERTISSEMENT = ("Les scores estiment la disparition apparente d'une couronne entre deux dates. "
                 "Ce n'est pas un diagnostic phytosanitaire : toute alerte doit être vérifiée sur le terrain.")


class CheminRefuse(ValueError):
    pass


def resoudre_chemin(chemin: str) -> Path:
    """Chemin relatif au stockage partagé, ou absolu à l'intérieur d'une racine autorisée (pas de traversée)."""
    p = Path(chemin)
    p = (config.STORAGE / p).resolve() if not p.is_absolute() else p.resolve()
    if not any(p == r or r in p.parents for r in config.READ_ROOTS):
        raise CheminRefuse(f"Chemin hors des dossiers autorisés : {chemin}")
    if not p.is_file():
        raise CheminRefuse(f"Fichier introuvable : {chemin}")
    return p


def categorie(decision: str) -> str:
    if decision == "lot_suspendu":
        return "suspendu"
    if decision in DECISIONS_ALERTE:
        return "alerte"
    if decision in DECISIONS_NON_EVALUABLE:
        return "non_evaluable"
    return "non_alerte"


def executer_analyse(modele, requete: dict, dossier: Path, progression=None) -> dict:
    bandes = requete.get("bandes_rgb") or [None, None]   # indices R, G, B décidés par le contrôle d'entrée
    trees, resume = core.analyser(modele, resoudre_chemin(requete["image_avant"]), resoudre_chemin(requete["image_apres"]),
                                  resoudre_chemin(requete["arbres"]), requete.get("crs_csv"),
                                  bool(requete.get("corriger_recalage", False)), progression,
                                  bandes_avant=bandes[0], bandes_apres=bandes[1],
                                  tolerance_bord_px=requete.get("tolerance_bord_px"))
    core.ecrire_sorties(trees, resume, dossier)        # mêmes fichiers que le script en ligne de commande
    wgs = trees.to_crs(4326)
    statut_lot = "SUSPENDU" if resume["G4_lot_suspendu"] else "ACCEPTE"
    route = requete.get("route", "IN_DOMAIN")
    arbres = []
    for (_, t), g in zip(trees.iterrows(), wgs.geometry):
        tid = t.tree_id
        arbres.append({
            "tree_id": int(tid) if float(tid).is_integer() else str(tid),
            "lon": round(float(g.x), 7), "lat": round(float(g.y), 7), "x": float(t.geometry.x), "y": float(t.geometry.y),
            "score": float(t.score), "decision": t.decision, "decision_hors_G4": t.decision_hors_G4,
            "categorie": categorie(t.decision), "G1": bool(t.G1), "G2": bool(t.G2), "G5": bool(t.G5),
            "recalage_verifiable": bool(t.recalage_verifiable), "decalage_px": float(t.decalage_px),
            "dlum": float(t.dlum), "noir_max": float(t.noir_max), "bloc": t.bloc}
            | ({"position_ambigue": bool(t.position_ambigue)} if "position_ambigue" in trees else {}))
    res = {"statut_lot": statut_lot,
           "message_lot": ("Lot suspendu par le garde-fou G4 : aucune décision automatique n'est valable. "
                           "decision_hors_G4 n'est qu'une indication à vérifier." if statut_lot == "SUSPENDU"
                           else "Garde-fous du lot passés. Les alertes restent des hypothèses à vérifier sur le terrain."),
           "avertissement": AVERTISSEMENT, "route": route,
           "avertissements_entree": (requete.get("compatibilite") or {}).get("avertissements", []),
           "mode_entree": (requete.get("compatibilite") or {}).get("mode_entree", "STANDARD"),
           "seuil": modele.seuil, "bande_incertitude_G3": modele.calib["G3_bande"],
           "modele": {"checkpoint_sha256": modele.info["checkpoint_sha256"], "nom": modele.info["nom"]},
           "resume": resume, "arbres": arbres}
    if route == "EXPLORATORY":
        res["message_lot"] = ("EXPLORATOIRE — entrées hors du domaine validé du modèle : résultats NON VALIDÉS, "
                              "à ne pas utiliser pour une décision. " + res["message_lot"])
    (Path(dossier) / "resultats.json").write_text(json.dumps(res, ensure_ascii=False, default=_json_default), encoding="utf-8")
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
