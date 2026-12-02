"""OliveSmart OLV-6 — service d'inférence FastAPI (Siamese CNN v2, 5 modèles ONNX, garde-fous G1–G5).

Lancement (depuis la racine du projet) :
  .venv/Scripts/python -m uvicorn services.inference_api.app.main:app --port 8000
Documentation interactive : http://localhost:8000/docs
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from typing import Literal
from pydantic import BaseModel, Field

from . import compatibilite as compat
import olv6_coordonnees as coord  # noqa: E402  (scripts/ ajouté au chemin par compatibilite)
from . import config
from . import couronnes
from .inference import AVERTISSEMENT, CheminRefuse, core, resoudre_chemin
from .jobs import TERMINEE, GestionnaireAnalyses

ms = compat.ms

ETAT = {"modele": None, "erreur_modele": None, "jobs": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ETAT["modele"] = core.charger_modele(config.THREADS)
    except Exception as e:  # noqa: BLE001 — le service démarre, /health signale l'erreur
        ETAT["erreur_modele"] = f"{type(e).__name__}: {e}"
    ETAT["jobs"] = GestionnaireAnalyses(lambda: ETAT["modele"])
    couronnes.demarrer()          # détecteur de couronnes : indépendant du Siamese v2
    yield
    ETAT["jobs"].arreter()
    couronnes.arreter()


app = FastAPI(title="OliveSmart — inférence OLV-6", version="1.0.0", lifespan=lifespan,
              description="Détection de la disparition apparente d'oliviers entre deux dates (Siamese CNN v2). " + AVERTISSEMENT
                          + " Routes /couronnes : détection de couronnes sur images drone (YOLO11n), parcours distinct.")
app.include_router(couronnes.router)


_DESC_TYPE = "Type d'image déclaré : " + ", ".join(ms.TYPES)
_DESC_BANDES = "Rôle de CHAQUE bande, dans l'ordre du fichier (R, G, B, NIR, RE, PAN, AUTRE) ; seulement si le fichier ne les déclare pas"


class DeclarationsImages(BaseModel):
    """Déclarations facultatives de l'utilisateur, confrontées aux métadonnées (jamais substituées à une métadonnée lue)."""
    type_image_avant: str | None = Field(None, description=_DESC_TYPE)
    type_image_apres: str | None = Field(None, description=_DESC_TYPE)
    capteur_avant: str | None = Field(None, description="Capteur (ex. WorldView-2) si absent des métadonnées")
    capteur_apres: str | None = Field(None, description="Capteur de l'image après")
    date_avant: str | None = Field(None, description="Date d'acquisition AAAA-MM-JJ si absente des métadonnées")
    date_apres: str | None = Field(None, description="Date d'acquisition de l'image après")
    bandes_avant: list[str] | None = Field(None, description=_DESC_BANDES)
    bandes_apres: list[str] | None = Field(None, description=_DESC_BANDES)

    def images(self, avant: str, apres: str | None) -> list[dict]:
        return [{"chemin": avant, "type_declare": self.type_image_avant, "capteur": self.capteur_avant,
                 "date": self.date_avant, "bandes": self.bandes_avant},
                {"chemin": apres, "type_declare": self.type_image_apres, "capteur": self.capteur_apres,
                 "date": self.date_apres, "bandes": self.bandes_apres}]


class DemandeAnalyse(DeclarationsImages):
    image_avant: str = Field(..., description="Chemin du GeoTIFF RGB de la date initiale (relatif au stockage partagé, ou absolu dans une racine autorisée)")
    image_apres: str = Field(..., description="Chemin du GeoTIFF RGB de la date finale")
    arbres: str = Field(..., description="Chemin du fichier d'arbres (GeoJSON, GPKG, SHP, ou CSV x,y avec crs_csv)")
    crs_csv: str | None = Field(None, description="CRS des colonnes x, y si le fichier d'arbres est un CSV (ex. EPSG:32629)")
    corriger_recalage: bool = Field(False, description="Recaler les patches au lieu de signaler G5")
    reference_externe: str | None = Field(None, description="Identifiant de l'analyse côté Spring Boot (traçabilité)")
    autoriser_exploratoire: bool = Field(False, description="Accepter la route EXPLORATORY (si le service l'autorise) : résultats non validés")
    precision_coordonnees: float | Literal["auto"] | None = Field(
        None, description="Nouveaux imports : pas d'arrondi des coordonnées des arbres en mètres, ou « auto » (lu dans le "
                          "fichier). Absent = règle historique d'attribution du pixel (chemin de reproduction inchangé).")


class DemandeCompatibilite(DeclarationsImages):
    image_avant: str
    image_apres: str | None = Field(None, description="Absente : demande mono-image (aucun modèle mono-date validé)")


class DemandeProfil(BaseModel):
    chemin: str
    type_declare: str | None = Field(None, description=_DESC_TYPE)
    capteur: str | None = None
    date: str | None = None
    bandes: list[str] | None = Field(None, description=_DESC_BANDES)


def _verifier_types(*types):
    for t in types:
        if t is not None and t not in ms.TYPES:
            raise HTTPException(400, detail={"code": "TYPE_INCONNU", "message": f"Type déclaré inconnu : {t}",
                                             "types_admis": list(ms.TYPES)})


def _jobs() -> GestionnaireAnalyses:
    return ETAT["jobs"]


@app.get("/health")
def health():
    ok = ETAT["modele"] is not None
    body = {"statut": "ok" if ok else "degrade", "modele_charge": ok, "erreur_modele": ETAT["erreur_modele"],
            "analyses_en_cours": sum(1 for s in _jobs().lister() if s["statut"] in ("EN_ATTENTE", "EN_COURS")),
            "stockage": str(config.STORAGE),
            # parcours distinct : n'affecte pas le code HTTP (qui ne reflète que le modèle d'analyse temporelle)
            "detecteur_couronnes_charge": couronnes.ETAT["modele"] is not None,
            "erreur_detecteur_couronnes": couronnes.ETAT["erreur"]}
    return JSONResponse(body, status_code=200 if ok else 503)


@app.get("/model/info")
def model_info():
    if ETAT["modele"] is None:
        raise HTTPException(503, detail={"code": "MODELE_INDISPONIBLE", "message": ETAT["erreur_modele"]})
    return {**ETAT["modele"].info, "avertissement": AVERTISSEMENT}


@app.post("/analyses", status_code=202)
def creer_analyse(demande: DemandeAnalyse):
    if ETAT["modele"] is None:
        raise HTTPException(503, detail={"code": "MODELE_INDISPONIBLE", "message": ETAT["erreur_modele"]})
    for champ in ("image_avant", "image_apres", "arbres"):   # validation immédiate des références de fichiers
        try:
            resoudre_chemin(getattr(demande, champ))
        except CheminRefuse as e:
            raise HTTPException(400, detail={"code": "FICHIER_INVALIDE", "champ": champ, "message": str(e)})
    if demande.arbres.lower().endswith(".csv") and not demande.crs_csv:
        raise HTTPException(400, detail={"code": "CRS_MANQUANT", "champ": "crs_csv",
                                         "message": "crs_csv est obligatoire pour un fichier d'arbres CSV."})
    _verifier_types(demande.type_image_avant, demande.type_image_apres)
    tolerance = None
    if demande.precision_coordonnees is not None:
        try:
            if demande.precision_coordonnees == "auto":
                q = coord.precision_depuis_fichier(resoudre_chemin(demande.arbres), None)["quantum_m"]
            elif demande.precision_coordonnees <= 0:
                raise ValueError("precision_coordonnees doit être > 0")
            else:
                q = float(demande.precision_coordonnees)
            tolerance = coord.tolerance_bord(q, 0.5)
        except coord.PrecisionInsuffisante as e:
            raise HTTPException(400, detail={"code": "PRECISION_INSUFFISANTE", "champ": "precision_coordonnees", "message": str(e)})
        except ValueError as e:
            raise HTTPException(400, detail={"code": "PRECISION_ILLISIBLE", "champ": "precision_coordonnees", "message": str(e)})
    # Contrôle d'entrée multi-source : AUCUNE analyse n'est mise en file (donc aucun score) hors des routes autorisées.
    d = compat.evaluer_images(demande.images(demande.image_avant, demande.image_apres))
    route = d["route"]
    refus = None
    if route in compat.CODES_HTTP:
        refus = (compat.CODES_HTTP[route], d["description_route"])
    elif route == ms.EXPLORATORY:
        if not config.EXPLORATOIRE_ACTIVABLE:
            refus = ("EXPLORATOIRE_DESACTIVE", "Entrées hors du domaine validé ; le mode exploratoire est désactivé sur ce service.")
        elif not demande.autoriser_exploratoire:
            refus = ("EXPLORATOIRE_NON_DEMANDE", "Entrées hors du domaine validé ; préciser autoriser_exploratoire=true "
                     "pour obtenir des résultats non validés.")
        elif not d["inference_autorisee"]:
            refus = ("INFERENCE_NON_AUTORISEE", d["raison_inference"])
    if refus:
        raise HTTPException(422, detail={"code": refus[0], "route": route, "message": refus[1], "compatibilite": d})
    requete = demande.model_dump() | {"route": route, "bandes_rgb": d["bandes_rgb"], "tolerance_bord_px": tolerance,
                                      "compatibilite": {k: d[k] for k in ("route", "codes", "avertissements", "profils",
                                                                          "pretraitements", "mode_entree")}}
    st = _jobs().soumettre(requete)
    return {**st, "route": route, "mode_entree": d["mode_entree"], "avertissements_entree": d["avertissements"],
            "liens": {"statut": f"/analyses/{st['id']}", "resultats": f"/analyses/{st['id']}/results"}}


# ------------------------------------------------------------------------------------------- contrôle d'entrée
@app.post("/images/profil")
def profil_image(demande: DemandeProfil):
    """Profil d'une image (bandes, résolution native, CRS, radiométrie, nodata, date, capteur, type) — aucune inférence."""
    _verifier_types(demande.type_declare)
    try:
        p = compat.profiler_chemin(demande.chemin, demande.type_declare, demande.capteur, demande.date, demande.bandes)
    except CheminRefuse as e:
        raise HTTPException(400, detail={"code": "FICHIER_INVALIDE", "champ": "chemin", "message": str(e)})
    except ms.EntreeIllisible as e:
        raise HTTPException(422, detail={"code": "FICHIER_ILLISIBLE", "message": str(e)})
    return {"profil": p.resume(), "controles_siamese_v2": ms.controles_image(p),
            "route_si_paire_homogene": compat.route_si_paire_homogene(p)}


@app.post("/compatibilite")
def compatibilite(demande: DemandeCompatibilite):
    """Route qu'obtiendrait une demande (2 images = paire temporelle), sans créer d'analyse."""
    _verifier_types(demande.type_image_avant, demande.type_image_apres)
    images = demande.images(demande.image_avant, demande.image_apres)
    if demande.image_apres is None:
        images = images[:1]
    for i, im in enumerate(images):
        try:
            resoudre_chemin(im["chemin"])
        except CheminRefuse as e:
            raise HTTPException(400, detail={"code": "FICHIER_INVALIDE", "champ": ("image_avant", "image_apres")[i],
                                             "message": str(e)})
    return compat.evaluer_images(images)


@app.get("/routes")
def routes():
    """Documentation des routes, des types d'images et de l'état du mode exploratoire."""
    return {"routes": ms.ROUTES, "types": ms.TYPES, "roles_bandes": list(ms.ROLES_VALIDES),
            "mode_exploratoire_activable": config.EXPLORATOIRE_ACTIVABLE,
            "domaine_siamese_v2": {"type": "satellite_rgb", "radiometrie": "uint8", "bandes": "R, G, B déclarées par le fichier",
                                   "resolution_native_m": [ms.RES_CIBLE - ms.TOL_DOMAINE, ms.RES_CIBLE + ms.TOL_DOMAINE],
                                   "capteur": "WorldView-2 (ou non renseigné, signalé)", "crs": "projeté"}}


@app.get("/analyses")
def lister_analyses():
    return _jobs().lister()


@app.get("/analyses/{aid}")
def statut_analyse(aid: str):
    st = _jobs().lire_statut(aid) if aid.isalnum() else None
    if st is None:
        raise HTTPException(404, detail={"code": "ANALYSE_INCONNUE", "message": f"Analyse {aid} inconnue."})
    return st


@app.get("/analyses/{aid}/results")
def resultats_analyse(aid: str):
    st = statut_analyse(aid)
    if st["statut"] != TERMINEE:
        raise HTTPException(409, detail={"code": "RESULTATS_NON_DISPONIBLES", "statut": st["statut"],
                                         "erreur": st.get("erreur"),
                                         "message": f"L'analyse est {st['statut']} : pas de résultats."})
    res = _jobs().resultats(aid)
    return {"id": aid, **res}


@app.get("/analyses/{aid}/results.geojson")
def resultats_geojson(aid: str):
    st = statut_analyse(aid)
    p = config.ANALYSES_DIR / aid / "alertes.geojson"
    if st["statut"] != TERMINEE or not p.exists():
        raise HTTPException(409, detail={"code": "RESULTATS_NON_DISPONIBLES", "statut": st["statut"]})
    return FileResponse(p, media_type="application/geo+json", filename=f"alertes_{aid}.geojson")
