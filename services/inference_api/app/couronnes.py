"""Détection de couronnes d'olivier (YOLO11n ONNX) : routes /couronnes/... et file de détections persistée.

Adaptateur entre l'API et le cœur unique scripts/couronnes_inference.py (aucune logique d'inférence dupliquée).
Parcours DISTINCT de l'analyse temporelle (Siamese CNN v2) : modèle, file, dossier de stockage et routes séparés.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
from .inference import CheminRefuse, resoudre_chemin
from .jobs import ECHEC, EN_COURS, TERMINEE, GestionnaireAnalyses, _now

import couronnes_inference as ci  # noqa: E402  (scripts/ ajouté au chemin par .inference)

DOSSIER = config.STORAGE / "couronnes"
ETAT = {"modele": None, "erreur": None, "jobs": None}
router = APIRouter(prefix="/couronnes", tags=["Détection des couronnes (YOLO11n)"])


class GestionnaireDetections(GestionnaireAnalyses):
    """Même mécanique que les analyses temporelles (statut.json, reprise après redémarrage en ECHEC), autre exécution."""

    def _executer(self, did, requete):
        self._ecrire_statut(did, statut=EN_COURS, debut=_now(), etape="démarrage")
        try:
            modele = self._modele()
            if modele is None:
                raise RuntimeError("Détecteur de couronnes non chargé.")
            res = ci.detecter(modele, resoudre_chemin(requete["image"]), requete["chevauchement_px"], requete.get("gsd_cm"),
                              progression=lambda m: self._ecrire_statut(did, etape=m))
            res["reference_externe"] = requete.get("reference_externe")
            ci.ecrire_sorties(res, self.dossier / did)
            self._ecrire_statut(did, statut=TERMINEE, fin=_now(), etape="terminée", nb_couronnes=res["nb_couronnes"],
                                statut_compatibilite=res["statut_compatibilite"])
        except ci.ImageIncompatible as e:   # refus découvert à la lecture (ex. JPEG tronqué) : aucune prédiction
            self._ecrire_statut(did, statut=ECHEC, fin=_now(), etape="échec", erreur={"type": e.code, "message": str(e)})
        except MemoryError:
            self._ecrire_statut(did, statut=ECHEC, fin=_now(), etape="échec",
                                erreur={"type": "MEMOIRE_INSUFFISANTE", "message": "Mémoire insuffisante pour cette image."})
        except Exception as e:  # noqa: BLE001 — toute erreur finit en ECHEC explicite
            (self.dossier / did / "erreur.log").write_text(traceback.format_exc(), encoding="utf-8")
            self._ecrire_statut(did, statut=ECHEC, fin=_now(), etape="échec", erreur={"type": "ERREUR_INTERNE", "message": str(e)})


def demarrer():
    try:
        ETAT["modele"] = ci.charger_modele(config.THREADS)
    except Exception as e:  # noqa: BLE001 — le service démarre ; l'analyse temporelle n'est pas affectée
        ETAT["erreur"] = f"{type(e).__name__}: {e}"
    ETAT["jobs"] = GestionnaireDetections(lambda: ETAT["modele"], dossier=DOSSIER, workers=1)


def arreter():
    if ETAT["jobs"] is not None:
        ETAT["jobs"].arreter()


def _jobs() -> GestionnaireDetections:
    return ETAT["jobs"]


def _modele():
    if ETAT["modele"] is None:
        raise HTTPException(503, detail={"code": "DETECTEUR_INDISPONIBLE", "message": ETAT["erreur"]})
    return ETAT["modele"]


class DemandeImage(BaseModel):
    image: str = Field(..., description="Chemin de l'image drone (JPEG, PNG ou GeoTIFF RGB 8 bits), relatif au stockage partagé "
                                        "ou absolu dans une racine autorisée")
    gsd_cm: float | None = Field(None, description="Résolution au sol (cm/px) si absente des métadonnées ; confrontée aux "
                                                   "métadonnées quand elles existent")


class DemandeDetection(DemandeImage):
    chevauchement_px: int = Field(ci.CHEVAUCHEMENT_DEFAUT, ge=0, le=600, description="Recouvrement entre tuiles de 912 × 608 px")
    reference_externe: str | None = Field(None, description="Identifiant côté Spring Boot (traçabilité)")


def _profil(demande: DemandeImage):
    try:
        chemin = resoudre_chemin(demande.image)
    except CheminRefuse as e:
        raise HTTPException(400, detail={"code": "FICHIER_INVALIDE", "champ": "image", "message": str(e)})
    try:
        return chemin, ci.profiler(chemin, demande.gsd_cm)
    except ci.ImageIncompatible as e:
        raise HTTPException(422, detail={"code": e.code, "message": str(e), "profil": _json_sur(e.profil)})


def _json_sur(o):
    return json.loads(json.dumps(o, default=str)) if o is not None else None


@router.get("/modele")
def info_modele():
    """Modèle, empreinte, seuil, prétraitement, domaine d'échelle, performances mesurées, licence."""
    return _modele().info


@router.post("/compatibilite")
def compatibilite(demande: DemandeImage):
    """Contrôle d'entrée seul (format, bandes, radiométrie, échelle) : aucune inférence. 422 si l'image est refusée."""
    _, p = _profil(demande)
    n = len(ci.grille_tuiles(p["largeur_px"], p["hauteur_px"], ci.CHEVAUCHEMENT_DEFAUT))
    return {"compatible": True, "statut_compatibilite": p["statut_compatibilite"], "avertissements": p["avertissements"],
            "tuiles_prevues": n, "profil": _json_sur(p)}


@router.post("/detections", status_code=202)
def creer_detection(demande: DemandeDetection):
    """Crée une détection asynchrone. Image refusée par le contrôle d'entrée : 422, aucune détection créée."""
    _modele()
    chemin, p = _profil(demande)
    n = len(ci.grille_tuiles(p["largeur_px"], p["hauteur_px"], demande.chevauchement_px))
    if n > ci.MAX_TUILES:
        raise HTTPException(422, detail={"code": "IMAGE_TROP_GRANDE", "message": f"{n} tuiles : limite de {ci.MAX_TUILES}."})
    st = _jobs().soumettre(demande.model_dump() | {"statut_compatibilite": p["statut_compatibilite"]})
    return {**st, "statut_compatibilite": p["statut_compatibilite"], "avertissements": p["avertissements"], "tuiles_prevues": n,
            "liens": {"statut": f"/couronnes/detections/{st['id']}", "resultats": f"/couronnes/detections/{st['id']}/resultats"}}


@router.get("/detections")
def lister():
    return _jobs().lister()


@router.get("/detections/{did}")
def statut(did: str):
    st = _jobs().lire_statut(did) if did.isalnum() else None
    if st is None:
        raise HTTPException(404, detail={"code": "DETECTION_INCONNUE", "message": f"Détection {did} inconnue."})
    return st


def _terminee(did: str) -> Path:
    st = statut(did)
    if st["statut"] != TERMINEE:
        raise HTTPException(409, detail={"code": "RESULTATS_NON_DISPONIBLES", "statut": st["statut"], "erreur": st.get("erreur"),
                                         "message": f"La détection est {st['statut']} : pas de résultats."})
    return DOSSIER / did


@router.get("/detections/{did}/resultats")
def resultats(did: str):
    d = _terminee(did)
    return {"id": did, **json.loads((d / "resultats.json").read_text(encoding="utf-8"))}


@router.get("/detections/{did}/resultats.csv")
def resultats_csv(did: str):
    return FileResponse(_terminee(did) / "couronnes.csv", media_type="text/csv", filename=f"couronnes_{did}.csv")


@router.get("/detections/{did}/resultats.geojson")
def resultats_geojson(did: str):
    p = _terminee(did) / "couronnes.geojson"
    if not p.exists():
        raise HTTPException(409, detail={"code": "IMAGE_NON_GEOREFERENCEE", "message": "Pas de GeoJSON : image sans géoréférencement."})
    return FileResponse(p, media_type="application/geo+json", filename=f"couronnes_{did}.geojson")


@router.get("/detections/{did}/apercu.jpg")
def apercu(did: str):
    return FileResponse(_terminee(did) / "apercu.jpg", media_type="image/jpeg")
