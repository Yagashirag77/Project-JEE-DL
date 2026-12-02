"""File d'analyses persistée sur disque : storage/analyses/<id>/{requete,statut}.json + sorties de l'inférence.

Statuts : EN_ATTENTE → EN_COURS → TERMINEE | ECHEC. Une analyse interrompue par un redémarrage passe en ECHEC
(elle n'est jamais présentée comme terminée).
"""
from __future__ import annotations

import json
import threading
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import config
from .inference import executer_analyse

EN_ATTENTE, EN_COURS, TERMINEE, ECHEC = "EN_ATTENTE", "EN_COURS", "TERMINEE", "ECHEC"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class GestionnaireAnalyses:
    def __init__(self, modele_getter, dossier: Path = config.ANALYSES_DIR, workers: int = config.MAX_WORKERS):
        self.dossier = Path(dossier); self.dossier.mkdir(parents=True, exist_ok=True)
        self._modele = modele_getter
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="analyse")
        self._lock = threading.Lock()
        self._reprendre_apres_redemarrage()

    # ------------------------------------------------------------------ persistance
    def _statut_path(self, aid):
        return self.dossier / aid / "statut.json"

    def lire_statut(self, aid: str) -> dict | None:
        p = self._statut_path(aid)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _ecrire_statut(self, aid, **maj):
        with self._lock:
            st = self.lire_statut(aid) or {}
            st.update(maj)
            tmp = self._statut_path(aid).with_suffix(".tmp")
            tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._statut_path(aid))
            return st

    def _reprendre_apres_redemarrage(self):
        for p in self.dossier.glob("*/statut.json"):
            st = json.loads(p.read_text(encoding="utf-8"))
            if st.get("statut") in (EN_ATTENTE, EN_COURS):
                self._ecrire_statut(st["id"], statut=ECHEC, fin=_now(),
                                    erreur={"type": "INTERROMPUE", "message": "Analyse interrompue par un redémarrage du service ; la relancer."})

    # ------------------------------------------------------------------ API
    def soumettre(self, requete: dict) -> dict:
        aid = uuid.uuid4().hex
        (self.dossier / aid).mkdir(parents=True)
        (self.dossier / aid / "requete.json").write_text(json.dumps(requete, indent=2, ensure_ascii=False), encoding="utf-8")
        st = self._ecrire_statut(aid, id=aid, statut=EN_ATTENTE, etape="en file d'attente", cree_le=_now(), debut=None,
                                 fin=None, erreur=None, statut_lot=None, reference_externe=requete.get("reference_externe"),
                                 route=requete.get("route"))
        self._pool.submit(self._executer, aid, requete)
        return st

    def lister(self) -> list[dict]:
        out = [json.loads(p.read_text(encoding="utf-8")) for p in self.dossier.glob("*/statut.json")]
        return sorted(out, key=lambda s: s.get("cree_le") or "", reverse=True)

    def resultats(self, aid: str) -> dict | None:
        p = self.dossier / aid / "resultats.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def _executer(self, aid, requete):
        self._ecrire_statut(aid, statut=EN_COURS, debut=_now(), etape="démarrage")
        try:
            modele = self._modele()
            if modele is None:
                raise RuntimeError("Modèle non chargé.")
            res = executer_analyse(modele, requete, self.dossier / aid,
                                   progression=lambda m: self._ecrire_statut(aid, etape=m))
            self._ecrire_statut(aid, statut=TERMINEE, fin=_now(), etape="terminée", statut_lot=res["statut_lot"],
                                nb_arbres=res["resume"]["arbres"])
        except Exception as e:   # noqa: BLE001 — toute erreur doit finir en statut ECHEC explicite
            from olv6_inference import ErreurDonnees
            typ = "DONNEES_INVALIDES" if isinstance(e, ErreurDonnees) else "ERREUR_INTERNE"
            (self.dossier / aid / "erreur.log").write_text(traceback.format_exc(), encoding="utf-8")
            self._ecrire_statut(aid, statut=ECHEC, fin=_now(), etape="échec", erreur={"type": typ, "message": str(e)})

    def arreter(self):
        self._pool.shutdown(wait=False, cancel_futures=True)
