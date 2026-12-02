"""Configuration du service d'inférence (variables d'environnement)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # racine Project-JEE_DL
SCRIPTS = ROOT / "scripts"

# Dossier de stockage partagé avec Spring Boot (fichiers importés + résultats des analyses).
STORAGE = Path(os.environ.get("OLIVESMART_STORAGE", ROOT / "storage")).resolve()
ANALYSES_DIR = STORAGE / "analyses"

# Racines dans lesquelles l'API accepte de lire des fichiers référencés (lecture seule) :
# le stockage partagé et, en option, le dossier data/ (données OQDS pour les tests d'intégration).
_extra = [p for p in os.environ.get("OLIVESMART_READ_ROOTS", os.pathsep.join([str(ROOT / "data"), str(ROOT / "donnees_maroc")])).split(os.pathsep) if p]
READ_ROOTS = [STORAGE] + [Path(p).resolve() for p in _extra]

THREADS = int(os.environ.get("OLIVESMART_THREADS", "8"))
# Une seule analyse à la fois : chaque analyse charge deux fenêtres de raster en mémoire.
MAX_WORKERS = int(os.environ.get("OLIVESMART_WORKERS", "1"))

# Mode EXPLORATORY (entrées hors du domaine validé, exécutables après sélection explicite des bandes) : DÉSACTIVÉ par défaut.
# Même activé, une demande doit le réclamer (autoriser_exploratoire=true) et seules les paires 8 bits à 0,5 m sont
# exécutables en phase 1 ; réflectance et orthomosaïques drone restent refusées.
EXPLORATOIRE_ACTIVABLE = os.environ.get("OLIVESMART_EXPLORATOIRE", "0").strip().lower() in ("1", "true", "oui", "yes")
