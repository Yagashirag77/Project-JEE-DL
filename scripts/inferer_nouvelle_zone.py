"""OLV-6 — inférence sur une nouvelle zone (par exemple une exploitation marocaine), prête à l'emploi.

Entrées :
  --avant  raster RGB (GeoTIFF, uint8) de la date initiale
  --apres  raster RGB de la date finale
  --arbres points ou couronnes des arbres (GeoJSON, GPKG, SHP) ou CSV avec colonnes x, y (préciser --crs-csv)
  --sortie dossier de sortie
Étapes :
  1. Les deux rasters sont rééchantillonnés à 0,5 m sur la grille du raster « avant » (WarpedVRT, bilinéaire) :
     CRS, emprise et résolution différents sont acceptés. Les arbres sont reprojetés ; une couronne devient son centroïde.
  2. Patches 32×32 centrés sur chaque arbre, normalisation de l'entraînement, ensemble de 5 Siamese v2 (ONNX).
  3. Garde-fous calibrés sur OQDS (garde_fous_resume.json) :
     G1 pixels noirs > 20 % à une date → image_non_exploitable ;
     G2 décalage médian de luminance du bloc de 250 m hors de l'intervalle d'entraînement → bloc_atypique ;
     G5 recalage : décalage estimé par corrélation de phase (fenêtre 256 m, une estimation par bloc) fiable et > 1 px
        → recalage_douteux (ou corrigé si --corriger-recalage) ;
     G4 taux d'alerte du lot hors de [1,3 % ; 7,7 %] → lot suspendu (aucune décision automatique) ;
     G3 score au-dessus de la bande d'incertitude → alerte_forte ; au-dessus du seuil → alerte_a_verifier.
  0. Contrôle d'entrée multi-source (scripts/olv6_multisource.py) : seule la route IN_DOMAIN est exécutée par défaut ;
     EXPLORATORY seulement avec --autoriser-exploratoire et pour une paire 8 bits à 0,5 m ; jamais de score sinon.
Sorties : alertes.geojson (WGS84), alertes.csv, resume.json.
Exemple :
  python scripts/inferer_nouvelle_zone.py --avant A.tif --apres B.tif --arbres arbres.geojson --sortie sorties/zone1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Toute la logique est dans olv6_inference (implémentation unique, partagée avec l'API FastAPI).
from olv6_inference import ErreurDonnees, analyser, charger_modele, ecrire_sorties  # noqa: E402
import olv6_multisource as ms  # noqa: E402
import olv6_coordonnees as co  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avant", required=True); ap.add_argument("--apres", required=True)
    ap.add_argument("--arbres", required=True); ap.add_argument("--sortie", required=True)
    ap.add_argument("--crs-csv", default=None, help="CRS des colonnes x, y si --arbres est un CSV (ex. EPSG:32629)")
    ap.add_argument("--corriger-recalage", action="store_true", help="décale les patches « après » du décalage estimé")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--capteur-avant"); ap.add_argument("--capteur-apres")
    ap.add_argument("--date-avant"); ap.add_argument("--date-apres")
    ap.add_argument("--autoriser-exploratoire", action="store_true",
                    help="exécuter une paire EXPLORATORY 8 bits à 0,5 m (résultats NON validés)")
    ap.add_argument("--precision-coordonnees", help="nouveaux imports : pas d'arrondi des coordonnées des arbres (m) ou "
                    "« auto » ; absent = règle historique d'attribution du pixel")
    a = ap.parse_args()
    tol = None
    if a.precision_coordonnees:
        q = (co.precision_depuis_fichier(a.arbres, None)["quantum_m"] if a.precision_coordonnees == "auto"
             else float(a.precision_coordonnees))
        try:
            tol = co.tolerance_bord(q, 0.5)
        except co.PrecisionInsuffisante as e:
            raise SystemExit(str(e))
        print(f"correction de précision : pas {q:.3g} m, tolérance de bord {tol:.5f} px", flush=True)
    # contrôle d'entrée multi-source (même règle que l'API) : aucun score hors des routes autorisées
    try:
        d = ms.evaluer([ms.profiler(a.avant, capteur=a.capteur_avant, date=a.date_avant),
                        ms.profiler(a.apres, capteur=a.capteur_apres, date=a.date_apres)])
    except ms.EntreeIllisible as e:
        raise SystemExit(f"REJECTED : {e}")
    print(f"route : {d['route']} ({d['mode_entree']})", flush=True)
    for x in d["avertissements"]:
        print(f"  ! {x}", flush=True)
    executable = d["route"] == ms.IN_DOMAIN or (d["route"] == ms.EXPLORATORY and a.autoriser_exploratoire
                                                 and d["inference_autorisee"])
    if not executable:
        raise SystemExit(f"{d['route']} : aucune inférence. " + " ; ".join(d["motifs"] or [d["raison_inference"] or ""]))
    modele = charger_modele(a.threads)
    try:
        trees, resume = analyser(modele, a.avant, a.apres, a.arbres, a.crs_csv, a.corriger_recalage,
                                 progression=lambda m: print(f"... {m}", flush=True),
                                 bandes_avant=d["bandes_rgb"][0], bandes_apres=d["bandes_rgb"][1], tolerance_bord_px=tol)
        resume["route"] = d["route"]
    except ErreurDonnees as e:
        raise SystemExit(str(e))
    print(f"{resume['arbres']} arbres dans l'emprise ({resume['hors_emprise']} hors emprise ignorés)", flush=True)
    ecrire_sorties(trees, resume, Path(a.sortie))
    print(json.dumps(resume, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
