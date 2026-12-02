# Légendes des figures — partie Deep Learning

Origine de chaque fichier : `index_figures.csv`. Aucune figure n'a été modifiée ; seules les légendes sont ajoutées ici (29/11/2026).

Statut : **officiel** = résultat historique gelé ; **expérimental** = analyse complémentaire ; **audit** = diagnostic des données. Les figures des deux tâches ne se comparent pas entre elles.

## Tâche A — disparition apparente (OQDS)

| Figure | Légende | Statut |
|---|---|---|
| `oqds_test_pr_auc_f1_ic95.png` | PR-AUC (gauche) et F1 au seuil fixé sur la Validation (droite) des six méthodes, sur le Test historique complet (10 205 arbres, 237 disparitions). Barres d'erreur : IC95 par bootstrap de blocs de 250 m, calculés séparément pour chaque modèle (les écarts appariés sont dans `rapport_final_dl.md`, § 2.A). Pointillé : prévalence 0,023. | officiel |
| `oqds_pr_initial_vs_v2.png` | Courbes précision-rappel sur le Test complet : Siamese v2 (ensemble, AP 0,486), Siamese initial (0,220), TCN (0,062). | officiel |
| `oqds_v2_ablations.png` | PR-AUC de **Validation** (graine 0) des configurations comparées lors de la sélection du v2 : run initial 0,166, réseau initial avec plus d'époques (`orig_longer`) 0,228, v2 16×16 0,265, **v2 32×32 retenu 0,293**, v2 32×32 focal 0,292. Ce n'est pas une mesure de Test. | officiel (sélection) |
| `oqds_v2_courbes_apprentissage.png` | Courbes d'apprentissage d'`improved_v1` : PR-AUC de Validation (gauche) et perte Train (droite) par époque, pour les 4 configurations de sélection (graine 0) et les 5 graines du v2 retenu (`v2_p32_bce` s0 à s4). Les pertes ne sont pas comparables entre fonctions de coût (BCE, focal). | officiel |
| `oqds_roc_pr_sous_ensemble_commun.png` | ROC (gauche) et précision-rappel (droite) sur le sous-ensemble commun de 8 797 arbres Test (186 disparitions) : 5 méthodes de l'Étape 1, v2 historique (A) et conditions B, C, D de la phase 2.7. | A et Étape 1 : officiels ; B, C, D : expérimental |
| `oqds_matrices_confusion_sous_ensemble_commun.png` | Matrices de confusion au seuil gelé de chaque modèle (indiqué au-dessus de chaque matrice), même sous-ensemble de 8 797 arbres ; la dernière reprend A au seuil officiel 0,7185 (identique à A). | idem |
| `oqds_pr_auc_ic95_sous_ensemble_commun.png` | PR-AUC et IC95 (bootstrap de blocs de 250 m) sur le sous-ensemble commun. Gris : méthodes officielles de l'Étape 1 ; bleu : v2 historique (A) et v2 sur 2021 recalé (B) ; rouge : réentraînés de la phase 2.7 (C, D). | A et Étape 1 : officiels ; B, C, D : expérimental |
| `oqds_recalage_pr_auc_par_graine.png` | PR-AUC Test par graine (points) et moyenne ± écart-type (noir) pour A, B, C, D et pour A′, C′ (partition à 1 km). Seuil F1 fixé par graine sur la Validation. Montre que la variabilité entre graines est du même ordre que les écarts entre conditions. | expérimental |
| `oqds_decalage_carte_vecteurs.png` | Décalage 2019 → 2021 du contenu des images : vecteurs par tuile (jaune, corrélation normalisée masquée sur la luminance) et par cellule de 1 km (rouge, à partir des points d'arbres). Vecteurs amplifiés pour la lisibilité ; décalage réel de 3,2 à 11 m. | audit |
| `oqds_decalage_points_arbres.png` | Image moyenne de luminance autour des points d'arbres sains (≈ 33 000 à 34 000 par année ; croix = position du point) pour 2019, 2020 et 2021 : la tache sombre du houppier est centrée en 2019, étirée et décentrée en 2020 et en 2021. Preuve du décalage indépendante de toute corrélation d'images. | audit |

## Tâche B — détection de couronnes (OliveTreeCrownsDb)

| Figure | Légende | Statut |
|---|---|---|
| `couronnes_test_map_f1_ic95.png` | mAP50, mAP50-95 et F1 (au seuil fixé sur la Validation) des trois détecteurs sur le Test (233 tuiles, 679 couronnes), lu une seule fois. IC95 par bootstrap des 11 photos, calculés séparément : leur chevauchement ne prouve pas l'égalité, et l'écart YOLO11n / Faster R-CNN n'est pas tranché. Faster R-CNN : époque 9, entraînement interrompu. | officiel |
| `couronnes_partition_emprises.png` | Emprises au sol des photos (tuiles 6×6) par partition : bandes contiguës Train / Validation / Test séparées par un tampon de 6 m ; aucune photo partagée. | officiel (protocole) |
| `couronnes_yolo11n_courbes_entrainement.png` | Courbes d'entraînement d'Ultralytics pour YOLO11n (40 époques) : pertes et métriques de Validation par époque ; meilleure époque : 33. | officiel |
| `couronnes_yolo11n_courbe_pr_validation.png` | Courbe précision-rappel de YOLO11n sur la Validation, produite par Ultralytics (letterbox rectangulaire). | officiel |
| `couronnes_exemples_bonnes.png` | Exemples de détections correctes de YOLO11n sur le Test. | officiel (illustration) |
| `couronnes_exemples_manquees.png` | Exemples de couronnes manquées sur le Test : 137 des 168 oublis (82 %) touchent un bord de tuile. | officiel (illustration) |
| `couronnes_exemples_fausses.png` | Exemples de fausses détections sur le Test, surtout sur des objets artificiels. | officiel (illustration) |
