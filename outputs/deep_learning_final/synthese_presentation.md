# Synthèse pour la présentation — partie Deep Learning (10 à 12 minutes)

Révision finale du 29/11/2026 : formulations statistiques corrigées, aucun chiffre modifié. Chiffres **officiels** = résultats historiques gelés ; chiffres **expérimentaux** = analyses complémentaires (signalés comme tels).

## Diapositive 1 — Problème et périmètre

OliveSmart traite deux tâches distinctes :
1. **Disparition apparente** de couronnes d'olivier entre deux dates, sur images satellite (OQDS, Italie, 0,5 m).
2. **Localisation** de couronnes sur images drone (OliveTreeCrownsDb, Maroc, ≈ 1,7 cm).

**À dire clairement :** aucun des deux modèles ne pose de diagnostic de santé ou de maladie.

## Diapositive 2 — Données

- **OQDS** sert à entraîner et à évaluer la tâche temporelle :
  - 71 956 arbres, dont 2,9 % de disparitions ;
  - partition par blocs de 250 m.
- **OliveTreeCrownsDb** sert à entraîner et à évaluer la détection :
  - 46 photos d'un seul vol ;
  - partition par bandes au sol avec un tampon de 6 m.
- **NEON, Olive Hyperspectral et OLEA-PRED** ont seulement été explorés.
- **Pourquoi ne pas tout fusionner ?**
  - Les tâches et les étiquettes diffèrent.
  - L'échelle varie d'un facteur 30.
  - Les formats diffèrent : RGB 8 bits, réflectance, hyperspectral.
  - Seul OQDS est temporel.

Support : `inventaire_datasets.csv`.

## Diapositive 3 — Tâche A : six méthodes sur le même Test (résultats officiels)

Figure : `figures/oqds_test_pr_auc_f1_ic95.png`.

| | PR-AUC | F1 |
|---|---|---|
| Intensity Change / CUSUM / Isolation Forest | 0,03–0,04 | 0,04–0,07 |
| TCN | 0,06 | 0,10 |
| Siamese initial | 0,22 | 0,32 |
| **Siamese v2** | **0,49** [0,11 ; 0,73] | **0,48** |

Message :
- Écarts appariés de PR-AUC (mêmes arbres, bootstrap de blocs) du v2 contre **chacune** des cinq méthodes : tous strictement positifs, sur le Test complet comme sur le sous-ensemble commun de 8 797 arbres. Le plus faible : contre le Siamese initial, **+0,24 [+0,08 ; +0,35]** sur le Test complet (+0,25 [+0,08 ; +0,36] sur le sous-ensemble commun).
- Portée : supériorité établie **sur ce Test OQDS**, sans correction pour comparaisons multiples, sur un Test consulté plusieurs fois. Pas de conclusion hors OQDS.
- La PR-AUC est la bonne métrique : la prévalence n'est que de 2,3 %, donc l'accuracy ne veut rien dire ici.

## Diapositive 4 — Ce qui explique le gain du v2, et son coût

- **Ce qui a changé** : patches 32×32 au lieu de 16×16, BatchNorm, augmentation identique aux deux dates, BCE pondérée, early stopping, ensemble de 5 graines.
- **Biais de budget, à reconnaître** : le v2 a été entraîné plus longtemps. Le contrôle `orig_longer` montre que le budget n'explique qu'une partie du gain (Validation : 0,166 → 0,228 → 0,293).
- **Seuil** : 0,7185, gelé sur la Validation.
- **Garde-fous** : G1 à G4 (part de noir, radiométrie du bloc, bande d'incertitude, taux d'alerte du lot) sont calibrés sur la Validation et servent à signaler, pas à décider. **G5 (contrôle de recalage) est aveugle sur OQDS** : le masque noir ancre sa corrélation à 0. Il ne doit pas être présenté comme un contrôle géométrique.

## Diapositive 5 — Le décalage géographique et le recalage (expérimental)

Figure : `figures/oqds_decalage_carte_vecteurs.png`.

- **Constat** : le décalage entre 2021 et 2019 est réel, de 3 à 11 m, et non uniforme. Les patches 2021 sont donc décentrés.
- **Expérience pré-enregistrée** : correction par spline TPS et réentraînement, comparés sur les mêmes 8 797 arbres.
  - Effet du recalage, C − D = −0,011 [−0,17 ; +0,14] : **aucun effet démontré**.
  - Décision : garder le v2 historique.

## Diapositive 6 — Tâche B : trois détecteurs sur le même Test (résultats officiels)

Figure : `figures/couronnes_test_map_f1_ic95.png`.

| | mAP50 | mAP50-95 | F1 | ms/tuile |
|---|---|---|---|---|
| Référence non apprise | 0,03 | 0,01 | 0,14 | 219 |
| **YOLO11n** (40 époques) | 0,84 | 0,55 | 0,82 | **35** |
| Faster R-CNN (interrompu, époque 9) | 0,86 | 0,56 | 0,84 | 176 |

**Pourquoi YOLO11n :**
- il était meilleur sur la Validation, le critère fixé avant la lecture du Test ;
- il est 5 fois plus rapide et a 7 fois moins de paramètres (2,6 M contre 18,9 M) ;
- l'écart de 0,02 en faveur de Faster R-CNN sur le Test **n'est pas tranché** : les IC ont été calculés séparément, sans test apparié, et leur chevauchement ne prouve pas l'égalité ;
- les budgets ne sont pas égaux.

## Diapositive 7 — Erreurs typiques

Figures : `figures/couronnes_exemples_manquees.png` et `couronnes_exemples_fausses.png`.

- 82 % des couronnes manquées touchent un bord de tuile. La solution est un découpage en tuiles chevauchantes avec fusion des détections, déjà implémentée dans le code d'inférence.
- Les faux positifs tombent surtout sur des objets artificiels.

## Diapositive 8 — Reproductibilité

- **48 contrôles automatiques, tous OK** (`verification/controles.csv`) :
  - Siamese v2 réinféré en PyTorch et en ONNX sur les 10 205 arbres du Test : écart de 2·10⁻⁷ et 0 décision différente ;
  - toutes les métriques des deux tableaux sont reproduites exactement ;
  - les empreintes sha256 de 27 artefacts sont relevées.
- Le réentraînement de la graine 0 du v2 est reproduit bit pour bit.
- Commande à montrer : `python scripts/verification_dl_finale.py` (environ 1 min).

## Diapositive 9 — Limites, à dire avant qu'on les demande

1. Le Test OQDS a été consulté plusieurs fois : 0,49 est optimiste. La CV régionale donne 0,14 à 0,40.
2. Aucune validation marocaine du Siamese : il n'existe pas de paire temporelle annotée.
3. Le détecteur repose sur un seul vol, une parcelle et une date.
4. Le budget de Faster R-CNN est incomplet, avec une seule graine par détecteur.
5. Il n'y a aucun modèle de maladie ou de santé.

## Diapositive 10 — Verdict et suite

**Verdict : partie Deep Learning finalisée, prête pour la soutenance, avec limites scientifiques documentées.**

Ce qui lèverait les réserves ne relève pas d'un seul remède :
- **nouvelles données** :
  - une paire temporelle annotée hors OQDS, idéalement au Maroc (validation externe du Siamese) ;
  - une zone OQDS jamais consultée (Test indépendant) ;
  - un second vol drone annoté ;
  - un jeu étiqueté de santé foliaire ;
- **nouvel entraînement, sur les données existantes** : Faster R-CNN avec son budget complet de 24 époques, plusieurs graines par détecteur, et un test apparié.

## Questions probables et réponses courtes

- **« Pourquoi pas l'accuracy ? »** Avec 2,3 % de positifs, prédire « jamais » donne 97,7 % d'accuracy. La PR-AUC et le F1 mesurent la détection réelle.
- **« Le v2 est-il meilleur parce qu'il a été plus entraîné ? »** En partie. Le contrôle `orig_longer` montre qu'avec un budget comparable, l'architecture et le contexte 32×32 apportent encore un gain sur la Validation.
- **« Le v2 est-il significativement meilleur que toutes les autres méthodes ? »** Sur ce Test OQDS, oui : les IC95 appariés sont strictement positifs contre chacune des cinq, en PR-AUC, ROC-AUC et F1. Mais le Test a été consulté plusieurs fois et les IC ne sont pas corrigés pour cinq comparaisons : cela ne prouve rien hors OQDS.
- **« Les garde-fous garantissent-ils la géométrie ? »** Non. G5 est aveugle sur OQDS : 0 arbre signalé alors que le décalage réel atteint 11 m. G1 à G4 contrôlent la qualité d'entrée, la radiométrie, l'incertitude et le taux d'alerte, pas la géométrie.
- **« Pourquoi ne pas avoir corrigé le décalage ? »** Il a été corrigé dans une expérience pré-enregistrée, sans gain démontré, et avec un biais de sélection introduit par les exclusions. Une correction globale serait fausse, puisque le décalage n'est pas uniforme.
- **« Faster R-CNN est meilleur sur le Test, non ? »** De 0,02. Cet écart n'a pas été testé en apparié : on ne peut conclure ni à sa supériorité, ni à l'égalité des deux. S'y ajoutent un entraînement incomplet et une seule graine. Le choix suit le critère fixé à l'avance (Validation), plus la vitesse et la taille.
- **« Peut-on l'utiliser au Maroc ? »** Le détecteur a été entraîné sur des données marocaines, mais avec un seul vol : il faut le valider sur d'autres vergers. Le Siamese n'est validé que sur OQDS, en Italie.
- **« Le modèle détecte-t-il Xylella ? »** Non. OQDS étiquette une disparition apparente, quelle qu'en soit la cause.
