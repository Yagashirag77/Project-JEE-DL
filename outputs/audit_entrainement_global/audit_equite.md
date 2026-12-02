# OLV-6 — Équité de la comparaison des cinq modèles historiques

Audit en lecture seule réalisé le 2026-11-26. Il ne relance aucun calcul : chaque chiffre provient d'un fichier existant, cité en preuve.

## Verdict

| Comparaison | Verdict | Résumé |
|---|---|---|
| Les 5 modèles de l'Étape 1 entre eux (seuil, CUSUM, Isolation Forest, Siamese initial, TCN) | **Imparfaite mais défendable** | Mêmes arbres, mêmes étiquettes, même partition et même règle de seuil, avec de petits budgets de recherche comparables. Les entrées diffèrent toutefois par nature : rendu « NDVI » non calibré sur 2,5 m pour quatre modèles, RGB sur 8 m pour le Siamese. Le décalage géographique OQDS défavorise surtout les modèles à petite fenêtre. On compare donc des *chaînes de traitement*, pas des algorithmes. |
| Siamese v2 face aux 5 modèles de l'Étape 1 | **Imparfaite** : défendable seulement contre le Siamese initial | Le v2 a reçu un budget très supérieur (4 configurations, 40 époques, BatchNorm, augmentation, 5 graines, patch 16 m). Les autres modèles n'ont pas été réoptimisés, à l'exception d'Isolation Forest via Optuna. Le gain apparié v2 − Siamese initial est significatif : +0,241 [0,075 ; 0,351]. |
| « Le Siamese est le meilleur algorithme de détection de disparition » en général, ou au Maroc | **Scientifiquement invalide** | Un seul site, un Test consulté de nombreuses fois, une cible indirecte, un décalage géométrique non corrigé, et une forte baisse hors région. |

## 1. Points vérifiés

| Critère | Constat | Évaluation | Preuve |
|---|---|---|---|
| **Étiquettes** | Même cible `target = is.infect` pour les 5 modèles : arbre 2019 absent ensuite, donc une disparition apparente, pas une maladie. | Comparable | `scripts/prepare_oqds.py:84` ; `outputs/results/PHASE_B_C_PROTOCOL.md` |
| **Arbres et partition** | Même `oqds_features_splits.csv`, blocs de 250 m. Test : 10 205 arbres, dont 237 positifs. Aucun arbre ni bloc partagé. | Comparable | `outputs/results/PHASE_B_C_PROTOCOL.md` ; `scripts/train_evaluate.py:191` |
| **Entrées** | Seuil, CUSUM, IF et TCN : statistiques d'intensité d'un rendu « NDVI » RGBA 8 bits non calibré, fenêtre 5 × 5 (2,5 m), **3 dates**. Siamese : patches RGB 16 × 16 (8 m), **2 dates** (2019 et 2021). | **Non identiques** : chaque modèle reçoit sa représentation naturelle, mais l'information disponible diffère | `scripts/train_evaluate.py:57-79, 222, 244, 280` ; `scripts/prepare_oqds.py:110-117` |
| **Normalisation** | Scalers RGB, numériques et TCN ajustés sur Train seulement. Les règles n'en ont pas besoin. | Correcte, sans fuite | `scripts/train_evaluate.py:222, 244-251, 282` |
| **Budget de recherche, Étape 1** | Seuil : 3 variantes. CUSUM : 6. IF : 3. Siamese : 3 configurations × 6 époques, 1 graine. TCN : 3 configurations × 8 époques, 1 graine. Tout est sélectionné sur la PR-AUC Validation. | Petits budgets, du même ordre ; les réseaux sont **sous-entraînés** (6 à 8 époques) | `scripts/train_evaluate.py:198-301` |
| **Budget après l'Étape 1** | Siamese v2 : 4 configurations, jusqu'à 40 époques, early stopping, 5 graines, ablations, Optuna (6 essais). IF : Optuna, 40 essais, Test PR-AUC 0,027. TCN, seuil et CUSUM : non réoptimisés. TCN : 5 graines en expérience (0,058 ± 0,004). | **Asymétrique** au profit du Siamese | `outputs/runs/improved_v1/results/validation_selection.csv` ; `experiments/fiche/optuna_iforest_best.json` ; `experiments/analyses/multiseed_summary.csv` |
| **Seuils** | Pour tous : seuil maximisant le F1 sur la Validation, puis appliqué au Test. | Identique et correct | `scripts/train_evaluate.py:51-54` |
| **Déséquilibre (2,9 % de positifs)** | Siamese et TCN : BCE avec `pos_weight` calculé sur Train. IF : apprentissage sur les négatifs seulement. Règles : rien. PR-AUC comme métrique principale. | Adapté à chaque famille ; la PR-AUC est le bon critère | `scripts/train_evaluate.py:158-159, 233` |
| **Reproductibilité** | Graines fixées ; v2 reproduit bit pour bit (graine 0). ONNX équivalent au PyTorch. | Bonne | `outputs/recalage_oqds_experimental/phase27/resultats/controle_reproductibilite.json` ; `experiments/onnx/equivalence_onnx.csv` |
| **Variance entre graines** | La comparaison officielle de l'Étape 1 ne contient qu'une graine par réseau. En 5 graines, le Siamese initial vaut 0,215 ± 0,039, ce qui ne change pas le classement. | Limite corrigée a posteriori | `experiments/analyses/multiseed_summary.csv` |
| **Intervalles de confiance** | Bootstrap par blocs spatiaux. PR-AUC v2 : 0,486 [0,110 ; 0,729]. Siamese initial : 0,220 [0,032 ; 0,442]. Modèles d'intensité : borne haute ≤ 0,147. | Bonne méthode ; IC très larges (237 positifs) | `outputs/runs/improved_v1/results/bootstrap_ci_test.csv` |

## 2. Fuites potentielles

1. **Test consulté de nombreuses fois.** Étape 1, `improved_v1`, puis chaque expérience (ablation, attention, contrastive, Optuna…) rapporte une PR-AUC Test. Les choix ont été faits sur la Validation, mais le Test historique ne peut plus servir de confirmation indépendante. Preuves : `experiments/fiche/contrastive.csv` et `optuna_siamese_best.json` (colonnes `test_*`).
2. **Autocorrélation spatiale.** Les blocs de 250 m sont voisins entre Train et Test. Plusieurs mesures montrent la baisse quand on s'éloigne :
   - avec une zone tampon de 50 m, la PR-AUC du v2 passe de 0,486 à 0,234. La prévalence chute aussi, ce qui fait baisser mécaniquement la PR-AUC ; la ROC-AUC reste à 0,955 ;
   - en validation croisée **régionale** (5 régions, avec zone tampon), la PR-AUC Test varie de 0,138 à 0,400 ;
   - preuves : `experiments/analyses/leakage_buffer.csv` et `experiments/regions/regions.csv`.

   Cette fuite de proximité concerne surtout les modèles appris. Elle avantage donc le Siamese face aux règles.
3. **Pas de fuite d'étiquettes dans les entrées** : les intensités et les patches ne dépendent pas de `is.infect`. Les normalisations sont ajustées sur Train.

## 3. Effet du décalage géographique OQDS sur l'équité

L'audit de recalage (`outputs/audit_recalage_oqds/rapport.md`) établit que les images 2020 et 2021 sont décalées par rapport à 2019 et aux points d'arbres :
- **2021** : 3 à 11 m selon la zone ;
- **2020** : 0,5 à 13 m.

Conséquences :
- **Seuil, CUSUM, IF, TCN** : leur fenêtre de 2,5 m mesure, en 2020 et 2021, une zone qui n'est souvent plus l'arbre. Ils utilisent 2020, la date la plus mal recalée. Leur score de « baisse d'intensité » est donc fortement bruité par la géométrie. **Le décalage les défavorise plus que le Siamese.**
- **Siamese** : il voit 8 m (v1) puis 16 m (v2) et a pu apprendre des indices de contexte robustes au décentrement. L'ablation `only_2021` atteint déjà 0,283 de PR-AUC Test : une grande part du signal vient de l'image 2021 seule, et pas d'une comparaison « même arbre, deux dates » (`experiments/ablation/ablation_summary.csv`).
- **Conclusion** : l'écart entre le Siamese et les modèles d'intensité est réel sur ces données. Une partie de cet écart peut venir de la robustesse au décalage plutôt que d'une meilleure détection du changement. Une comparaison sur rasters recalés est la seule façon de trancher. La phase 2.7 ne la fait que pour le Siamese.

## 4. Ce qu'on peut écrire, et ce qu'on ne peut pas écrire

**Défendable**
- Sur OQDS, avec la même partition spatiale, les mêmes étiquettes et la même règle de seuil, le Siamese CNN classe nettement mieux les disparitions apparentes que les méthodes fondées sur l'intensité du rendu NDVI.
  - Siamese initial : PR-AUC 0,220, contre 0,026 à 0,062 pour les modèles d'intensité.
  - Le Siamese v2 améliore le Siamese initial de +0,241 de PR-AUC, IC95 [0,075 ; 0,351].

**Non défendable**
- Que le Siamese soit « meilleur » à budget égal face au TCN ou aux règles.
- Que les performances se transfèrent à une autre région ou au Maroc.
- Que le modèle détecte une maladie : la cible est une disparition.
- Que le Test historique soit une évaluation indépendante.

## 5. Pour rendre la comparaison équitable

Ces actions sont à faire plus tard, et aucune n'a été lancée par cet audit.

1. Donner le même budget à chaque famille : même nombre de configurations, plusieurs graines et early stopping pour le TCN, réglage des seuils et du k de CUSUM sur une grille équivalente.
2. Évaluer toutes les familles sur des entrées recalées, ou sur le sous-ensemble éligible de la phase 2.6, pour séparer le décalage de la méthode.
3. Rapporter les résultats en validation croisée régionale pour toutes les familles, pas seulement pour le Siamese.
4. Réserver une zone ou une acquisition jamais consultée pour la confirmation finale.
