# OliveSmart OLV-6 — Où en est le Deep Learning ? (résumé simple)

État constaté le 26/11/2026 à 06:57. Les détails et les preuves sont dans `rapport_global.md`.

## En une phrase

L'application contient **un seul vrai modèle d'IA intégré**, le Siamese CNN v2. Il repère les oliviers qui semblent avoir **disparu** entre deux images satellite. Il a été entraîné et testé uniquement sur des images italiennes (OQDS), et ces images ont un défaut de calage que l'on vient de découvrir.

## Ce qui fonctionne vraiment

- On peut créer des exploitations et des parcelles, importer des oliviers et des images, lancer une analyse et voir les résultats sur une carte.
- Pour deux images satellite WorldView-2 à 0,5 m, le Siamese v2 donne un score à chaque arbre. Des garde-fous signalent les images noires, les zones atypiques et les lots suspects.
- La démonstration de bout en bout redonne exactement les scores de l'étude (écart de 0,00000015).

## Ce que « fiable » veut dire ici

Le code fonctionne, mais la fiabilité du modèle n'est prouvée que sur l'Italie :
- **Score obtenu** : sur le test italien, PR-AUC de 0,49. Le hasard donne 0,02. L'intervalle de confiance est très large : 0,11 à 0,73.
- **Hors des zones d'apprentissage** : quand on teste sur une région que le modèle n'a pas vue, le score tombe entre 0,14 et 0,40.
- **Défaut des images** : les images 2021 sont décalées de 3 à 11 m. Le modèle a donc appris sur des paires mal superposées.
- **Maroc** : aucune mesure n'est possible pour l'instant, faute d'une deuxième date d'image et d'arbres disparus connus.
- **Nature de la cible** : c'est une *disparition apparente*, pas un diagnostic de maladie.

## Les chiffres clés

| Question | Réponse |
|---|---|
| Modèles officiels entraînés et évalués | 6 : 2 règles simples (seuil, CUSUM), Isolation Forest, Siamese initial, TCN, Siamese v2 |
| Modèles intégrés dans l'application | **1** (Siamese v2) |
| Datasets jamais utilisés pour entraîner | NEON, OliveTreeCrownsDb (drone, Maroc), OLEA-PRED (Maroc) ; l'hyperspectral n'a servi qu'à un essai |
| Comparaison des 5 modèles | Imparfaite mais défendable sur OQDS ; pas une preuve générale |
| Entraînements en cours (phase 2.7) | 2 conditions sur 4 ont démarré ; 2 graines terminées sur 20 ; rien n'est encore évalué |
| Analyse drone, santé, photos de feuilles | **Aucun modèle** : l'application refuse proprement ces images |

## Les trois prochaines actions prioritaires

1. **Laisser finir l'expérience en cours (phase 2.7) et l'évaluer une seule fois.** Elle dira si corriger le décalage des images aide le modèle. On ne déploie rien, quel que soit le résultat.
2. **Rendre l'application honnête sur ses limites.** Retirer ou marquer « expérimental » la case « corriger le recalage (G5) », qui ne fonctionne pas sur ces données. Ajouter une fiche du modèle : données d'apprentissage, scores, limites.
3. **Entraîner le seul nouveau modèle justifié : un détecteur de couronnes d'oliviers sur images drone (CrownsDb, Meknès).** Les annotations existent (33 479 boîtes). Il faut séparer les données par photo d'origine pour ne pas tricher sans le vouloir.

## À retenir

« Le code fonctionne » ne veut pas dire « le modèle est fiable ». Aujourd'hui, une seule fonctionnalité IA repose sur un vrai modèle évalué, et seulement sur des données italiennes. Les autres écrans IA (drone, santé, photos) n'ont pas encore de modèle derrière eux.
