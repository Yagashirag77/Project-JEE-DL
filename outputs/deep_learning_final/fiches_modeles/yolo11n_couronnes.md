# Fiche modèle — YOLO11n, détecteur de couronnes d'olivier

Cette fiche résume `outputs/detection_couronnes/fiche_modele.md`, qui reste la référence, et y ajoute les vérifications du 27/11/2026 (réexécutées le 29/11/2026).

**Statut : modèle recommandé, résultats historiques officiels (étape couronnes, Test lu une seule fois).** Choix fondé sur le critère de Validation fixé à l'avance, la vitesse et la taille ; l'écart de Test avec Faster R-CNN (≈ 0,02) n'est pas tranché.

| Rubrique | Contenu |
|---|---|
| Tâche | **Localisation** des couronnes d'olivier, en une seule classe, sur des images drone RGB prises au nadir. **Pas de diagnostic de santé, pas de disparition.** |
| Données | OliveTreeCrownsDb : Meknès, un vol DJI Phantom 4 RTK le 27/04/2021, GSD ≈ 1,66 cm/px, tuiles 6×6 de 912×608 px. La partition suit des bandes au sol contiguës avec un tampon de 6 m, et aucune photo n'est partagée entre partitions. Train : 791 tuiles et 4 849 boîtes (27 photos). Validation : 210 tuiles et 1 004 boîtes (8 photos). Test : 233 tuiles et 679 boîtes (11 photos). |
| Architecture | YOLO11n, Ultralytics 8.4.219, 2,6 M de paramètres, initialisé avec les poids COCO |
| Entraînement | 40 époques complètes sur CPU (≈ 5,0 h). AdamW, lr0 = 0,002 avec décroissance cosinus, batch 16, imgsz 640. Graine 0, mode déterministe. Mosaïque désactivée pendant les 5 dernières époques. Meilleure époque sur la Validation : 33. |
| Seuil | Score ≥ **0,39451** : F1 maximal à IoU 0,5 sur la Validation. Seuil fixé avant la lecture du Test (`resultats/seuils_valides.json`). |
| Validation | mAP50 0,904 ; mAP50-95 0,663 ; P 0,955 ; R 0,851 ; F1 0,900 |
| **Test (lu une seule fois)** | mAP50 **0,839** [0,812 ; 0,867] ; mAP50-95 **0,545** [0,526 ; 0,565] ; mAP75 0,625 ; P 0,908 ; R 0,753 ; F1 **0,823** [0,797 ; 0,847]. VP 511, FP 52, FN 168. IC95 obtenus par bootstrap des 11 photos. |
| Coût | 34,6 ms par tuile (PyTorch, CPU i9-13980HX). Avec l'ONNX servi, lecture de l'image comprise : ≈ 47 ms par tuile. |
| Export | `outputs/detection_couronnes/export_onnx/couronnes_yolo11n.onnx`, sha256 `78c19475…98a2`, opset 17. Entrée [1,3,640,640], RGB/255, letterbox gris 114. Sortie [1,5,8400]. La NMS se fait côté client (IoU 0,6, 100 détections au plus). |
| Poids PyTorch | `outputs/detection_couronnes/modeles/yolo11n/weights/best.pt`, sha256 `fe735580…` |
| Licences | Poids dérivés d'Ultralytics : **AGPL-3.0**. Données : CC BY 4.0, attribution obligatoire. |

## Vérifications du 27/11/2026

- L'empreinte de l'ONNX correspond à `export.json`. Le seuil de `export.json` est identique à celui de `seuils_valides.json`.
- Les métriques de Validation et de Test ont été recalculées à partir des prédictions sauvegardées, avec le même évaluateur : elles sont **identiques** à `comparaison_test.csv`.
- **Concordance ONNX / PyTorch**, avec le prétraitement du service (letterbox carré 640×640) :
  - Validation : mAP50-95 de 0,664 en ONNX contre 0,663 en PyTorch ;
  - Test : 0,5446 contre 0,5449.
  - Le F1 ONNX sur le Test vaut 0,829 contre 0,823. L'écart vient du letterbox : rectangle 640×448 en PyTorch, carré 640×640 en ONNX.
  - Ce contrôle ne constitue **pas** une nouvelle performance. Les chiffres officiels restent ceux de PyTorch.

## Limites

- Un seul vol, une seule parcelle, une seule date : ce n'est pas une validation sur les vergers marocains.
- Les arbres du Test apparaissent sur plusieurs photos qui se recouvrent : l'effectif réellement indépendant est inférieur à 679.
- 82 % des couronnes manquées touchent un bord de tuile. Le découpage en tuiles chevauchantes atténue ce problème sans le supprimer.
- Des faux positifs apparaissent sur des objets artificiels.
- Le modèle n'a été appris qu'autour de 1,7 cm/px.
- Aucune orthomosaïque annotée n'a été évaluée.
