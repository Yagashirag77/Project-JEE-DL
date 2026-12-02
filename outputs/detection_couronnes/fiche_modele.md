# Fiche modèle — Détecteur de couronnes d'olivier YOLO11n (OliveTreeCrownsDb, tuiles 6×6)

| Rubrique | Contenu |
|---|---|
| Nom | `couronnes_yolo11n` |
| Fichiers | `export_onnx/couronnes_yolo11n.onnx` (sha256 `78c19475…98a2`, 10,1 Mo)<br>`modeles/yolo11n/weights/best.pt` (sha256 `fe735580…768b`, 5,2 Mo) |
| Tâche | **Localisation** de couronnes d'olivier, une seule classe, sur images drone RGB au nadir. Pas de diagnostic sanitaire, pas de maladie, pas de disparition. |
| Architecture | YOLO11n, 2,6 M de paramètres, Ultralytics 8.4.219. Initialisé avec les poids COCO officiels, puis affiné. |
| Données d'entraînement | OliveTreeCrownsDb (Hnida et al., *Data in Brief* 60:111515, 2025 ; Mendeley DOI 10.17632/xym8rd2srf.3, CC BY 4.0). Un seul vol DJI Phantom 4 RTK, 27/04/2021, 46 photos, GSD ≈ 1,7 cm. Tuiles 6×6 (912×608 px). |
| Partition | Bandes au sol contiguës, tampon de 6 m, aucune photo partagée. Train : 791 tuiles, 4 849 boîtes. Val : 210 tuiles, 1 004 boîtes. Test : 233 tuiles, 679 boîtes. Fichier : `partitions/partition_6x6.csv` et son manifeste avec empreintes. |
| Entraînement | 40 époques, CPU, AdamW lr0 = 0,002 avec décroissance cosinus, batch 16, imgsz 640, graine 0, mode déterministe. Augmentations : mosaïque (désactivée pour les 5 dernières époques), retournements haut-bas et gauche-droite à 0,5, HSV, échelle ±30 %, translation 10 %. Meilleure époque selon la Validation : 33. Durée ≈ 5 h. |
| Entrée ONNX | `images` : float32 [1, 3, 640, 640], RGB normalisé dans [0, 1]. Letterbox à 640 avec remplissage gris 114/255. Une tuile 912×608 devient 640×427, centrée verticalement avec un décalage de 106 px. |
| Sortie ONNX | `output0` : float32 [1, 5, 8400] = (cx, cy, w, h, score) en pixels de l'entrée 640. Un **NMS est à appliquer côté client** (IoU 0,6, 100 détections au plus), puis les coordonnées sont ramenées à la tuile. |
| Seuil d'utilisation | Score ≥ **0,3945**, qui maximise le F1 à IoU ≥ 0,5 sur la Validation. Il a été fixé avant la lecture du Test. |
| Performances sur la Validation | mAP50 0,904 ; mAP50-95 0,663 ; P 0,955 ; R 0,851 ; F1 0,900 |
| Performances sur le Test (lecture unique) | mAP50 **0,839** [0,812 ; 0,867] ; mAP50-95 **0,545** [0,526 ; 0,565] ; P 0,908 ; R 0,753 ; F1 **0,823** [0,797 ; 0,847]. IC95 par bootstrap des 11 photos sources. |
| Coût | 34,6 ms par tuile sur CPU i9-13980HX (PyTorch, 30 tuiles, après préchauffage) |
| Concordance avec PyTorch | À entrée identique, l'écart absolu maximal des sorties brutes est de 0,001. Sur toute la Validation, mAP50-95 = 0,663 en PyTorch et 0,664 en ONNX. |
| Versions | Python 3.12.13, torch 2.15.0+cpu, torchvision 0.29.2, ultralytics 8.4.219, onnx 1.23.2, onnxruntime 1.32.0, numpy 2.5.4, Pillow 13.0.0 |
| Licences | Données : CC BY 4.0. La page Mendeley mentionne aussi des droits réservés pour l'entraînement d'IA et la fouille de données, ce qui est à vérifier avant tout usage hors recherche. Ultralytics et les poids YOLO11 sont sous **AGPL-3.0** : une diffusion dans un service accessible à des tiers impose AGPL ou une licence commerciale. |

## Limites et conditions d'utilisation

- **Un seul vol, une seule parcelle marocaine, une seule date** (avril 2021, après-midi, ombres portées vers l'est). Ce n'est **pas** une validation sur les vergers du Maroc. Aucun autre capteur, aucune autre altitude, aucune autre saison ni densité de plantation n'a été testé.
- Les arbres du Test sont revus sur plusieurs photos qui se chevauchent : l'effectif réellement indépendant est bien inférieur à 679. Les IC par photo restent optimistes avec 11 photos seulement.
- **Faux positifs sur des objets artificiels**, absents ou rares dans le Train : panneaux solaires, véhicule, toitures, murets. Il faut masquer les zones bâties ou contrôler les sorties.
- **Couronnes coupées au bord de la tuile** : 137 des 168 couronnes manquées touchent un bord. En production, il faut découper l'orthophoto en tuiles **qui se chevauchent** et fusionner les détections.
- Échelle : appris à environ 1,7 cm/px et sur des tuiles de 912×608. À une autre résolution au sol, il faut rééchantillonner l'image ou réentraîner le modèle.
- Le modèle n'est pas intégré à FastAPI ni à Spring Boot (étape non demandée).
