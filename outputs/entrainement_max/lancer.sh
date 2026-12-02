#!/usr/bin/env bash
# Entraînements « poussés au maximum » (OLV-6). Sorties séparées : les modèles officiels ne sont pas écrasés.
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python; L=outputs/entrainement_max/logs; export PYTHONIOENCODING=utf-8
chaine_dep() {   # 1) CNN + LSTM / GRU / TCN / CNN seul : 40 époques max, patience 12, LR cosinus, 3 graines  2) puis Faster R-CNN
  for s in 0 1 2; do
    for a in lstm gru tcn cnn; do
      $PY scripts/deperissement_temporel.py train --arch $a --seed $s --epochs 40 --patience 12 --sched cosine \
          --dossier modeles_max --threads 4 > $L/dep_${a}_s${s}.log 2>&1 &
    done; wait
  done
  echo "DEP_FINI $(date)" >> $L/etapes.log
  OLV6_FRCNN_EPOCHS=15 OLV6_THREADS=12 $PY scripts/couronnes_entrainement.py frcnn_max > $L/frcnn_max.log 2>&1
  echo "FRCNN_FINI $? $(date)" >> $L/etapes.log
}
chaine_siamese() {   # Siamese v2 : 100 époques max, patience 20 (au lieu de 40 / 7), run séparé max_v1
  OMP_NUM_THREADS=6 OLV6_MAX_EPOCHS=100 OLV6_PATIENCE=20 $PY scripts/train_improved.py max_v1 > $L/siamese_max.log 2>&1
  echo "SIAMESE_FINI $? $(date)" >> $L/etapes.log
}
chaine_yolo() {   # YOLO11n : +60 époques depuis la meilleure (≈ 100 au total), patience 20, lr0 0,0005
  OMP_NUM_THREADS=8 OLV6_YOLO_EPOCHS=60 $PY scripts/couronnes_entrainement.py yolo_max > $L/yolo_max.log 2>&1
  echo "YOLO_FINI $? $(date)" >> $L/etapes.log
}
echo "DEBUT $(date)" > $L/etapes.log
chaine_dep & chaine_siamese & chaine_yolo & wait
echo "TOUT_FINI $(date)" >> $L/etapes.log
