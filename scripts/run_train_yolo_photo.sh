#!/bin/bash
# Fine-tune the expression-mark detector on photo-degraded tiles.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/yolo_dyn_v2
python -m omr.train.train_detector --data data/yolo_dyn_photo/dyn.yaml --model runs/yolo_dyn_v1/weights/best.pt --name yolo_dyn_v2 --epochs 6 --imgsz 1024 --batch 8 --workers 4 --lr0 5e-4 > runs/yolo_dyn_v2/train.log 2>&1
echo "YOLO_EXIT=$?" >> runs/yolo_dyn_v2/train.log
