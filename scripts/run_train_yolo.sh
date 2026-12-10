#!/bin/bash
# Train the expression-mark detector.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/yolo_dyn_v1
python -m omr.train.train_detector --data data/yolo_dyn/dyn.yaml --model weights/yolo11s.pt --name yolo_dyn_v1 --epochs 12 --imgsz 1024 --batch 8 --workers 4 > runs/yolo_dyn_v1/train.log 2>&1
echo "YOLO_EXIT=$?" >> runs/yolo_dyn_v1/train.log
