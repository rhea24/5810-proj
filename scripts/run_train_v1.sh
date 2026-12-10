#!/bin/bash
# Train reader v1 on PrIMuS; resumes from last.pt if there is one.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
RESUME=""
[ -f runs/crnn_v1/last.pt ] && RESUME="--resume runs/crnn_v1/last.pt"
python -m omr.train.train_recognizer --out runs/crnn_v1 --epochs 10 --bs 24 --lr 1e-3 --warmup 500 --aug 0.3 --agn-weight 0.3 --workers 6 --log-every 200 --save-every 1000 $RESUME >> runs/crnn_v1/train.log 2>&1
echo "TRAIN_EXIT=$?" >> runs/crnn_v1/train.log
