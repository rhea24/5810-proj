#!/bin/bash
# Reader v3: continue v2 on PrIMuS, part of Camera-PrIMuS and continuation-style synthetic incipits.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/crnn_v3
python -m omr.train.train_recognizer --out runs/crnn_v3 --init runs/crnn_v2/best.pt \
  --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 \
  --extra-all data/synth_incipits_v3/index.json --epochs 3 --bs 24 --lr 2e-4 --warmup 200 --aug 0.6 \
  --agn-weight 0.3 --workers 6 --log-every 200 --save-every 1000 > runs/crnn_v3/train.log 2>&1
echo "TRAIN_EXIT=$?" >> runs/crnn_v3/train.log
echo "$(date) v3 finished" >> runs/queue.log
