#!/bin/bash
# Reader v2: fine-tune v1 on PrIMuS, Camera-PrIMuS and synthetic incipits, with the extended vocabulary.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs/crnn_v2
# v1 evaluation first, while the GPU is free
bash scripts/eval_all.sh runs/crnn_v1/best.pt v1 > output/eval_v1.log 2>&1
echo "$(date) v1 eval finished" >> runs/queue.log
bash scripts/run_page_analysis.sh
echo "$(date) page analysis finished" >> runs/queue.log
python -m omr.train.train_recognizer --out runs/crnn_v2 --init runs/crnn_v1/best.pt \
  --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.5 \
  --extra-all data/synth_incipits/index.json --epochs 6 --bs 24 --lr 4e-4 --warmup 300 --aug 0.6 \
  --agn-weight 0.3 --workers 6 --log-every 200 > runs/crnn_v2/train.log 2>&1
echo "TRAIN_EXIT=$?" >> runs/crnn_v2/train.log
