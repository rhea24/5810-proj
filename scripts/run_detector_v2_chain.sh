#!/bin/bash
# Detector v2: make the photo-degraded tiles, fine-tune the v1 detector on them, evaluate on held-out pages.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
L=runs/yolo_dyn_v2/chain.log
echo "$(date) detector v2 chain start" >> $L
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$PY scripts/augment_yolo_tiles.py --src data/yolo_dyn --out data/yolo_dyn_photo --strength 0.7 --workers 6 >> $L 2>&1
echo "PREP_EXIT=$? $(date)" >> $L
echo "$(date) detector v2 training" >> runs/queue.log
bash scripts/run_train_yolo_photo.sh
echo "$(date) detector v2 training finished -> evaluation" >> runs/queue.log
W=runs/yolo_dyn_v2/weights/best.pt
O=output/eval_detector_v2
$PY -m omr.eval.evaluate_detector --weights $W --meta data/synth_pages_test/meta.json --n 40 --out $O/detector_synth.json >> $L 2>&1
$PY -m omr.eval.evaluate_detector --weights $W --meta data/synth_pages_test/meta.json --n 40 --photo 0.4 --normalize --out $O/detector_synth_photo04.json >> $L 2>&1
$PY -m omr.eval.evaluate_detector --weights $W --meta data/synth_pages_test/meta.json --n 40 --photo 0.8 --normalize --out $O/detector_synth_photo.json >> $L 2>&1
$PY -m omr.eval.evaluate_detector --weights $W --meta data/corpus_pages/meta.json --n 40 --out $O/detector_corpus.json >> $L 2>&1
$PY -m omr.eval.evaluate_detector --weights $W --meta data/corpus_pages/meta.json --n 40 --photo 0.8 --normalize --out $O/detector_corpus_photo.json >> $L 2>&1
echo "$(date) DETECTOR_V2_DONE" >> $L
echo "$(date) detector v2 chain finished" >> runs/queue.log
