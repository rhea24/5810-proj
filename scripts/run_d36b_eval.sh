#!/bin/bash
# Playback smoothness with the time-scaled bar repair off: the same runs as scripts/run_d36_eval.sh.
#   CK=runs/crnn_v7/best.pt TIE=assets/recognizer/tie_rescoring_v7.json bash scripts/run_d36b_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
CK=${CK:-runs/crnn_v7/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v7.json}
OUT=output/eval_d36b; LOG=runs/d36b_eval.log
mkdir -p $OUT/rach2 runs
echo "$(date) D36b eval start: reader $CK, ties $TIE (SCALE_REPAIRS off)" >> $LOG
P=data/scores/rach2/pages
$PY -m omr.inference.full --image $P/p001.png $P/p002.png $P/p003.png $P/p004.png $P/p005.png $P/p006.png $P/p007.png $P/p008.png \
    --out $OUT/rach2/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2/read.log 2>&1
$PY scripts/playback_smoothness.py --prefix $OUT/rach2/score --out $OUT/rach2/smoothness_after.json >> $LOG 2>&1
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $OUT/symphony.json > $OUT/symphony.log 2>&1
IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/synth_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/pages_clean.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/corpus_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/corpus_clean.json >> $LOG 2>&1
$PY scripts/d36b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 9 $LOG
echo "$(date) D36B_EVAL_DONE" >> $LOG
