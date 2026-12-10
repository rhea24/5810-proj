#!/bin/bash
# Tempo changes on the concerto pages: re-read, playback smoothness, staff assignments, orchestral scores.
#   bash scripts/run_d40_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
CK=${CK:-runs/crnn_v8/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v8.json}
OUT=output/eval_d40; LOG=runs/d40_eval.log
mkdir -p $OUT/rach2 runs
echo "$(date) D40 eval start: reader $CK, ties $TIE" >> $LOG
P=data/scores/rach2/pages
PAGES=""; for k in $(seq -w 1 16); do PAGES="$PAGES $P/p0$k.png"; done
$PY -m omr.inference.full --image $PAGES --out $OUT/rach2/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2/read.log 2>&1
echo "$(date) read done" >> $LOG
$PY scripts/playback_smoothness.py --prefix $OUT/rach2/score --out $OUT/rach2/smoothness.json >> $LOG 2>&1
$PY scripts/eval_real_score_assignments.py --score $OUT/rach2/score.json --out $OUT/assign_after.json >> $LOG 2>&1
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $OUT/symphony.json > $OUT/symphony.log 2>&1
echo "$(date) E1 done" >> $LOG
$PY scripts/d40_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 8 $LOG
echo "$(date) D40_EVAL_DONE" >> $LOG
