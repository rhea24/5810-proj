#!/bin/bash
# Bare numbers above later systems not read as tempo changes: concerto pages with and without, timing scored.
#   bash scripts/run_d40b_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
CK=${CK:-runs/crnn_v8/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v8.json}
OUT=output/eval_d40b; LOG=runs/d40b_eval.log
mkdir -p $OUT/rach2_d40 $OUT/rach2_base runs
echo "$(date) D40b eval start: reader $CK, ties $TIE" >> $LOG
P=data/scores/rach2/pages
PAGES=""; for k in $(seq 1 24); do PAGES="$PAGES $P/$(printf 'p%03d.png' $k)"; done
OMR_SYMPHONY_ABLATION=d40_strict_tempo $PY -m omr.inference.full --image $PAGES --out $OUT/rach2_d40/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2_d40/read.log 2>&1
echo "$(date) D40 read done" >> $LOG
$PY -m omr.inference.full --image $PAGES --out $OUT/rach2_base/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2_base/read.log 2>&1
echo "$(date) base read done" >> $LOG
$PY scripts/playback_smoothness.py --prefix $OUT/rach2_d40/score --out $OUT/rach2_d40/smoothness.json >> $LOG 2>&1
$PY scripts/playback_smoothness.py --prefix $OUT/rach2_base/score --out $OUT/rach2_base/smoothness.json >> $LOG 2>&1
$PY scripts/eval_real_score_assignments.py --score $OUT/rach2_d40/score.json --out $OUT/assign_d40.json >> $LOG 2>&1
$PY scripts/d40b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 7 $LOG
echo "$(date) D40B_EVAL_DONE" >> $LOG
