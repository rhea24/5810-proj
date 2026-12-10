#!/bin/bash
# Metronome note value from the printed glyph: concerto tempo marks and synthetic headings.
#   bash scripts/run_d41b_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
OUT=output/eval_d41b; LOG=runs/d41b_eval.log
mkdir -p $OUT runs
echo "$(date) D41b eval start" >> $LOG
OMR_TEMPO_D41C=0 OMR_TEMPO_D41B=0 $PY scripts/eval_tempo_marks.py --pages 1-60 --out $OUT/t1_base.json > $OUT/t1_base.log 2>&1 &
OMR_TEMPO_D41C=0 OMR_TEMPO_D41B=1 $PY scripts/eval_tempo_marks.py --pages 1-60 --out $OUT/t1_d41b.json > $OUT/t1_d41b.log 2>&1 &
$PY scripts/check_tempo_ocr.py --n 40 --seed 21 --out $OUT/tempo_ocr_base.json > $OUT/tempo_ocr_base.log 2>&1 &
OMR_TEMPO_D41C=0 OMR_TEMPO_D41B=1 $PY scripts/check_tempo_ocr.py --n 40 --seed 21 --glyph-unit --out $OUT/tempo_ocr_d41b.json > $OUT/tempo_ocr_d41b.log 2>&1 &
wait
echo "$(date) runs done" >> $LOG
$PY scripts/d41b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 14 $LOG
echo "$(date) D41B_EVAL_DONE" >> $LOG
