#!/bin/bash
# Metronome figures counted in the beat of the metre: concerto tempo marks and synthetic headings.
#   bash scripts/run_d41_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
OUT=output/eval_d41; LOG=runs/d41_eval.log
mkdir -p $OUT runs
echo "$(date) D41 eval start" >> $LOG
$PY scripts/eval_tempo_marks.py --pages 1-40 --out $OUT/t1_base.json > $OUT/t1_base.log 2>&1 &
OMR_TEMPO_D41=1 $PY scripts/eval_tempo_marks.py --pages 1-40 --out $OUT/t1_d41.json > $OUT/t1_d41.log 2>&1 &
$PY scripts/check_tempo_ocr.py --n 40 --seed 21 --out $OUT/tempo_ocr_base.json > $OUT/tempo_ocr_base.log 2>&1 &
$PY scripts/check_tempo_ocr.py --n 40 --seed 21 --meter-unit --out $OUT/tempo_ocr_d41.json > $OUT/tempo_ocr_d41.log 2>&1 &
wait
echo "$(date) runs done" >> $LOG
$PY scripts/d41_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 12 $LOG
echo "$(date) D41_EVAL_DONE" >> $LOG
