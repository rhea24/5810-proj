#!/bin/bash
# Stricter tempo figures at later systems: concerto tempo marks and synthetic headings, switch off and on.
#   bash scripts/run_d42_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
OUT=output/eval_d42; LOG=runs/d42_eval.log
mkdir -p $OUT runs
echo "$(date) D42 eval start" >> $LOG
OMR_TEMPO_D42=0 $PY scripts/eval_tempo_marks.py --pages 1-100 --out $OUT/t1_base.json > $OUT/t1_base.log 2>&1 &
OMR_TEMPO_D42=1 $PY scripts/eval_tempo_marks.py --pages 1-100 --out $OUT/t1_d42.json > $OUT/t1_d42.log 2>&1 &
OMR_TEMPO_D42=0 $PY scripts/check_tempo_ocr.py --n 40 --seed 21 --glyph-unit --out $OUT/tempo_ocr_base.json > $OUT/tempo_ocr_base.log 2>&1 &
OMR_TEMPO_D42=1 $PY scripts/check_tempo_ocr.py --n 40 --seed 21 --glyph-unit --out $OUT/tempo_ocr_d42.json > $OUT/tempo_ocr_d42.log 2>&1 &
wait
echo "$(date) runs done" >> $LOG
$PY scripts/d42_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 16 $LOG
echo "$(date) D42_EVAL_DONE" >> $LOG
