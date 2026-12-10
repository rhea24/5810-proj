#!/bin/bash
# The tempo switch of run_d42_eval.sh again: more concerto pages, seeded photo headings, one run at a time.
#   bash scripts/run_d42b_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
OUT=output/eval_d42b; LOG=runs/d42b_eval.log
mkdir -p $OUT runs
echo "$(date) D42b eval start" >> $LOG
OMR_TEMPO_D42=0 $PY scripts/eval_tempo_marks.py --pages 1-114 --out $OUT/t1_base.json > $OUT/t1_base.log 2>&1
OMR_TEMPO_D42=1 $PY scripts/eval_tempo_marks.py --pages 1-114 --out $OUT/t1_d42.json > $OUT/t1_d42.log 2>&1
OMR_TEMPO_D42=0 $PY scripts/check_tempo_ocr.py --n 40 --seed 21 --glyph-unit --photo-seed 21 --out $OUT/tempo_ocr_base.json > $OUT/tempo_ocr_base.log 2>&1
OMR_TEMPO_D42=1 $PY scripts/check_tempo_ocr.py --n 40 --seed 21 --glyph-unit --photo-seed 21 --out $OUT/tempo_ocr_d42.json > $OUT/tempo_ocr_d42.log 2>&1
echo "$(date) runs done" >> $LOG
$PY scripts/d42b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 16 $LOG
echo "$(date) D42B_EVAL_DONE" >> $LOG
