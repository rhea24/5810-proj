#!/bin/bash
# Instrument roster of a real orchestral score: its labelled pages, then the page and orchestral benchmarks.
#   bash scripts/run_d34_eval.sh            (about 15 minutes)
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
OUT=output/eval_d34; LOG=runs/d34_eval.log
mkdir -p $OUT runs
echo "$(date) D34 eval start" >> $LOG
$PY scripts/eval_real_score_pages.py --pages 1-8 --out output/real_score_pages/rach2_after_d34.json >> $LOG 2>&1
$PY scripts/eval_real_score_instruments.py --page 1 --out output/real_score_pages/instruments_after.json >> $LOG 2>&1
CK=runs/crnn_v7/best.pt; TIE="--tie-rescoring assets/recognizer/tie_rescoring_v7.json"; IGN="--ignore-tokens keySignature-CM"
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring assets/recognizer/tie_rescoring_v7.json --measures 16 --save-example "" --out $OUT/symphony.json > $OUT/symphony.log 2>&1
$PY scripts/d34_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 14 $LOG
echo "$(date) D34_EVAL_DONE" >> $LOG
