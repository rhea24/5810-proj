#!/bin/bash
# Accidental carry test, carry on (baseline: output/eval_iter5b/v5_nocheck): pages and orchestral scores.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 OMR_CLEF_CHECK=0 OMR_ACCIDENTAL_CARRY=1
PY=${PY:-python}
LOG=runs/iter4b_test.log
T=output/eval_iter4b
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
IGN="--ignore-tokens keySignature-CM"
if [ ! -f $T/rule.json ]; then echo "$(date) NO RULE - not started" >> $LOG; exit 1; fi
until grep -q ITER3B_DEV_DONE runs/iter3b_dev.log 2>/dev/null; do sleep 30; done
echo "$(date) iter4b test start (rule written $(grep -o '"written": "[^"]*"' $T/rule.json))" >> $LOG
mkdir -p $T/v5_carry
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  for mode in clean photo; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 80 $PH $IGN --seed 0 --out $T/v5_carry/${2}_${mode}.json --dump-staves $T/v5_carry/${2}_${mode}_staves.json >> $LOG 2>&1
  done
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $T/e1_carry.json > $T/e1_carry.log 2>&1
$PY scripts/iter4b_verdict.py --out $T/verdict.json >> $LOG 2>&1
echo "$(date) ITER4B_TEST_DONE" >> $LOG
