#!/bin/bash
# Clef check, test runs: page benchmarks without and with it, orchestral scores, mixed-instrument sheets.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
LOG=runs/iter5b_test.log
T=output/eval_iter5b
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
IGN="--ignore-tokens keySignature-CM"
if [ ! -f $T/rule.json ] || [ ! -f assets/recognizer/clef_check.json ]; then echo "$(date) NO RULE - not started" >> $LOG; exit 1; fi
echo "$(date) iter5b test start (rule written $(grep -o '"written": "[^"]*"' $T/rule.json))" >> $LOG
mkdir -p $T/v5_nocheck $T/v5_clefcheck
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  for mode in clean photo; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    OMR_CLEF_CHECK=0 $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 80 $PH $IGN --seed 0 --out $T/v5_nocheck/${2}_${mode}.json --dump-staves $T/v5_nocheck/${2}_${mode}_staves.json >> $LOG 2>&1
    OMR_CLEF_CHECK=1 $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 80 $PH $IGN --seed 0 --out $T/v5_clefcheck/${2}_${mode}.json --dump-staves $T/v5_clefcheck/${2}_${mode}_staves.json >> $LOG 2>&1
  done
done
echo "$(date) pages done" >> $LOG
OMR_CLEF_CHECK=1 $PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $T/e1_clefcheck.json > $T/e1_clefcheck.log 2>&1
echo "$(date) E1 done" >> $LOG
$PY scripts/eval_mixed_sheets.py --seed 52 --n 40 --configs before braces full --out $T/m1_test.json >> $LOG 2>&1
echo "$(date) M1 done" >> $LOG
$PY scripts/iter5b_verdict.py --out $T/verdict.json >> $LOG 2>&1
echo "$(date) ITER5B_TEST_DONE" >> $LOG
