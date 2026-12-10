#!/bin/bash
# Reader v5 with accidental carry and clef check both on: page benchmarks and orchestral scores.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 OMR_CLEF_CHECK=1 OMR_ACCIDENTAL_CARRY=1
PY=${PY:-python}
LOG=runs/iter45_combined.log
T=output/eval_iter45_combined; mkdir -p $T
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
IGN="--ignore-tokens keySignature-CM"
echo "$(date) combined start" >> $LOG
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  for mode in clean photo; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 80 $PH $IGN --seed 0 --out $T/${2}_${mode}.json --dump-staves $T/${2}_${mode}_staves.json >> $LOG 2>&1
  done
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $T/e1.json > $T/e1.log 2>&1
echo "$(date) COMBINED_DONE" >> $LOG
