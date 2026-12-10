#!/bin/bash
# Ensemble development runs: v5, v5c and v5h192 on real-composition pages, tokens and confidences dumped.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 OMR_CLEF_CHECK=0 OMR_ACCIDENTAL_CARRY=0
PY=${PY:-python}
LOG=runs/iter3b_dev.log
D=output/eval_iter3b/dev; mkdir -p $D
IGN="--ignore-tokens keySignature-CM"
M=data/corpus_pages_train/meta_dev_v5.json
until grep -q ITER4B_DEV_DONE runs/iter4b_dev.log 2>/dev/null; do sleep 30; done
echo "$(date) iter3b dev start" >> $LOG
for r in v5 v5c v5h192; do
  for mode in clean photo; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_$r/best.pt --tie-rescoring assets/recognizer/tie_rescoring_$r.json --meta $M --n 200 $PH $IGN --seed 0 --out $D/${r}_${mode}.json --dump-staves $D/${r}_${mode}_staves.json --dump-conf >> $LOG 2>&1
  done
done
echo "$(date) ITER3B_DEV_DONE" >> $LOG
