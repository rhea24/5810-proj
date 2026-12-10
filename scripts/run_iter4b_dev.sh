#!/bin/bash
# Accidental carry, development runs: synthetic and real-composition pages, carry off and on.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 OMR_CLEF_CHECK=0
PY=${PY:-python}
LOG=runs/iter4b_dev.log
D=output/eval_iter4b/dev; mkdir -p $D
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
IGN="--ignore-tokens keySignature-CM"
echo "$(date) iter4b dev start" >> $LOG
for cfg in "data/synth_pages_clefdev/meta.json synth" "data/corpus_pages_train/meta_dev_v5.json real"; do
  set -- $cfg
  for mode in clean photo; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    for carry in 0 1; do
      OMR_ACCIDENTAL_CARRY=$carry $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 200 $PH $IGN --seed 0 --out $D/${2}_${mode}_carry${carry}.json --dump-staves $D/${2}_${mode}_carry${carry}_staves.json >> $LOG 2>&1
    done
  done
done
echo "$(date) ITER4B_DEV_DONE" >> $LOG
