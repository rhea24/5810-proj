#!/bin/bash
# Braces in the condensed-score alignment, development reads: concerto pages with each ablation.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}; P=data/scores/rach2/pages; OUT=output/eval_d38/dev; LOG=runs/d38_dev.log
CK=runs/crnn_v8/best.pt; TIE=assets/recognizer/tie_rescoring_v8.json
mkdir -p $OUT
run() {   # name, env assignments...
  name=$1; shift
  echo "$(date) D38 dev read: $name ($*)" >> $LOG
  env "$@" $PY -m omr.inference.full --image $P/p001.png $P/p002.png $P/p003.png $P/p004.png \
      --out $OUT/$name --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/$name.read.log 2>&1
  $PY scripts/eval_real_score_assignments.py --score $OUT/$name.json --pages 2-4 --out $OUT/${name}_assign.json >> $LOG 2>&1
}
run d38_full OMR_D38_BRACES=1
run d38_pairs_off OMR_D38_BRACES=1 OMR_SYMPHONY_ABLATION=pairs_off
run d38_median_off OMR_D38_BRACES=1 OMR_SYMPHONY_ABLATION=median_off
run d38_braces_d34 OMR_D38_BRACES=0
run d38_none OMR_D38_BRACES=0 OMR_SYMPHONY_ABLATION=pairs_off,median_off
echo "$(date) D38_DEV_DONE" >> $LOG
