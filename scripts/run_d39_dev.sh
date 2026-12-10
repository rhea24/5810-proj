#!/bin/bash
# Transposing-wind labels in the condensed alignment, development reads: concerto pages with each ablation.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}; P=data/scores/rach2/pages; OUT=output/eval_d39/dev; LOG=runs/d39_dev.log
CK=runs/crnn_v8/best.pt; TIE=assets/recognizer/tie_rescoring_v8.json
mkdir -p $OUT
PAGES="$P/p001.png $P/p002.png $P/p003.png $P/p004.png $P/p005.png $P/p006.png $P/p007.png $P/p008.png"
run() {   # name, env assignments...
  name=$1; shift
  echo "$(date) D39 dev read: $name ($*)" >> $LOG
  env "$@" $PY -m omr.inference.full --image $PAGES --out $OUT/$name --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/$name.read.log 2>&1
  $PY scripts/eval_real_score_assignments.py --score $OUT/$name.json --pages 2-8 --out $OUT/${name}_assign.json >> $LOG 2>&1
}
run d39_full OMR_D39_ALIASES=1
run d39_aliases_off OMR_D39_ALIASES=0
run d39_pairlabel_off OMR_D39_ALIASES=1 OMR_SYMPHONY_ABLATION=pairlabel_off
run d39_continuity_off OMR_D39_ALIASES=1 OMR_SYMPHONY_ABLATION=continuity_off
run d39_none OMR_D39_ALIASES=0 OMR_SYMPHONY_ABLATION=pairlabel_off,continuity_off
echo "$(date) D39_DEV_DONE" >> $LOG
