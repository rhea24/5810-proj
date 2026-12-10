#!/bin/bash
# Staff-to-instrument grouping: v5 re-measured, the real full score with and without braces, grand staves.
#   called by scripts/run_after_v5h192.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
LOG=runs/iter5_eval.log
IGN="--ignore-tokens keySignature-CM"
echo "$(date) iter5 eval start" >> $LOG

# reader v5 on the benchmarks
R=output/eval_v5_recheck; mkdir -p $R
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 --tie-rescoring $TIE --dump-preds $R/primus_test_preds.json --out $R/primus_test.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $1 --n 80 $IGN --seed 0 --out $R/${2}_clean.json --dump-staves $R/${2}_clean_staves.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out output/addons/symphony_final_versions/v5_recheck.json > output/addons/symphony_final_versions/v5_recheck.log 2>&1
echo "$(date) v5 re-measured" >> $LOG

# real full score, with and without the brace terms
P=data/scores/rach2/pages
IMGS=""
for i in $(seq 1 16); do IMGS="$IMGS $(printf "$P/p%03d.png" $i)"; done
O=output/eval_iter5; mkdir -p $O
for rd in "v5 runs/crnn_v5/best.pt assets/recognizer/tie_rescoring_v5.json" "v5h192 runs/crnn_v5h192/best.pt assets/recognizer/tie_rescoring_v5h192.json"; do
  set -- $rd
  NAME=$1; RCK=$2; RTIE=$3
  if [ ! -f $RCK ] || [ ! -f $RTIE ]; then echo "$(date) skip $NAME (missing $RCK or $RTIE)" >> $LOG; continue; fi
  for mode in full pairs_off; do
    ABL=""; [ $mode = pairs_off ] && ABL=pairs_off
    mkdir -p $O/${NAME}_$mode
    OMR_SYMPHONY_ABLATION=$ABL $PY -m omr.inference.full --image $IMGS --out $O/${NAME}_$mode/score --tempo 66 --condensed on --ckpt $RCK --tie-rescoring $RTIE > $O/${NAME}_$mode/read.log 2>&1
    $PY scripts/eval_real_score_assignments.py --score $O/${NAME}_$mode/score.json --out $O/assign_${NAME}_$mode.json >> $LOG 2>&1
    echo "$(date) R1-A $NAME $mode done" >> $LOG
  done
done
$PY scripts/eval_real_score_pages.py --pages 1-8 --out $O/real_score_pages.json >> $LOG 2>&1
# synthetic scores with a braced piano
$PY scripts/eval_grand_staff.py --ckpt runs/crnn_v5/best.pt --n 12 --seed 41 --out $O/grand_staff_v5.json > $O/grand_staff_v5.log 2>&1
echo "$(date) grand staff done" >> $LOG
$PY scripts/iter5_summary.py --out $O/summary.json >> $LOG 2>&1
echo "$(date) ITER5_EVAL_DONE" >> $LOG
