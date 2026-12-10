#!/bin/bash
# Re-read the v5h192 benchmarks with tie rescoring (thresholds tuned on validation), then the real full score.
#   called by scripts/run_v5c_control.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
LOG=runs/v5h192_tiefix.log
CK=runs/crnn_v5h192/best.pt; OUT=output/eval_v5h192; IGN="--ignore-tokens keySignature-CM"
E=output/addons/symphony_final_versions
THR=assets/recognizer/tie_rescoring_v5h192.json
echo "$(date) v5h192 re-read with tie rescoring: start" >> $LOG

K=$OUT/no_tie_rescoring; mkdir -p $K
for f in primus_test.json primus_test_preds.json camera_test.json synth_incipits.json pages_clean.json \
         pages_clean_staves.json pages_photo.json corpus_clean.json corpus_clean_staves.json corpus_photo.json \
         facts_after.json verdict.json; do
  if [ -f $OUT/$f ] && [ ! -f $K/$f ]; then mv $OUT/$f $K/$f; fi
done
if [ -f $E/v5h192.json ] && [ ! -f $K/symphony_v5h192.json ]; then mv $E/v5h192.json $K/symphony_v5h192.json; mv $E/v5h192.log $K/symphony_v5h192.log; fi

# the batch size does not change the outputs (packed recurrent layers)
rec() {  # evaluate_recognizer: $1 = output JSON, the rest = its arguments; bs 16, then once at bs 8 if no output
  local out=$1; shift
  $PY -m omr.eval.evaluate_recognizer --ckpt $CK --bs 16 --workers 2 "$@" --out $out >> $LOG 2>&1
  if [ ! -f $out ]; then
    echo "$(date) $out: no output at bs 16 - retry at bs 8" >> $LOG
    $PY -m omr.eval.evaluate_recognizer --ckpt $CK --bs 8 --workers 2 "$@" --out $out >> $LOG 2>&1
  fi
  [ -f $out ] || echo "$(date) $out: FAILED" >> $LOG
}

rec $OUT/primus_val.json --split val --dump-tie-scores output/postproc/v5h192_primus_val_ties.json
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v5h192_primus_val_ties.json --out $THR --report $OUT/tie_tuning_report.json >> $LOG 2>&1
if [ ! -f $THR ]; then echo "$(date) no tie thresholds - V5H192_TIEFIX_FAILED" >> $LOG; exit 1; fi
TIE="--tie-rescoring $THR"
rec $OUT/primus_test.json --split test $TIE --dump-preds $OUT/primus_test_preds.json
rec $OUT/camera_test.json --index data/camera_primus_index.json --split test $TIE
rec $OUT/synth_incipits.json --index data/synth_incipits_test/index.json --split all --limit 3000 $IGN $TIE
rec $OUT/synth_incipits_cont.json --index data/synth_incipits_test_cont/index.json --split all --limit 1000 $IGN $TIE
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $THR --measures 16 --save-example "" --out $E/v5h192.json > $E/v5h192.log 2>&1
$PY scripts/h192_facts.py --no-geometry --dumps v5h192_S1=$OUT/primus_test_preds.json v5h192_P1=$OUT/pages_clean_staves.json v5h192_P2=$OUT/corpus_clean_staves.json --out $OUT/facts_after.json >> $LOG 2>&1
$PY scripts/h192_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) v5h192 benchmarks re-read" >> $LOG

# real full score, as in scripts/run_iter5_eval.sh
P=data/scores/rach2/pages
IMGS=""
for i in $(seq 1 16); do IMGS="$IMGS $(printf "$P/p%03d.png" $i)"; done
O=output/eval_iter5
for mode in full pairs_off; do
  ABL=""; [ $mode = pairs_off ] && ABL=pairs_off
  mkdir -p $O/v5h192_$mode
  OMR_SYMPHONY_ABLATION=$ABL $PY -m omr.inference.full --image $IMGS --out $O/v5h192_$mode/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $THR > $O/v5h192_$mode/read.log 2>&1
  $PY scripts/eval_real_score_assignments.py --score $O/v5h192_$mode/score.json --out $O/assign_v5h192_$mode.json >> $LOG 2>&1
  echo "$(date) R1-A v5h192 $mode done" >> $LOG
done
$PY scripts/iter5_summary.py --out $O/summary.json >> $LOG 2>&1
echo "$(date) V5H192_TIEFIX_DONE" >> $LOG
