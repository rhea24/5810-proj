#!/bin/bash
# Control for the 192-px reader: v5 trained further at 128 px with v5h192's recipe, then its benchmarks.
#   powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v5c_control.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v5c_control.log
mkdir -p runs/crnn_v5c output/eval_v5c
echo "$(date) v5c control queued; waiting for the v5h192 chain" >> $LOG
until grep -q "V5H192_CHAIN_DONE\|V5H192_CHAIN_FAILED" runs/v5h192_chain.log; do sleep 60; done
if grep -q "V5H192_CHAIN_FAILED" runs/v5h192_chain.log; then echo "$(date) v5h192 chain failed - control not run" >> $LOG; exit 1; fi
echo "$(date) v5h192 re-read with tie rescoring first (scripts/run_v5h192_tiefix.sh)" >> $LOG
bash scripts/run_v5h192_tiefix.sh
echo "$(date) v5c control start" >> $LOG

PC5=data/page_crops_v5/index.json
TRAIN_ARGS="--out runs/crnn_v5c --init runs/crnn_v5/best.pt --height 128 --max-width 2400 --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 --extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all $PC5 --extra-all $PC5 --extra-all $PC5 --epochs 2 --bs 12 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v5c/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v5c/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v5c/last.pt > runs/crnn_v5c/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v5c/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v5c/train.log)" >> $LOG
if [ ! -f runs/crnn_v5c/best.pt ]; then echo "$(date) NO CHECKPOINT - V5C_CONTROL_FAILED" >> $LOG; exit 1; fi

CK=runs/crnn_v5c/best.pt; OUT=output/eval_v5c; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v5c_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
[ -f $OUT/primus_val.json ] || $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 8 --workers 2 --dump-tie-scores output/postproc/v5c_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v5c_primus_val_ties.json --out assets/recognizer/tie_rescoring_v5c.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
# a missing thresholds file would silently mean no tie rescoring
if [ ! -f assets/recognizer/tie_rescoring_v5c.json ]; then echo "$(date) no tie thresholds - V5C_CONTROL_FAILED" >> $LOG; exit 1; fi
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v5c.json"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 $TIE --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
[ -f $OUT/primus_test.json ] || $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 8 --workers 2 $TIE --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
done
$PY scripts/h192_control.py --out output/eval_v5h192/control.json >> $LOG 2>&1
echo "$(date) V5C_CONTROL_DONE" >> $LOG
