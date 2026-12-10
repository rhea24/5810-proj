#!/bin/bash
# Reader v7, evaluation only: package last.pt as best.pt, then the evaluation steps of the v7 chain.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v7_eval_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v7_chain.log
mkdir -p output/eval_v7
echo "$(date) v7 EVAL chain start (scripts/run_v7_eval_chain.sh): packaging runs/crnn_v7/last.pt as best.pt" >> $LOG
$PY scripts/d30_package_last.py >> $LOG 2>&1 || { echo "$(date) d30_package_last.py refused - V7_EVAL_FAILED" >> $LOG; exit 1; }
[ -f runs/crnn_v7/best.pt ] || { echo "$(date) NO CHECKPOINT - V7_EVAL_FAILED" >> $LOG; exit 1; }

eval "$($PY scripts/pick_base.py --sh)"
[ -n "$BASE" ] && [ -f "$CK" ] || { echo "$(date) pick_base failed (BASE='$BASE', CK='$CK') - V7_EVAL_FAILED" >> $LOG; exit 1; }
echo "$(date) base $BASE ($BASE_REASON); tie $TIE; eval $EVAL" >> $LOG

# tie thresholds on validation
CK7=runs/crnn_v7/best.pt; OUT=output/eval_v7; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v7_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v7_primus_val_ties.json --out assets/recognizer/tie_rescoring_v7.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE7=assets/recognizer/tie_rescoring_v7.json; TIEARG="--tie-rescoring $TIE7"
[ -f $TIE7 ] && [ -f $OUT/primus_val.json ] || { echo "$(date) validation / tie tuning failed - V7_EVAL_FAILED" >> $LOG; exit 1; }

# held-out benchmarks
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v7_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --split test --bs 16 --workers 2 $TIEARG --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIEARG --dump-tie-scores output/postproc/v7_camera_test_ties.json --dump-preds $OUT/camera_test_preds.json --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_preds.json --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_cont_preds.json --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK7 $TIEARG --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK7 $TIEARG --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK7 --tie-rescoring $TIE7 --measures 16 --save-example "" --out output/addons/symphony_final_versions/v7.json > output/addons/symphony_final_versions/v7.log 2>&1
echo "$(date) benchmarks done" >> $LOG

GO="$PY scripts/grace_run_order.py score"; TA="$PY scripts/tie_label_audit.py score"
$GO --dump $PREDS --out $OUT/grace_order_${BASE}_test.json >> $LOG 2>&1
$GO --dump $OUT/primus_test_preds.json --out $OUT/grace_order_v7_test.json >> $LOG 2>&1
$GO --dump $VAL_TIES --out $OUT/grace_order_${BASE}_val.json >> $LOG 2>&1
$GO --dump output/postproc/v7_primus_val_ties.json --out $OUT/grace_order_v7_val.json >> $LOG 2>&1
$TA --dump $PREDS --out $OUT/tie_audit_${BASE}_test.json >> $LOG 2>&1
$TA --dump $OUT/primus_test_preds.json --out $OUT/tie_audit_v7_test.json >> $LOG 2>&1

$PY scripts/review_queue_v2.py --calibrate output/postproc/v7_primus_val_ties.json --apply output/postproc/v7_primus_test_ties.json --transfer output/postproc/v7_camera_test_ties.json --tie-params $TIE7 --out $OUT/review_queue_v7.json >> $LOG 2>&1

$PY scripts/d30_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) V7_CHAIN_DONE (evaluation half re-run by scripts/run_v7_eval_chain.sh after the trainer's validation OOM)" >> $LOG
