#!/bin/bash
# Reader v8: v7 fine-tuned with page crops of real compositions outside the benchmark set, then benchmarked.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v8_corpus_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v8_chain.log
mkdir -p runs/crnn_v8 output/eval_v8 runs/pids
echo "$(date) v8 chain queued - waiting for the training-page render (two 'wrote' lines in data/corpus_pages_train_render.log)" >> $LOG
n=0
until [ "$(grep -c '^wrote ' data/corpus_pages_train_render.log 2>/dev/null)" -ge 2 ]; do
  n=$((n + 1)); [ $n -gt 180 ] && { echo "$(date) render not finished after 3 h - V8_CHAIN_FAILED" >> $LOG; exit 1; }
  sleep 60
done
echo "$(date) render done: $(grep '^wrote ' data/corpus_pages_train_render.log | tr '\n' ' ')" >> $LOG
echo "$(date) GPU processes before training: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')" >> $LOG
df -h /c | tail -1 >> $LOG

# crops
$PY scripts/make_page_crops.py --meta data/corpus_pages_train/meta.json --start 0 --end 0 --out-dir data/page_crops_corpus >> $LOG 2>&1
[ -f data/page_crops_corpus/index.json ] || { echo "$(date) no crops written - V8_CHAIN_FAILED" >> $LOG; exit 1; }
echo "$(date) corpus crops: $($PY -c "import json;print(len(json.load(open('data/page_crops_corpus/index.json'))))") staves" >> $LOG

# training
EXTRA_ALL="--extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json --extra-all data/page_crops_corpus/index.json --extra-all data/page_crops_corpus/index.json"
TRAIN_ARGS="--out runs/crnn_v8 --init runs/crnn_v7/best.pt --sem-vocab semantic_v2.json --index data/primus_index_graceorder.json --extra-index data/camera_primus_index_graceorder.json --extra-frac 0.25 $EXTRA_ALL --epochs 2 --bs 24 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
echo "$(date) training start: $TRAIN_ARGS" >> $LOG
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v8/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v8/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v8/last.pt > runs/crnn_v8/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v8/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v8/train.log)" >> $LOG
if [ ! -f runs/crnn_v8/best.pt ] && [ -f runs/crnn_v8/last.pt ]; then
  echo "$(date) no best.pt after training - packaging the end-of-training checkpoint (the D30 recovery)" >> $LOG
  $PY scripts/d30_package_last.py --run runs/crnn_v8 >> $LOG 2>&1
fi
[ -f runs/crnn_v8/best.pt ] || { echo "$(date) NO CHECKPOINT - V8_CHAIN_FAILED" >> $LOG; exit 1; }

# tie thresholds on validation
CK8=runs/crnn_v8/best.pt; OUT=output/eval_v8; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v8_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v8_primus_val_ties.json --out assets/recognizer/tie_rescoring_v8.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE8=assets/recognizer/tie_rescoring_v8.json; TIEARG="--tie-rescoring $TIE8"
[ -f $TIE8 ] && [ -f $OUT/primus_val.json ] || { echo "$(date) validation / tie tuning failed - V8_CHAIN_FAILED" >> $LOG; exit 1; }

# held-out benchmarks
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v8_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --split test --bs 16 --workers 2 $TIEARG --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIEARG --dump-tie-scores output/postproc/v8_camera_test_ties.json --dump-preds $OUT/camera_test_preds.json --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_preds.json --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK8 --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_cont_preds.json --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK8 $TIEARG --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK8 $TIEARG --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK8 --tie-rescoring $TIE8 --measures 16 --save-example "" --out output/addons/symphony_final_versions/v8.json > output/addons/symphony_final_versions/v8.log 2>&1
echo "$(date) benchmarks done" >> $LOG

$PY scripts/grace_run_order.py score --dump $OUT/primus_test_preds.json --out $OUT/grace_order_v8_test.json >> $LOG 2>&1
$PY scripts/grace_run_order.py score --dump output/postproc/v8_primus_val_ties.json --out $OUT/grace_order_v8_val.json >> $LOG 2>&1
$PY scripts/tie_label_audit.py score --dump $OUT/primus_test_preds.json --out $OUT/tie_audit_v8_test.json >> $LOG 2>&1

$PY scripts/error_analysis_v7.py --reader v8 --only s1_test,p2_pages --out output/error_analysis_v8 >> $LOG 2>&1

$PY scripts/d35_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) V8_CHAIN_DONE" >> $LOG
