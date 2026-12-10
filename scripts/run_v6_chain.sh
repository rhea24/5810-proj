#!/bin/bash
# Reader v6: the v5 recipe with more page crops, from newly rendered synthetic pages, then the benchmarks.
#   INIT=runs/crnn_v5/best.pt BASE=v5 bash scripts/run_v6_chain.sh      (or INIT=runs/crnn_v4/best.pt BASE=v4)
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v6_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
INIT=${INIT:-runs/crnn_v5/best.pt}; BASE=${BASE:-v5}
LOG=runs/v6_chain.log
mkdir -p runs/crnn_v6 output/eval_v6 runs/pids
echo "$(date) v6 chain start (init $INIT, base $BASE)" >> $LOG
until grep -q "GEN_EXIT" data/synth_pages_v6/gen.log 2>/dev/null; do sleep 60; done
[ -f data/page_crops_v6/index.json ] || $PY scripts/make_page_crops.py --meta data/synth_pages_v6/meta.json --start 0 --out-dir data/page_crops_v6 >> $LOG 2>&1
echo "$(date) page crops v6: $($PY -c "import json;print(len(json.load(open('data/page_crops_v6/index.json'))))")" >> $LOG

PC5=data/page_crops_v5/index.json; PC6=data/page_crops_v6/index.json
TRAIN_ARGS="--out runs/crnn_v6 --init $INIT --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 --extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all $PC5 --extra-all $PC5 --extra-all $PC6 --extra-all $PC6 --epochs 2 --bs 24 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v6/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v6/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v6/last.pt > runs/crnn_v6/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v6/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v6/train.log)" >> $LOG
if [ ! -f runs/crnn_v6/best.pt ]; then echo "$(date) NO CHECKPOINT - V6_CHAIN_FAILED" >> $LOG; exit 1; fi

CK=runs/crnn_v6/best.pt; OUT=output/eval_v6; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v6_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v6_primus_val_ties.json --out assets/recognizer/tie_rescoring_v6.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v6.json"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v6_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 $TIE --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIE --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --measures 16 --save-example "" --out output/addons/symphony_final_versions/v6.json > output/addons/symphony_final_versions/v6.log 2>&1
# scored against the reader v6 started from (the --v4-* arguments)
BOUT=output/eval_$BASE
$PY scripts/v5_verdict.py --v4-p1 $BOUT/pages_clean.json --v4-p2 $BOUT/corpus_clean.json --v5-p1 $OUT/pages_clean.json --v5-p2 $OUT/corpus_clean.json \
  --v4-preds $([ -f $BOUT/primus_test_preds.json ] && echo $BOUT/primus_test_preds.json || echo output/eval_v5/v4_primus_test_preds.json) --v5-preds $OUT/primus_test_preds.json \
  --v4 $BOUT/primus_test.json --v5 $OUT/primus_test.json --e1 output/addons/symphony_final_versions/v6.json --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) V6_CHAIN_DONE" >> $LOG
