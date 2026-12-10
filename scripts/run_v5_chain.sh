#!/bin/bash
# Reader v5: v4 fine-tuned with staff crops the page pipeline cut from synthetic pages, then the benchmarks.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v5_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v5_chain.log
mkdir -p runs/crnn_v5 output/eval_v5 runs/pids
echo "$(date) v5 chain start" >> $LOG
[ -f data/page_crops_v5/index.json ] || $PY scripts/make_page_crops.py --meta data/synth_pages/meta.json --start 80 --out-dir data/page_crops_v5 >> $LOG 2>&1
echo "$(date) page crops: $($PY -c "import json;print(len(json.load(open('data/page_crops_v5/index.json'))))")" >> $LOG

# training; a crash resumes from last.pt (--resume overrides --init)
PC=data/page_crops_v5/index.json
TRAIN_ARGS="--out runs/crnn_v5 --init runs/crnn_v4/best.pt --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 --extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all $PC --extra-all $PC --extra-all $PC --epochs 2 --bs 24 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v5/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v5/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v5/last.pt > runs/crnn_v5/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v5/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v5/train.log)" >> $LOG
if [ ! -f runs/crnn_v5/best.pt ]; then echo "$(date) NO CHECKPOINT - V5_CHAIN_FAILED" >> $LOG; exit 1; fi

# tie thresholds on validation
CK=runs/crnn_v5/best.pt; OUT=output/eval_v5; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v5_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v5_primus_val_ties.json --out assets/recognizer/tie_rescoring_v5.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v5.json"

# held-out benchmarks
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v5_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 $TIE --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v4/best.pt --split test --bs 16 --workers 2 --tie-rescoring assets/recognizer/tie_rescoring_v4.json --dump-preds $OUT/v4_primus_test_preds.json --out $OUT/v4_primus_test_check.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIE --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --measures 16 --save-example "" --out output/addons/symphony_final_versions/v5.json > output/addons/symphony_final_versions/v5.log 2>&1

$PY scripts/v5_verdict.py >> $LOG 2>&1
echo "$(date) V5_CHAIN_DONE" >> $LOG
