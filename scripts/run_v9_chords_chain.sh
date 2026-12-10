#!/bin/bash
# Reader v9, chord-aware: v8 fine-tuned with chord page crops, epoch picked on development sets, benchmarks.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v9_chords_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
LOG=runs/v9_chain.log
mkdir -p runs/crnn_v9 output/eval_v9/dev output/eval_v9/base_v8 output/d37 runs/pids
echo "$(date) v9 chain start (commit $(git rev-parse --short HEAD))" >> $LOG
$PY scripts/build_semantic_v3.py --check >> $LOG 2>&1 || { echo "$(date) semantic_v3.json differs from its rule - V9_CHAIN_FAILED" >> $LOG; exit 1; }
echo "$(date) GPU processes before training: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')" >> $LOG
df -h /c | tail -1 >> $LOG

# training
EXTRA_ALL="--extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json --extra-all data/page_crops_corpus/index.json --extra-all data/page_crops_corpus/index.json"
CHORDS="--extra-all data/page_crops_chords_v9/index.json --extra-all data/page_crops_chords_v9/index.json --extra-all data/page_crops_chords_v9/index.json --extra-all data/page_crops_chords_v9_corpus/index.json --extra-all data/page_crops_chords_v9_corpus/index.json --extra-all data/page_crops_chords_v9_corpus/index.json"
TRAIN_ARGS="--out runs/crnn_v9 --init runs/crnn_v8/best.pt --sem-vocab semantic_v3.json --index data/primus_index_graceorder.json --extra-index data/camera_primus_index_graceorder.json --extra-frac 0.25 $EXTRA_ALL $CHORDS --epochs 3 --bs 24 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000 --save-epochs"
echo "$(date) training start: $TRAIN_ARGS" >> $LOG
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v9/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v9/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v9/last.pt > runs/crnn_v9/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v9/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v9/train.log); epochs kept: $(ls runs/crnn_v9/epoch_*.pt 2>/dev/null | tr '\n' ' ')" >> $LOG
ls runs/crnn_v9/epoch_*.pt > /dev/null 2>&1 || { echo "$(date) NO EPOCH CHECKPOINT - V9_CHAIN_FAILED" >> $LOG; exit 1; }

# epoch choice on the development sets
for ck in runs/crnn_v9/epoch_*.pt; do
  k=$(basename $ck .pt | sed 's/epoch_//')
  $PY scripts/eval_chords.py c1 --set synth-dev --ckpt $ck --tie-rescoring assets/recognizer/tie_rescoring_v8.json --out output/eval_v9/dev/c1_dev_epoch$k.json >> $LOG 2>&1
done
$PY scripts/d37_pick_epoch.py --run runs/crnn_v9 --dev-dir output/eval_v9/dev --out output/eval_v9/epoch_choice.json >> $LOG 2>&1
[ -f runs/crnn_v9/best.pt ] && [ -f output/eval_v9/epoch_choice.json ] || { echo "$(date) epoch choice failed - V9_CHAIN_FAILED" >> $LOG; exit 1; }

# tie thresholds on validation
CK9=runs/crnn_v9/best.pt; CK8=runs/crnn_v8/best.pt; OUT=output/eval_v9; IGN="--ignore-tokens keySignature-CM"
TIE8=assets/recognizer/tie_rescoring_v8.json; TIE9=assets/recognizer/tie_rescoring_v9.json
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v9_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v9_primus_val_ties.json --out $TIE9 --report $OUT/tie_tuning_report.json >> $LOG 2>&1
[ -f $TIE9 ] && [ -f $OUT/primus_val.json ] || { echo "$(date) validation / tie tuning failed - V9_CHAIN_FAILED" >> $LOG; exit 1; }
TIEARG="--tie-rescoring $TIE9"

# held-out benchmarks
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v9_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --split test --bs 16 --workers 2 $TIEARG --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIEARG --dump-preds $OUT/camera_test_preds.json --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_preds.json --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK9 --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIEARG --dump-preds $OUT/synth_incipits_cont_preds.json --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK9 $TIEARG --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK9 $TIEARG --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
  # v8 again with the same pipeline code
  $PY -m omr.eval.evaluate_pages --ckpt $CK8 --tie-rescoring $TIE8 --meta $1 --n 80 $IGN --seed 0 --out $OUT/base_v8/${2}_clean.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK8 --tie-rescoring $TIE8 --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/base_v8/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK9 --tie-rescoring $TIE9 --measures 16 --save-example "" --out output/addons/symphony_final_versions/v9.json > output/addons/symphony_final_versions/v9.log 2>&1
$PY scripts/eval_symphony.py --ckpt $CK8 --tie-rescoring $TIE8 --measures 16 --save-example "" --out $OUT/base_v8/symphony.json > $OUT/base_v8/symphony.log 2>&1
echo "$(date) S1-S4 / P1 / P2 / E1 done" >> $LOG

# chord pages, v9 and v8
$PY scripts/eval_chords.py c1 --set synth-test --ckpt $CK9 --tie-rescoring $TIE9 --out output/d37/c1_synth_test_v9.json >> $LOG 2>&1
$PY scripts/eval_chords.py c1 --set real --ckpt $CK9 --tie-rescoring $TIE9 --out output/d37/c1_real_v9.json >> $LOG 2>&1
$PY scripts/eval_chords.py c1 --set synth-test --ckpt $CK8 --tie-rescoring $TIE8 --out output/d37/c1_synth_test_v8.json >> $LOG 2>&1
$PY scripts/eval_chords.py c1 --set real --ckpt $CK8 --tie-rescoring $TIE8 --out output/d37/c1_real_v8.json >> $LOG 2>&1

$PY scripts/grace_run_order.py score --dump $OUT/primus_test_preds.json --out $OUT/grace_order_v9_test.json >> $LOG 2>&1
$PY scripts/grace_run_order.py score --dump output/postproc/v9_primus_val_ties.json --out $OUT/grace_order_v9_val.json >> $LOG 2>&1
$PY scripts/tie_label_audit.py score --dump $OUT/primus_test_preds.json --out $OUT/tie_audit_v9_test.json >> $LOG 2>&1

# concerto pages, v8 and v9
P=data/scores/rach2/pages
PAGES=""; for k in $(seq 1 16); do PAGES="$PAGES $P/$(printf 'p%03d.png' $k)"; done
for r in "v9 $CK9 $TIE9" "v8 $CK8 $TIE8"; do
  set -- $r
  mkdir -p $OUT/rach2_$1_p1_16 $OUT/rach2_$1_p050
  $PY -m omr.inference.full --image $PAGES --out $OUT/rach2_$1_p1_16/score --tempo 66 --condensed on --ckpt $2 --tie-rescoring $3 > $OUT/rach2_$1_p1_16/read.log 2>&1
  $PY -m omr.inference.full --image $P/p050.png --out $OUT/rach2_$1_p050/score --tempo 66 --condensed on --ckpt $2 --tie-rescoring $3 > $OUT/rach2_$1_p050/read.log 2>&1
  $PY scripts/playback_smoothness.py --prefix $OUT/rach2_$1_p1_16/score --out $OUT/rach2_$1_p1_16/smoothness.json >> $LOG 2>&1
done
echo "$(date) benchmarks done; waiting for the frozen C2 truth (assets/benchmarks/rach2_piano_chords.sha256)" >> $LOG

# concerto chords: wait for the truth file
n=0
until [ -f assets/benchmarks/rach2_piano_chords.sha256 ]; do
  n=$((n + 1)); [ $n -gt 360 ] && { echo "$(date) the C2 truth was not frozen within 12 h - V9_CHAIN_FAILED (rerun steps 8-9 by hand)" >> $LOG; exit 1; }
  sleep 120
done
echo "$(date) C2 truth frozen: $(cat assets/benchmarks/rach2_piano_chords.sha256)" >> $LOG
$PY scripts/eval_chords.py c2 --run $OUT/rach2_v8_p1_16/score.json:1 --run $OUT/rach2_v8_p050/score.json:50 --verbose --out output/d37/c2_v8_base.json >> $LOG 2>&1
$PY scripts/eval_chords.py c2 --run $OUT/rach2_v9_p1_16/score.json:1 --run $OUT/rach2_v9_p050/score.json:50 --verbose --out output/d37/c2_v9.json >> $LOG 2>&1

$PY scripts/d37_verdict.py --base-pages $OUT/base_v8 --base-e1 $OUT/base_v8/symphony.json --out $OUT/verdict.json >> $LOG 2>&1
tail -n 12 $LOG
echo "$(date) V9_CHAIN_DONE" >> $LOG
