#!/bin/bash
# Reader v4: v3 fine-tuned on a grace-dense synthetic mix, tie thresholds re-tuned, held-out benchmarks.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v4_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v4_chain.log
mkdir -p runs/crnn_v4 output/eval_v4 runs/pids
echo "$(date) v4 chain start" >> $LOG

# grace-dense synthetic incipits
if [ ! -f data/synth_incipits_v4/index.json ]; then
  mkdir -p data/synth_incipits_v4
  $PY scripts/gen_synthetic.py incipits --out data/synth_incipits_v4 --n 8000 --workers 6 --seed 7 --continuation-frac 0.5 --p-grace 0.3 > data/synth_incipits_v4/gen.log 2>&1
  echo "GEN_EXIT=$?" >> data/synth_incipits_v4/gen.log
fi
echo "$(date) data ready: $($PY -c "import json;print(len(json.load(open('data/synth_incipits_v4/index.json'))))") grace-dense incipits" >> $LOG

# wait for the other GPU job, then pick the batch size from the free memory
until [ -f output/eval_page_ablation/PAGES_DONE ]; do sleep 30; done
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
BS=12; if [ "${USED:-9999}" -lt 1500 ]; then BS=24; fi
echo "$(date) GPU memory in use ${USED} MiB -> batch size $BS" >> $LOG
# training; a crash resumes from last.pt (--resume overrides --init)
TRAIN_ARGS="--out runs/crnn_v4 --init runs/crnn_v3/best.pt --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 --extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --epochs 2 --bs $BS --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v4/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v4/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v4/last.pt > runs/crnn_v4/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v4/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v4/train.log)" >> $LOG
if [ ! -f runs/crnn_v4/best.pt ]; then echo "$(date) NO CHECKPOINT - V4_CHAIN_FAILED" >> $LOG; exit 1; fi

# tie thresholds on validation
CK=runs/crnn_v4/best.pt; OUT=output/eval_v4; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --dump-tie-scores output/postproc/v4_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v4_primus_val_ties.json --out assets/recognizer/tie_rescoring_v4.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v4.json"

# held-out benchmarks
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --dump-tie-scores output/postproc/v4_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 $TIE --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/camera_primus_index.json --split test --bs 16 $TIE --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 $IGN $TIE --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 $IGN $TIE --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done

$PY scripts/v4_verdict.py --v3 output/eval_v3_tie/primus_test.json --v4 $OUT/primus_test.json --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) V4_CHAIN_DONE" >> $LOG
