#!/bin/bash
# Reader v5h192: v5 at 192-px input height (width limit scaled, batch 12 to fit the GPU), then the benchmarks.
#   powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v5h192_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v5h192_chain.log
mkdir -p runs/crnn_v5h192 output/eval_v5h192 runs/pids
echo "$(date) v5h192 chain start" >> $LOG
[ -f runs/crnn_v5h192/init_h192.pt ] || $PY scripts/upsize_reader.py --src runs/crnn_v5/best.pt --height 192 --out runs/crnn_v5h192/init_h192.pt >> $LOG 2>&1

PC5=data/page_crops_v5/index.json
TRAIN_ARGS="--out runs/crnn_v5h192 --init runs/crnn_v5h192/init_h192.pt --height 192 --max-width 3600 --sem-vocab semantic_v2.json --extra-index data/camera_primus_index.json --extra-frac 0.25 --extra-all data/synth_incipits_v3/index.json --extra-all data/synth_incipits_v4/index.json --extra-all $PC5 --extra-all $PC5 --extra-all $PC5 --epochs 2 --bs 12 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v5h192/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v5h192/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v5h192/last.pt > runs/crnn_v5h192/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v5h192/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v5h192/train.log)" >> $LOG
if [ ! -f runs/crnn_v5h192/best.pt ]; then echo "$(date) NO CHECKPOINT - V5H192_CHAIN_FAILED" >> $LOG; exit 1; fi

CK=runs/crnn_v5h192/best.pt; OUT=output/eval_v5h192; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v5h192_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v5h192_primus_val_ties.json --out assets/recognizer/tie_rescoring_v5h192.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v5h192.json"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 --dump-tie-scores output/postproc/v5h192_primus_test_ties.json --out $OUT/primus_test_greedy.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 $TIE --dump-preds $OUT/primus_test_preds.json --out $OUT/primus_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/camera_primus_index.json --split test --bs 16 --workers 2 $TIE --out $OUT/camera_test.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt $CK --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 $IGN $TIE --out $OUT/synth_incipits_cont.json >> $LOG 2>&1
for cfg in "data/synth_pages/meta.json pages" "data/corpus_pages/meta.json corpus"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 $IGN --seed 0 --out $OUT/${2}_clean.json --dump-staves $OUT/${2}_clean_staves.json >> $LOG 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta $1 --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/${2}_photo.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring assets/recognizer/tie_rescoring_v5h192.json --measures 16 --save-example "" --out output/addons/symphony_final_versions/v5h192.json > output/addons/symphony_final_versions/v5h192.log 2>&1
$PY scripts/h192_facts.py --no-geometry --dumps v5h192_S1=$OUT/primus_test_preds.json v5h192_P1=$OUT/pages_clean_staves.json v5h192_P2=$OUT/corpus_clean_staves.json --out $OUT/facts_after.json >> $LOG 2>&1
$PY scripts/h192_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
echo "$(date) V5H192_CHAIN_DONE" >> $LOG
