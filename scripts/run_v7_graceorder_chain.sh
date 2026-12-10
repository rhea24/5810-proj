#!/bin/bash
# Reader v7: the base reader fine-tuned on train labels with grace notes in drawn order, then the benchmarks.
# Launch detached:  powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_v7_graceorder_chain.sh"
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=${PY:-python}
LOG=runs/v7_chain.log
mkdir -p runs/crnn_v7 output/eval_v7 runs/pids
echo "$(date) v7 chain queued - waiting for V6_CHAIN_DONE (or V6_CHAIN_FAILED) in runs/v6_chain.log" >> $LOG
until grep -q -e "V6_CHAIN_DONE" -e "V6_CHAIN_FAILED" runs/v6_chain.log 2>/dev/null; do sleep 60; done
echo "$(date) v6 chain finished: $(grep -e V6_CHAIN_DONE -e V6_CHAIN_FAILED runs/v6_chain.log | tail -1)" >> $LOG

# wait for the relabelled train indices; validation and test entries must be unchanged
IDX=data/primus_index_graceorder.json; CIDX=data/camera_primus_index_graceorder.json
n=0
until [ -f $IDX ] && [ -f $CIDX ]; do
  n=$((n + 1)); [ $n -gt 360 ] && { echo "$(date) $IDX / $CIDX still missing after 6 h - V7_CHAIN_FAILED" >> $LOG; exit 1; }
  [ $((n % 10)) -eq 1 ] && echo "$(date) waiting for $IDX and $CIDX" >> $LOG
  sleep 60
done
# the indices are written in place, so wait until both sizes are stable
prev=""
while :; do
  cur="$(stat -c %s $IDX $CIDX 2>/dev/null | tr '\n' ' ')"
  [ -n "$cur" ] && [ "$cur" = "$prev" ] && break
  prev=$cur; sleep 60
done
echo "$(date) relabelled indices present and stable ($cur bytes)" >> $LOG
$PY - $IDX data/primus_index.json $CIDX data/camera_primus_index.json >> $LOG 2>&1 <<'EOF'
import json, sys
split = json.load(open("data/primus_split.json", encoding="utf-8"))
held = set(split["val"]) | set(split["test"])
a = sys.argv[1:]
for new, old in zip(a[0::2], a[1::2]):
    ref = {e["id"]: (e["semantic"], e.get("agnostic")) for e in json.load(open(old, encoding="utf-8")) if e["id"] in held}
    cur = {e["id"]: (e["semantic"], e.get("agnostic")) for e in json.load(open(new, encoding="utf-8")) if e["id"] in held}
    differ = [i for i in ref if cur.get(i) != ref[i]]
    lost = sorted(set(ref) - set(cur))
    print(f"{new}: {len(ref)} val/test entries compared with {old}: {len(differ)} differ, {len(lost)} missing")
    if differ or lost:
        print("  first:", (differ or lost)[:5]); sys.exit(1)
print("val/test entries of the relabelled indices are identical to the originals")
EOF
[ $? -eq 0 ] || { echo "$(date) relabelled index differs from the original on val/test ids - V7_CHAIN_FAILED" >> $LOG; exit 1; }

eval "$($PY scripts/pick_base.py --sh)"
[ -n "$BASE" ] && [ -f "$CK" ] || { echo "$(date) pick_base failed (BASE='$BASE', CK='$CK') - V7_CHAIN_FAILED" >> $LOG; exit 1; }
$PY scripts/pick_base.py --json > output/eval_v7/base.json
echo "$(date) v7 chain start: base $BASE ($BASE_REASON); init $CK; tie $TIE; eval $EVAL" >> $LOG
echo "$(date) extra-all (the base's own list): $EXTRA_ALL" >> $LOG

# training; a crash resumes from last.pt (--resume overrides --init)
TRAIN_ARGS="--out runs/crnn_v7 --init $CK --sem-vocab semantic_v2.json --index $IDX --extra-index $CIDX --extra-frac 0.25 $EXTRA_ALL --epochs 2 --bs 24 --lr 1e-4 --warmup 200 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 200 --save-every 1000"
$PY -m omr.train.train_recognizer $TRAIN_ARGS > runs/crnn_v7/train.log 2>&1; RC=$?
for attempt in 1 2; do
  if [ $RC -ne 0 ] && [ -f runs/crnn_v7/last.pt ]; then
    echo "$(date) training exit $RC - resuming from last.pt (attempt $attempt)" >> $LOG
    $PY -m omr.train.train_recognizer $TRAIN_ARGS --resume runs/crnn_v7/last.pt > runs/crnn_v7/train_resume$attempt.log 2>&1; RC=$?
  fi
done
echo "TRAIN_EXIT=$RC" >> runs/crnn_v7/train.log
echo "$(date) training finished: $(tail -1 runs/crnn_v7/train.log)" >> $LOG
if [ ! -f runs/crnn_v7/best.pt ]; then echo "$(date) NO CHECKPOINT - V7_CHAIN_FAILED" >> $LOG; exit 1; fi

# tie thresholds on validation
CK7=runs/crnn_v7/best.pt; OUT=output/eval_v7; IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_recognizer --ckpt $CK7 --split val --bs 16 --workers 2 --dump-tie-scores output/postproc/v7_primus_val_ties.json --out $OUT/primus_val.json >> $LOG 2>&1
$PY scripts/tune_tie_rescoring.py --tune output/postproc/v7_primus_val_ties.json --out assets/recognizer/tie_rescoring_v7.json --report $OUT/tie_tuning_report.json >> $LOG 2>&1
TIE7=assets/recognizer/tie_rescoring_v7.json; TIEARG="--tie-rescoring $TIE7"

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
echo "$(date) V7_CHAIN_DONE" >> $LOG
