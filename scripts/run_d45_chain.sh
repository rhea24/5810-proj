#!/bin/bash
# Reader v11p: v9 fine-tuned on more typed piano staves; epoch picked on development pages, then test pages.
#   bash scripts/run_d45_chain.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
LOG=runs/d45_chain.log; OUT=output/d45
mkdir -p runs $OUT
echo "$(date) D45 chain start ($(git log -1 --format=%h))" >> $LOG
$PY scripts/piano_t2_labels.py labels --typing "assets/benchmarks/rach2_piano_t2_train.typing_*.json" "assets/benchmarks/rach2_piano_t2_train2.typing_*.json" --out data/page_crops_rach2_t2b >> $LOG 2>&1
[ -f data/page_crops_rach2_t2b/index.json ] || { echo "$(date) labels failed - D45_CHAIN_FAILED" >> $LOG; exit 1; }
$PY scripts/build_semantic_v4.py --base data/vocab/semantic_v4.json --labels data/page_crops_rach2_t2b/index.json --out data/vocab/semantic_v5.json >> $LOG 2>&1
# training
REAL=""; for k in $(seq 1 12); do REAL="$REAL --extra-all data/page_crops_rach2_t2b/index.json"; done
ARGS="--out runs/crnn_v11p --init runs/crnn_v9/best.pt --sem-vocab semantic_v5.json --index data/primus_index_graceorder_sub8k.json --limit-val 1500 $REAL --extra-all data/page_crops_chords_v9/index.json --extra-all data/page_crops_chords_v9_corpus/index.json --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json --epochs 6 --bs 24 --lr 1e-4 --warmup 100 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 100 --save-every 500 --save-epochs"
$PY -m omr.train.train_recognizer $ARGS > runs/d45_train.log 2>&1
for attempt in 1 2 3 4 5 6; do
  [ -f runs/crnn_v11p/epoch_5.pt ] && break
  [ -f runs/crnn_v11p/last.pt ] || break
  echo "$(date) resume attempt $attempt" >> $LOG
  $PY -m omr.train.train_recognizer $ARGS --resume runs/crnn_v11p/last.pt > runs/d45_train_resume$attempt.log 2>&1
done
echo "$(date) training done: $(ls runs/crnn_v11p/epoch_*.pt 2>/dev/null | tr '\n' ' ')" >> $LOG
ls runs/crnn_v11p/epoch_*.pt > /dev/null 2>&1 || { echo "$(date) no epoch - D45_CHAIN_FAILED" >> $LOG; exit 1; }
# development pages, every epoch
DEV="1 5 41 47 50 20 55 74"; TIE9=assets/recognizer/tie_rescoring_v9.json
$PY scripts/d44_piano_eval.py read --tag d45dev_v10p --ckpt runs/crnn_v10p/epoch_2.pt --tie $TIE9 --pages $DEV --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag d45dev_v10p --pages $DEV --snap --out $OUT/dev_v10p_snap.json >> $LOG 2>&1
for ck in runs/crnn_v11p/epoch_*.pt; do
  k=$(basename $ck .pt)
  $PY scripts/d44_piano_eval.py read --tag v11p_$k --ckpt $ck --tie $TIE9 --pages $DEV --device cuda >> $LOG 2>&1
  for snap in "" "--snap"; do $PY scripts/d44_piano_eval.py score --tag v11p_$k --pages $DEV $snap --out $OUT/dev_v11p_${k}${snap:+_snap}.json >> $LOG 2>&1; done
done
$PY - >> $LOG 2>&1 <<'PYEOF'
import glob, json
rows = [(json.load(open(f))["mean_bar_pitch_f1"], f) for f in glob.glob("output/d45/dev_v11p_*.json")]
best = max(rows)
f = best[1]
ep = f.replace("\\", "/").split("dev_v11p_")[1].replace("_snap", "").replace(".json", "")
choice = {"rule": "the epoch and the snap with the highest mean bar pitch F1 on the development pages 1, 5, 41, 47, 50, 20, 55, 74",
          "epoch": ep, "snap": f.endswith("_snap.json"), "dev_mean_bar_pitch_f1": best[0],
          "all": sorted(((round(m, 4), f.replace("\\", "/").split("/")[-1]) for m, f in rows), reverse=True),
          "v10p_snap": json.load(open("output/d45/dev_v10p_snap.json"))["mean_bar_pitch_f1"]}
json.dump(choice, open("output/d45/choice.json", "w"), indent=1)
print("choice:", choice["epoch"], "snap" if choice["snap"] else "no snap", round(best[0], 4), "| v10p + snap", round(choice["v10p_snap"], 4))
PYEOF
# test pages
n=0
until [ -f assets/benchmarks/rach2_piano_c2c2.sha256 ]; do n=$((n+1)); [ $n -gt 360 ] && { echo "$(date) test truth not frozen in 12 h - D45_CHAIN_FAILED" >> $LOG; exit 1; }; sleep 120; done
echo "$(date) test truth frozen: $(cat assets/benchmarks/rach2_piano_c2c2.sha256)" >> $LOG
EP=$($PY -c "import json; print(json.load(open('output/d45/choice.json'))['epoch'])")
SNAP=$($PY -c "import json; print('--snap' if json.load(open('output/d45/choice.json'))['snap'] else '')")
TEST="37 63 77"
$PY scripts/d44_piano_eval.py read --tag d45test_v8 --ckpt runs/crnn_v8/best.pt --tie assets/recognizer/tie_rescoring_v8.json --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py read --tag d45test_v9 --ckpt runs/crnn_v9/best.pt --tie $TIE9 --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py read --tag d45test_v10p --ckpt runs/crnn_v10p/epoch_2.pt --tie $TIE9 --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py read --tag d45test_v11p --ckpt runs/crnn_v11p/$EP.pt --tie $TIE9 --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag d45test_v8 --pages $TEST --out $OUT/test_v8.json >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag d45test_v9 --pages $TEST --snap --out $OUT/test_v9_snap.json >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag d45test_v10p --pages $TEST --snap --out $OUT/test_v10p.json >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag d45test_v11p --pages $TEST $SNAP --out $OUT/test_v11p.json >> $LOG 2>&1
$PY scripts/d45_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 6 $LOG
echo "$(date) D45_CHAIN_DONE" >> $LOG
