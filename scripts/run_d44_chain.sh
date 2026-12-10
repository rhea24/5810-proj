#!/bin/bash
# Reader v10p: v9 fine-tuned on typed piano staves; epoch picked on development pages, then test pages.
#   bash scripts/run_d44_chain.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
LOG=runs/d44_chain.log; OUT=output/d44
mkdir -p runs $OUT
echo "$(date) D44 chain start ($(git log -1 --format=%h))" >> $LOG
$PY scripts/piano_t2_labels.py labels --typing "assets/benchmarks/rach2_piano_t2_train.typing_*.json" --out data/page_crops_rach2_t2 >> $LOG 2>&1
[ -f data/page_crops_rach2_t2/index.json ] || { echo "$(date) labels failed - D44_CHAIN_FAILED" >> $LOG; exit 1; }
$PY scripts/build_semantic_v4.py --labels data/page_crops_rach2_t2/index.json --out data/vocab/semantic_v4.json >> $LOG 2>&1
# training
REAL=""; for k in $(seq 1 20); do REAL="$REAL --extra-all data/page_crops_rach2_t2/index.json"; done
$PY -m omr.train.train_recognizer --out runs/crnn_v10p --init runs/crnn_v9/best.pt --sem-vocab semantic_v4.json \
  --index data/primus_index_graceorder_sub8k.json --limit-val 1500 $REAL \
  --extra-all data/page_crops_chords_v9/index.json --extra-all data/page_crops_chords_v9_corpus/index.json \
  --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json \
  --epochs 6 --bs 24 --lr 1e-4 --warmup 100 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 100 --save-every 500 --save-epochs \
  > runs/d44_train.log 2>&1
echo "$(date) training exit $?; $(tail -1 runs/d44_train.log)" >> $LOG
ls runs/crnn_v10p/epoch_*.pt > /dev/null 2>&1 || { echo "$(date) no epoch - D44_CHAIN_FAILED" >> $LOG; exit 1; }
# development pages, every epoch
DEV="1 5 41 47 50"; TIE9=assets/recognizer/tie_rescoring_v9.json
$PY scripts/d44_piano_eval.py read --tag v9 --ckpt runs/crnn_v9/best.pt --tie $TIE9 --pages $DEV --device cuda >> $LOG 2>&1
for snap in "" "--snap"; do $PY scripts/d44_piano_eval.py score --tag v9 --pages $DEV $snap --out $OUT/dev_v9${snap:+_snap}.json >> $LOG 2>&1; done
for ck in runs/crnn_v10p/epoch_*.pt; do
  k=$(basename $ck .pt)
  $PY scripts/d44_piano_eval.py read --tag v10p_$k --ckpt $ck --tie $TIE9 --pages $DEV --device cuda >> $LOG 2>&1
  for snap in "" "--snap"; do $PY scripts/d44_piano_eval.py score --tag v10p_$k --pages $DEV $snap --out $OUT/dev_v10p_${k}${snap:+_snap}.json >> $LOG 2>&1; done
done
$PY - >> $LOG 2>&1 <<'PYEOF'
import glob, json
rows = [(json.load(open(f))["mean_bar_pitch_f1"], f) for f in glob.glob("output/d44/dev_v10p_*.json")]
best = max(rows)
f = best[1]
ep = f.split("dev_v10p_")[1].replace("_snap", "").replace(".json", "")
choice = {"rule": "the epoch and the snap with the highest mean bar pitch F1 on the development pages 1, 5, 41, 47, 50",
          "epoch": ep, "snap": f.endswith("_snap.json"), "dev_mean_bar_pitch_f1": best[0],
          "all": sorted(((round(m, 4), f.split("/")[-1].split("\\")[-1]) for m, f in rows), reverse=True),
          "v9": json.load(open("output/d44/dev_v9.json"))["mean_bar_pitch_f1"], "v9_snap": json.load(open("output/d44/dev_v9_snap.json"))["mean_bar_pitch_f1"]}
json.dump(choice, open("output/d44/choice.json", "w"), indent=1)
print("choice:", choice["epoch"], "snap" if choice["snap"] else "no snap", round(best[0], 4), "| v9", round(choice["v9"], 4), "v9+snap", round(choice["v9_snap"], 4))
PYEOF
# test pages
n=0
until [ -f assets/benchmarks/rach2_piano_c2c.sha256 ]; do n=$((n+1)); [ $n -gt 360 ] && { echo "$(date) test truth not frozen in 12 h - D44_CHAIN_FAILED" >> $LOG; exit 1; }; sleep 120; done
echo "$(date) test truth frozen: $(cat assets/benchmarks/rach2_piano_c2c.sha256)" >> $LOG
EP=$($PY -c "import json; print(json.load(open('output/d44/choice.json'))['epoch'])")
SNAP=$($PY -c "import json; print('--snap' if json.load(open('output/d44/choice.json'))['snap'] else '')")
TEST="20 55 74"
$PY scripts/d44_piano_eval.py read --tag test_v8 --ckpt runs/crnn_v8/best.pt --tie assets/recognizer/tie_rescoring_v8.json --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py read --tag test_v9 --ckpt runs/crnn_v9/best.pt --tie $TIE9 --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py read --tag test_v10p --ckpt runs/crnn_v10p/$EP.pt --tie $TIE9 --pages $TEST --device cuda >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag test_v8 --pages $TEST --out $OUT/test_v8.json >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag test_v9 --pages $TEST --snap --out $OUT/test_v9_snap.json >> $LOG 2>&1
$PY scripts/d44_piano_eval.py score --tag test_v10p --pages $TEST $SNAP --out $OUT/test_v10p.json >> $LOG 2>&1
$PY scripts/d44_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 6 $LOG
echo "$(date) D44_CHAIN_DONE" >> $LOG
