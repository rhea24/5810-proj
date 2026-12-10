#!/bin/bash
# Re-run the clean PrIMuS test evaluation of v1 once eval_all.sh has finished.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2
PY=${PY:-python}
until grep -q "EVAL_DONE" output/eval_v1.log 2>/dev/null; do sleep 15; done
$PY -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split test --bs 16 --workers 4 --out output/eval_v1/primus_test.json > output/eval_v1/primus_test_rerun.log 2>&1
$PY -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split test --limit 1000 --bs 16 --workers 4 --out output/eval_v1/primus_test_1000_greedy.json >> output/eval_v1/primus_test_rerun.log 2>&1
echo "CLEAN_RERUN_DONE" >> output/eval_v1/primus_test_rerun.log
