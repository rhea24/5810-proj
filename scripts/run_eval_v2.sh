#!/bin/bash
# Final evaluation of recognizer v2 (run detached when the GPU is free):
#   powershell -File scripts/detach.ps1 -Script "$(pwd)/scripts/run_eval_v2.sh"
cd "$(dirname "$0")/.."
bash scripts/eval_all.sh runs/crnn_v2/best.pt v2 data/lm_semantic_v2.json > output/eval_v2.log 2>&1
python scripts/summarize_results.py output/eval_v1 output/eval_v2 > output/eval_summary.md 2>&1
echo "$(date) v2 eval finished" >> runs/queue.log
