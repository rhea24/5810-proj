#!/bin/bash
# Two follow-up runs: the attention decoder trained longer, and the v8c + v8f mixture through the pipeline.
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
PY=${PY:-python}; M=scripts/model_iters; L=output/model_iters/chain.log
say() { echo "$(date) $*" >> $L; }
step() { say "START $*"; "$@" >> $L 2>&1; say "END ($?) $*"; }
until grep -q "CHAIN2_DONE" $L; do sleep 30; done
step $PY $M/it13_decoder.py train --epochs 40 --tag long
step $PY $M/it13_decoder.py judge --tag long
step bash $M/eval_reader.sh soup_v8c_v8f "runs/soups/v8c+v8f/best.pt"
say "CHAIN3_DONE"
