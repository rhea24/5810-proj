#!/bin/bash
# Readers with attention layers (v8a, v8pa) through the pipeline tests, then a control with recurrent layers.
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
PY=${PY:-python}; M=scripts/model_iters; L=output/model_iters/chain.log
say() { echo "$(date) $*" >> $L; }
step() { say "START $*"; "$@" >> $L 2>&1; say "END ($?) $*"; }
step bash $M/eval_reader.sh v8a runs/crnn_v8a/best.pt
step bash $M/eval_reader.sh v8pa runs/crnn_v8pa/best.pt
step $PY $M/it12_stack.py judge
step $PY $M/it12_stack.py crops
step $PY $M/it12_seq.py v8_rnn --lr 1e-4 --epochs 4
step $PY $M/it12_seq.py report
say "CHAIN4_DONE"
