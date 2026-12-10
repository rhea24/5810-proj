#!/bin/bash
# Model experiments, second pass: the reader retrained with the parts layer, its control, then the rest.
cd "$(dirname "$0")/../.."
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
PY=${PY:-python}; M=scripts/model_iters; L=output/model_iters/chain.log
say() { echo "$(date) $*" >> $L; }
step() { say "START $*"; "$@" >> $L 2>&1; say "END ($?) $*"; }
train() {   # train <run dir> <args...>: resumes are not needed for a 40-minute run; a failed run is reported, not retried
  [ -f $1/best.pt ] || step $PY $M/train_parts.py --out "$@"
}
train runs/m11_full_parts --init runs/crnn_v8p/best.pt --head parts
[ -f runs/m11_full_parts/best.pt ] && step bash $M/eval_reader.sh m11_full_parts runs/m11_full_parts/best.pt
train runs/m11_full_flat --init runs/crnn_v8/best.pt --head flat
[ -f runs/m11_full_flat/best.pt ] && step bash $M/eval_reader.sh m11_full_flat runs/m11_full_flat/best.pt
# weight mixtures
step $PY $M/it14_soup.py select
step $PY $M/it14_soup.py choose
SOUP=$($PY -c "import json;print(json.load(open('output/model_iters/it14/chosen.json'))['selected'] or '')")
[ -n "$SOUP" ] && step bash $M/eval_reader.sh "soup" "runs/soups/$SOUP/best.pt"
# second decoder
step $PY $M/it13_decoder.py evidence
step $PY $M/it13_decoder.py train --epochs 8
step $PY $M/it13_decoder.py judge
# normalisation at reading time
step $PY $M/it15_adabn.py stats
step $PY $M/it15_adabn.py dev
step $PY $M/it15_adabn.py test
# sequence models
step $PY $M/it12_seq.py v8_ft --lr 1e-4 --epochs 4
step $PY $M/it12_seq.py v8_attn --lr 1e-4 --epochs 4
step $PY $M/it12_seq.py lstm --kd 1.0
step $PY $M/it12_seq.py tf4 --kd 1.0 --lr 5e-4
step $PY $M/it12_seq.py tf2 --kd 1.0 --lr 5e-4
step $PY $M/it12_seq.py hybrid --kd 1.0 --lr 5e-4
step $PY $M/it12_seq.py lstm
step $PY $M/it12_seq.py tf4 --lr 5e-4
step $PY $M/it12_seq.py report
say "CHAIN2_DONE"
