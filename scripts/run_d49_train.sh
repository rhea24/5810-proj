#!/bin/bash
# Violin-part reader v12v: v8 fine-tuned on synthetic (and optionally typed) violin staves, each epoch scored.
#   bash scripts/run_d49_train.sh <run name> [--with-typed]
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
RUN=$1; TYPED=$2
LOG=runs/d49_${RUN}.log
mkdir -p runs output/violin_eval
echo "$(date) D49 $RUN start ($(git log -1 --format=%h))" >> $LOG
EXTRA="--extra-all data/page_crops_violin/index.json --extra-all data/page_crops_violin/index.json"
if [ "$TYPED" = "--with-typed" ]; then
  for k in $(seq 1 20); do EXTRA="$EXTRA --extra-all data/page_crops_mendel_t2/index.json --extra-all data/page_crops_mendel_t2b/index.json"; done
fi
$PY -m omr.train.train_recognizer --out runs/crnn_v12v_$RUN --init runs/crnn_v8/best.pt --sem-vocab semantic_v6v.json \
  --index data/primus_index_graceorder_sub8k.json --limit-val 1500 $EXTRA \
  --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json \
  --epochs 5 --bs 24 --lr 1e-4 --warmup 100 --aug 0.6 --xsqueeze 0.5 --agn-weight 0.3 --workers 2 --log-every 100 \
  --save-every 500 --save-epochs > runs/d49_${RUN}_train.log 2>&1
echo "$(date) training exit $?; $(tail -1 runs/d49_${RUN}_train.log)" >> $LOG
DEV="1 6 12"; TYPINGS="output/violin_t2/typings/mendel_p001.json output/violin_t2/typings/mendel_p006.json output/violin_t2/typings/mendel_p012.json"
for ck in runs/crnn_v12v_$RUN/epoch_*.pt; do
  k=$(basename $ck .pt)
  env OMR_CROP_TALL=1 $PY scripts/violin_eval.py read --tag v12v_${RUN}_$k --ckpt $ck --pages-dir data/scores/mendelssohn64/pages --pages $DEV >> $LOG 2>&1
  $PY scripts/violin_eval.py score --tag v12v_${RUN}_$k --skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json --typing $TYPINGS \
    --out output/violin_eval/dev_v12v_${RUN}_$k.json >> $LOG 2>&1
done
grep -a 'strict note F1' $LOG | tail -n 8
echo "$(date) D49_${RUN}_DONE" >> $LOG
