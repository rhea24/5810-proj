#!/bin/bash
# Chord-aware violin reader, second run: new chord rows start from their pitch's note rows.
#   bash scripts/run_d53_train2.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
PY=${PY:-python}
RUN=crnn_v13v2; LOG=runs/d53_train2.log
mkdir -p runs output/d53
echo "$(date) D53 run 2 start ($(git log -1 --format=%h))" >> $LOG
EXTRA="--extra-all data/page_crops_violin2/index.json --extra-all data/page_crops_violin2/index.json --extra-all data/page_crops_violin2/index.json"
EXTRA="$EXTRA --extra-all data/page_crops_violin/index.json"
for k in $(seq 1 15); do
  for d in mendel_t2c mendel_t2bc tchaik_t2c_test tchaik_t2c_test2 tchaik_t2c_test3; do EXTRA="$EXTRA --extra-all data/page_crops_$d/index.json"; done
done
$PY -m omr.train.train_recognizer --out runs/$RUN --init runs/crnn_v12v_B/epoch_4.pt --chord-rows-from-notes --sem-vocab semantic_v7v.json \
  --index data/primus_index_graceorder_sub8k.json --limit-val 1500 $EXTRA \
  --extra-all data/page_crops_v5/index.json --extra-all data/page_crops_corpus/index.json \
  --epochs 4 --bs 16 --lr 1e-4 --warmup 100 --aug 0.6 --xsqueeze 0.5 --agn-weight 0.3 --workers 2 --log-every 100 \
  --save-every 500 --save-epochs > runs/d53_train2_out.log 2>&1
echo "$(date) training exit $?; $(tail -1 runs/d53_train2_out.log)" >> $LOG
STACK="OMR_CROP_TALL=1 OMR_PAGE_TILT=1 OMR_PAGE_TRACK_EXTENT=1 OMR_KEY_SMOOTH=1 OMR_ACCIDENTAL_CARRY=1"
MS="--set mendel64 --pages 1 6 12 --skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json --typings output/violin_t2/typings/mendel_p00[16].json output/violin_t2/typings/mendel_p012.json"
TS="--set tchaik35_dev53 --pages 55 74 --skeleton assets/benchmarks/tchaik35_t2_test2.skeleton.json assets/benchmarks/tchaik35_t2_test3.skeleton.json --typings assets/benchmarks/tchaik35_t2_test2_p055.json assets/benchmarks/tchaik35_t2_test3_p074.json"
for ck in runs/$RUN/epoch_*.pt; do
  [ -f "$ck" ] || continue
  k=$(basename $(dirname $ck))_$(basename $ck .pt)
  env OMR_READ_ALTS=1 $STACK $PY scripts/violin_eval.py read --tag d53dev_m_$k --ckpt $ck --pages-dir data/scores/mendelssohn64/pages --pages 1 6 12 >> $LOG 2>&1
  env OMR_READ_ALTS=1 $STACK $PY scripts/violin_eval.py read --tag d53dev_t_$k --ckpt $ck --pages-dir data/scores/tchaik_vc35/pages --pages 55 74 >> $LOG 2>&1
  $PY scripts/bar_repair_eval.py --tag d53dev_m_$k $MS --repair --out output/d53/dev_m_$k.json >> $LOG 2>&1
  $PY scripts/bar_repair_eval.py --tag d53dev_t_$k $TS --repair --out output/d53/dev_t_$k.json >> $LOG 2>&1
done
grep -a 'repair=True' $LOG | tail -n 14
echo "$(date) D53_TRAIN_DONE" >> $LOG
