#!/bin/bash
# Bar repair (joint step) test: violin test pages scored without and with it, then the other benchmarks.
#   bash scripts/run_d52b_test.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/bar_check/test52b; LOG=runs/d52b_test.log
mkdir -p $OUT runs
echo "$(date) D52b test start ($(git log -1 --format=%h))" >> $LOG
while read -r want file; do
  got=$(sha256sum "assets/benchmarks/$file" | cut -d' ' -f1)
  if [ "$want" != "$got" ]; then echo "test truth hash mismatch: $file" | tee -a $LOG; exit 1; fi
done < assets/benchmarks/tchaik35_t2_test3.sha256
STACK="OMR_CROP_TALL=1 OMR_PAGE_TILT=1 OMR_PAGE_TRACK_EXTENT=1 OMR_KEY_SMOOTH=1 OMR_ACCIDENTAL_CARRY=1"
PAGES="54 62 65 74"
env OMR_READ_ALTS=1 $PY scripts/violin_eval.py read --tag d52btest_v8 --pages-dir data/scores/tchaik_vc35/pages --pages $PAGES >> $LOG 2>&1
env OMR_READ_ALTS=1 $STACK $PY scripts/violin_eval.py read --tag d52btest_stack --ckpt runs/crnn_v12v_B/epoch_4.pt \
  --pages-dir data/scores/tchaik_vc35/pages --pages $PAGES >> $LOG 2>&1
TS="--set tchaik35_test3 --pages $PAGES --skeleton assets/benchmarks/tchaik35_t2_test3.skeleton.json --typings assets/benchmarks/tchaik35_t2_test3_p0*.json"
SET="--steps metre,joint --triplet-cost 1 --value-margin 2 --tau 5 --max-changes 3"
for r in v8 stack; do
  $PY scripts/bar_repair_eval.py --tag d52btest_$r $TS --out $OUT/${r}_base.json >> $LOG 2>&1
  $PY scripts/bar_repair_eval.py --tag d52btest_$r $TS --repair $SET --out $OUT/${r}_repair.json >> $LOG 2>&1
done
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v8.json"
IGN="--ignore-tokens keySignature-CM,tuplet-start-3,tuplet-end"
REP="OMR_BAR_REPAIR=1 OMR_BAR_REPAIR_STEPS=metre,joint OMR_BAR_TRIPLET_COST=1 OMR_BAR_VALUE_MARGIN=2"
for cfg in "p1 data/synth_pages/meta.json" "p2 data/corpus_pages/meta.json"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta $2 --n 80 $IGN --seed 0 --out $OUT/${1}_base.json >> $LOG 2>&1
  env $REP $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta $2 --n 80 $IGN --seed 0 --out $OUT/${1}_repair.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt $TIE --measures 16 --save-example "" --out $OUT/e1_base.json > $OUT/e1_base.log 2>&1
env $REP $PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt $TIE --measures 16 --save-example "" --out $OUT/e1_repair.json > $OUT/e1_repair.log 2>&1
$PY scripts/d52b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 16 $LOG
echo "$(date) D52B_TEST_DONE" >> $LOG
