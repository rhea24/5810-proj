#!/bin/bash
# Page tilt, true left edge and slot timelines on symphony pages, with the layout and other benchmarks.
#   bash scripts/run_d46_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/d46; LOG=runs/d46_eval.log
mkdir -p $OUT runs
echo "$(date) D46 eval start ($(git log -1 --format=%h))" >> $LOG
SW="OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1"
env OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 $PY scripts/t5_eval.py --pages 9-16 --mode slots --out $OUT/heldout_slots.json >> $LOG 2>&1
$PY scripts/t5_eval.py --pages 9-16 --mode base --out $OUT/heldout_base.json >> $LOG 2>&1
env OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 $PY scripts/eval_real_score_pages.py --pages 1-8 --out $OUT/r1_switches.json >> $LOG 2>&1
for cfg in "p1 data/synth_pages/meta.json" "p2 data/corpus_pages/meta.json"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --analysis-only --seed 0 --out $OUT/${1}_base.json >> $LOG 2>&1
  env OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --analysis-only --seed 0 --out $OUT/${1}_switches.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_base.json > $OUT/e1_base.log 2>&1
env OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 OMR_SLOTS=1 $PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_switches.json > $OUT/e1_switches.log 2>&1
$PY scripts/d46_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 6 $LOG
echo "$(date) D46_EVAL_DONE" >> $LOG
