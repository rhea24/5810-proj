#!/bin/bash
# Page switches and slot timelines on a second set of symphony pages, with the layout and other benchmarks.
#   bash scripts/run_d46b_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/d46b; LOG=runs/d46b_eval.log
mkdir -p $OUT runs
echo "$(date) D46b eval start ($(git log -1 --format=%h))" >> $LOG
want=$(cut -d' ' -f1 assets/benchmarks/tchaik5_systems_17_24.sha256)
got=$(sha256sum assets/benchmarks/tchaik5_systems_17_24.json | cut -d' ' -f1)
if [ "$want" != "$got" ]; then echo "T5-S2 truth hash mismatch: $got vs $want" | tee -a $LOG; exit 1; fi
PSW="OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 OMR_SKEW_REFINE=1 OMR_PAGE_BODY_LEFT=1"
T2=assets/benchmarks/tchaik5_systems_17_24.json
env $PSW $PY scripts/t5_eval.py --pages 17-24 --mode slots --truth $T2 --out $OUT/heldout_switches.json >> $LOG 2>&1
$PY scripts/t5_eval.py --pages 17-24 --mode base --truth $T2 --out $OUT/heldout_base.json >> $LOG 2>&1
env $PSW $PY scripts/eval_real_score_pages.py --pages 1-8 --out $OUT/r1_switches.json >> $LOG 2>&1
for cfg in "p1 data/synth_pages/meta.json" "p2 data/corpus_pages/meta.json"; do
  set -- $cfg
  for ph in "clean 0" "photo 0.8"; do
    set -- $1 $2 $ph
    $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --photo $4 --analysis-only --seed 0 --out $OUT/${1}_${3}_base.json >> $LOG 2>&1
    env $PSW $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --photo $4 --analysis-only --seed 0 --out $OUT/${1}_${3}_switches.json >> $LOG 2>&1
    set -- $1 $2
  done
done
$PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_base.json > $OUT/e1_base.log 2>&1
env $PSW $PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_page_switches.json > $OUT/e1_page_switches.log 2>&1
env $PSW OMR_SLOTS=1 $PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_switches.json > $OUT/e1_switches.log 2>&1
$PY scripts/d46b_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 7 $LOG
echo "$(date) D46B_EVAL_DONE" >> $LOG
