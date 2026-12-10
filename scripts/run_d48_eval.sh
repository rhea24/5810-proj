#!/bin/bash
# Accidental carry: piano test pages (read beforehand, tag d48test_v10p) scored with and without it.
#   bash scripts/run_d48_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/d48; LOG=runs/d48_eval.log
mkdir -p $OUT runs
echo "$(date) D48 eval start ($(git log -1 --format=%h))" >> $LOG
want=$(cut -d' ' -f1 assets/benchmarks/rach2_piano_c2t2.sha256)
got=$(sha256sum assets/benchmarks/rach2_piano_c2t2.json | cut -d' ' -f1)
if [ "$want" != "$got" ]; then echo "D48 truth hash mismatch: $got vs $want" | tee -a $LOG; exit 1; fi
$PY scripts/d48_eval.py score --tag d48test_v10p --out $OUT/test_base.json >> $LOG 2>&1
$PY scripts/d48_eval.py score --tag d48test_v10p --carry --out $OUT/test_carry.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v8.json"
for cfg in "p1 data/synth_pages/meta.json" "p2 data/corpus_pages/meta.json"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta $2 --n 80 --ignore-tokens keySignature-CM --seed 0 --out $OUT/${1}_base.json >> $LOG 2>&1
  env OMR_ACCIDENTAL_CARRY=1 $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta $2 --n 80 --ignore-tokens keySignature-CM --seed 0 --out $OUT/${1}_carry.json >> $LOG 2>&1
done
$PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_base.json > $OUT/e1_base.log 2>&1
env OMR_ACCIDENTAL_CARRY=1 $PY scripts/eval_symphony.py --ckpt runs/crnn_v8/best.pt --tie-rescoring assets/recognizer/tie_rescoring_v8.json --measures 16 --save-example "" --out $OUT/e1_carry.json > $OUT/e1_carry.log 2>&1
$PY scripts/d48_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 5 $LOG
echo "$(date) D48_EVAL_DONE" >> $LOG
