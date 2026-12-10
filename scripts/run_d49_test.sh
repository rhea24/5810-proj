#!/bin/bash
# Violin-part test pages read by v8 and the violin reader v12v, also with the page switches and key smoothing.
#   bash scripts/run_d49_test.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/violin_eval; LOG=runs/d49_test.log
echo "$(date) D49 test start ($(git log -1 --format=%h))" >> $LOG
while read -r want file; do
  got=$(sha256sum "assets/benchmarks/$file" | cut -d' ' -f1)
  if [ "$want" != "$got" ]; then echo "test truth hash mismatch: $file" | tee -a $LOG; exit 1; fi
done < assets/benchmarks/tchaik35_t2_test.sha256
CK=$($PY -c "import json; print(json.load(open('$OUT/choice_d49.json'))['ckpt'])")
TEST="52 61 70"; TRUTH="assets/benchmarks/tchaik35_t2_test_p052.json assets/benchmarks/tchaik35_t2_test_p061.json assets/benchmarks/tchaik35_t2_test_p070.json"
$PY scripts/violin_eval.py read --tag test_v8 --pages-dir data/scores/tchaik_vc35/pages --pages $TEST >> $LOG 2>&1
env OMR_CROP_TALL=1 $PY scripts/violin_eval.py read --tag test_v12v --ckpt $CK --pages-dir data/scores/tchaik_vc35/pages --pages $TEST >> $LOG 2>&1
$PY scripts/violin_eval.py score --tag test_v8 --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typing $TRUTH --out $OUT/test_v8.json >> $LOG 2>&1
$PY scripts/violin_eval.py score --tag test_v12v --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typing $TRUTH --out $OUT/test_v12v.json >> $LOG 2>&1
D50="OMR_PAGE_TILT=1 OMR_PAGE_TRACK_EXTENT=1"
env $D50 $PY scripts/violin_eval.py read --tag test_v8_d50 --pages-dir data/scores/tchaik_vc35/pages --pages $TEST >> $LOG 2>&1
env $D50 OMR_CROP_TALL=1 $PY scripts/violin_eval.py read --tag test_v12v_d50 --ckpt $CK --pages-dir data/scores/tchaik_vc35/pages --pages $TEST >> $LOG 2>&1
env OMR_KEY_SMOOTH=1 $PY scripts/violin_eval.py read --tag test_v8_keys --pages-dir data/scores/tchaik_vc35/pages --pages $TEST >> $LOG 2>&1
for tag in test_v8_d50 test_v12v_d50 test_v8_keys; do
  $PY scripts/violin_eval.py score --tag $tag --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typing $TRUTH --out $OUT/$tag.json >> $LOG 2>&1
done
for cfg in "p1 data/synth_pages/meta.json" "p2 data/corpus_pages/meta.json"; do
  set -- $cfg
  for ph in "clean 0" "photo 0.8"; do
    set -- $1 $2 $ph
    $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --photo $4 --analysis-only --seed 0 --out $OUT/d50_${1}_${3}_base.json >> $LOG 2>&1
    env $D50 $PY -m omr.eval.evaluate_pages --meta $2 --n 80 --photo $4 --analysis-only --seed 0 --out $OUT/d50_${1}_${3}_switches.json >> $LOG 2>&1
    set -- $1 $2
  done
done
env $D50 $PY scripts/eval_real_score_pages.py --pages 1-8 --out $OUT/r1_d50.json >> $LOG 2>&1
TIE="--tie-rescoring assets/recognizer/tie_rescoring_v8.json"
$PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --out $OUT/p1_v8.json >> $LOG 2>&1
env OMR_CROP_TALL=1 $PY -m omr.eval.evaluate_pages --ckpt $CK $TIE --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --out $OUT/p1_v12v.json >> $LOG 2>&1
env OMR_KEY_SMOOTH=1 $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_v8/best.pt $TIE --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --out $OUT/p1_v8_keys.json >> $LOG 2>&1
$PY scripts/d49_verdict.py --out $OUT/d49_verdict.json >> $LOG 2>&1
$PY scripts/d50_verdict.py --out $OUT/d50_verdict.json >> $LOG 2>&1
$PY scripts/d51_verdict.py --out $OUT/d51_verdict.json >> $LOG 2>&1
tail -n 20 $LOG
echo "$(date) D49_TEST_DONE" >> $LOG
