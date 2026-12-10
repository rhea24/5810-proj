#!/bin/bash
# Chord-aware violin reader test: test pages read by v12v and the chosen v13v, scored with the bar repair.
#   bash scripts/run_d53_test.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3
PY=${PY:-python}
OUT=output/d53/test; LOG=runs/d53_test.log
mkdir -p $OUT runs
echo "$(date) D53 test start ($(git log -1 --format=%h))" >> $LOG
while read -r want file; do
  got=$(sha256sum "assets/benchmarks/$file" | cut -d' ' -f1)
  if [ "$want" != "$got" ]; then echo "test truth hash mismatch: $file" | tee -a $LOG; exit 1; fi
done < assets/benchmarks/d53_test.sha256
CK13=$($PY -c "import json; print(json.load(open('output/d53/choice.json'))['ckpt'])")
STACK="OMR_CROP_TALL=1 OMR_PAGE_TILT=1 OMR_PAGE_TRACK_EXTENT=1 OMR_KEY_SMOOTH=1 OMR_ACCIDENTAL_CARRY=1"
TS="--set tchaik35_test4 --pages 53 64 67 72 --skeleton assets/benchmarks/tchaik35_t2_test4.skeleton.json --typings assets/benchmarks/tchaik35_t2_test4_p0*.json"
MS="--set mendel64_test --pages 3 --skeleton assets/benchmarks/mendel64_t2_test.skeleton.json --typings assets/benchmarks/mendel64_t2_test_p003.json"
for r in v12v v13v; do
  if [ $r = v12v ]; then CK=runs/crnn_v12v_B/epoch_4.pt; else CK=$CK13; fi
  env OMR_READ_ALTS=1 $STACK $PY scripts/violin_eval.py read --tag d53test_t_$r --ckpt $CK --pages-dir data/scores/tchaik_vc35/pages --pages 53 64 67 72 >> $LOG 2>&1
  env OMR_READ_ALTS=1 $STACK $PY scripts/violin_eval.py read --tag d53test_m_$r --ckpt $CK --pages-dir data/scores/mendelssohn64/pages --pages 3 >> $LOG 2>&1
  $PY scripts/bar_repair_eval.py --tag d53test_t_$r $TS --repair --out $OUT/${r}_tchaik.json >> $LOG 2>&1
  $PY scripts/bar_repair_eval.py --tag d53test_m_$r $MS --repair --out $OUT/${r}_mendel.json >> $LOG 2>&1
  env OMR_CROP_TALL=1 $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring assets/recognizer/tie_rescoring_v8.json \
    --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM,tuplet-start-3,tuplet-end --seed 0 --out $OUT/p1_$r.json >> $LOG 2>&1
done
$PY scripts/d53_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 12 $LOG
echo "$(date) D53_TEST_DONE" >> $LOG
