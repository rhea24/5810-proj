#!/bin/bash
# Transposing-wind labels in the condensed alignment: the concerto with and without them, other benchmarks.
#   bash scripts/run_d39_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
CK=${CK:-runs/crnn_v8/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v8.json}
OUT=output/eval_d39; LOG=runs/d39_eval.log
mkdir -p $OUT/rach2_d39 $OUT/rach2_base runs
echo "$(date) D39 eval start: reader $CK, ties $TIE" >> $LOG
P=data/scores/rach2/pages
PAGES=""; for k in $(seq -w 1 16); do PAGES="$PAGES $P/p0$k.png"; done
$PY -m omr.inference.full --image $PAGES --out $OUT/rach2_d39/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2_d39/read.log 2>&1
echo "$(date) D39 read done" >> $LOG
OMR_D39_ALIASES=0 OMR_SYMPHONY_ABLATION=pairlabel_off,continuity_off \
  $PY -m omr.inference.full --image $PAGES --out $OUT/rach2_base/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2_base/read.log 2>&1
echo "$(date) base read done" >> $LOG
$PY scripts/eval_real_score_assignments.py --score $OUT/rach2_d39/score.json --out $OUT/assign_d39.json >> $LOG 2>&1
$PY scripts/eval_real_score_assignments.py --score $OUT/rach2_base/score.json --out $OUT/assign_base.json >> $LOG 2>&1
$PY scripts/playback_smoothness.py --prefix $OUT/rach2_d39/score --out $OUT/rach2_d39/smoothness.json >> $LOG 2>&1
$PY scripts/playback_smoothness.py --prefix $OUT/rach2_base/score --out $OUT/rach2_base/smoothness.json >> $LOG 2>&1
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $OUT/symphony.json > $OUT/symphony.log 2>&1
echo "$(date) E1 done" >> $LOG
IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/synth_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/pages_clean.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/synth_pages/meta.json --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/pages_photo.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/corpus_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/corpus_clean.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/corpus_pages/meta.json --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/corpus_photo.json >> $LOG 2>&1
echo "$(date) pages done" >> $LOG
$PY scripts/eval_real_score_instruments.py --page 1 --out $OUT/instruments.json >> $LOG 2>&1
$PY scripts/d39_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 12 $LOG
echo "$(date) D39_EVAL_DONE" >> $LOG
