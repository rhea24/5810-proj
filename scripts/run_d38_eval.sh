#!/bin/bash
# Braces in the condensed-score alignment: the concerto re-read, then the other benchmarks.
#   bash scripts/run_d38_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
CK=${CK:-runs/crnn_v8/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v8.json}
OUT=output/eval_d38; LOG=runs/d38_eval.log
mkdir -p $OUT/rach2 runs
echo "$(date) D38 eval start: reader $CK, ties $TIE" >> $LOG
P=data/scores/rach2/pages
$PY -m omr.inference.full --image $P/p001.png $P/p002.png $P/p003.png $P/p004.png $P/p005.png $P/p006.png $P/p007.png $P/p008.png \
    --out $OUT/rach2/score --tempo 66 --condensed on --ckpt $CK --tie-rescoring $TIE > $OUT/rach2/read.log 2>&1
echo "$(date) read done" >> $LOG
$PY scripts/eval_real_score_assignments.py --score $OUT/rach2/score.json --out $OUT/assign_after.json >> $LOG 2>&1
$PY scripts/eval_real_score_assignments.py --score output/rach2/v8_d36b_p1_8/score.json --out $OUT/assign_base.json >> $LOG 2>&1
$PY scripts/playback_smoothness.py --prefix $OUT/rach2/score --out $OUT/rach2/smoothness_after.json >> $LOG 2>&1
$PY scripts/playback_smoothness.py --prefix output/rach2/v8_d36b_p1_8/score --out $OUT/smoothness_base.json >> $LOG 2>&1
$PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $OUT/symphony.json > $OUT/symphony.log 2>&1
echo "$(date) E1 done" >> $LOG
IGN="--ignore-tokens keySignature-CM"
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/synth_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/pages_clean.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/synth_pages/meta.json --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/pages_photo.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/corpus_pages/meta.json --n 80 $IGN --seed 0 --out $OUT/corpus_clean.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta data/corpus_pages/meta.json --n 80 --photo 0.8 $IGN --seed 0 --out $OUT/corpus_photo.json >> $LOG 2>&1
echo "$(date) pages done" >> $LOG
$PY scripts/eval_real_score_pages.py --pages 1-8 --out $OUT/real_score_pages.json >> $LOG 2>&1
$PY scripts/d38_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 12 $LOG
echo "$(date) D38_EVAL_DONE" >> $LOG
