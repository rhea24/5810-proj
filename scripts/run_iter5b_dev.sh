#!/bin/bash
# Clef check, development runs: synthetic pages and mixed-instrument sheets, the check recording only.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
LOG=runs/iter5b_dev.log
D=output/eval_iter5b/dev; mkdir -p $D
CK=runs/crnn_v5/best.pt; TIE=assets/recognizer/tie_rescoring_v5.json
IGN="--ignore-tokens keySignature-CM"
export OMR_CLEF_CHECK=1 OMR_CLEF_RECORD=1
echo "$(date) dev start" >> $LOG
M=data/synth_pages_clefdev/meta.json
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $M --n 200 $IGN --seed 0 --out $D/p1dev_clean.json --dump-staves $D/p1dev_clean_staves.json >> $LOG 2>&1
$PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $M --n 200 --photo 0.8 $IGN --seed 0 --out $D/p1dev_photo.json --dump-staves $D/p1dev_photo_staves.json >> $LOG 2>&1
echo "$(date) dev pages done" >> $LOG
$PY scripts/eval_mixed_sheets.py --seed 51 --n 24 --configs full --out $D/m1dev_record.json >> $LOG 2>&1
echo "$(date) ITER5B_DEV_DONE" >> $LOG
