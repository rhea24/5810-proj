#!/bin/bash
# Development reads for the bar repair: typed violin pages, by v8 and by the violin stack.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=3 OMR_READ_ALTS=1
PY=${PY:-python}
STACK="OMR_CROP_TALL=1 OMR_PAGE_TILT=1 OMR_PAGE_TRACK_EXTENT=1 OMR_KEY_SMOOTH=1 OMR_ACCIDENTAL_CARRY=1"
V12=runs/crnn_v12v_B/epoch_4.pt
$PY scripts/violin_eval.py read --tag d52_v8_mendel --pages-dir data/scores/mendelssohn64/pages --pages 1 2 4 6 7 9 11 12 13
$PY scripts/violin_eval.py read --tag d52_v8_tchaik --pages-dir data/scores/tchaik_vc35/pages --pages 52 61 70
env $STACK $PY scripts/violin_eval.py read --tag d52_stack_mendel --ckpt $V12 --pages-dir data/scores/mendelssohn64/pages --pages 1 6 12
env $STACK $PY scripts/violin_eval.py read --tag d52_stack_tchaik --ckpt $V12 --pages-dir data/scores/tchaik_vc35/pages --pages 52 61 70
echo D52_DEV_READS_DONE
