#!/bin/bash
# Read page sets with the pipeline and the mark detector, dumping every staff with its confidences.
#   bash scripts/final_iters/run_dumps.sh <out dir> "<name>=<meta> ..." [extra evaluate_pages args]
cd "$(dirname "$0")/../.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
T=$1; mkdir -p $T
CK=${CK:-runs/crnn_v8/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring_v8.json}
DET=${DET-runs/detect/runs/yolo_dyn_v2/weights/best.pt}
MODES=${MODES:-"clean photo"}
N=${N:-80}
LOG=$T/run.log
echo "$(date) start [$2] modes=[$MODES] n=$N det=$DET extra=[$3] env: $(env | grep '^OMR_' | tr '\n' ' ')" >> $LOG
for pair in $2; do
  name=${pair%%=*}; META=${pair#*=}
  for mode in $MODES; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    MK=""; [ -n "$DET" ] && MK="--marks $DET"
    $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $META --n $N $PH --ignore-tokens keySignature-CM --seed 0 \
        --out $T/${name}_${mode}.json --dump-staves $T/${name}_${mode}_staves.json --dump-conf --dump-extra $MK $3 >> $LOG 2>&1
  done
done
echo "$(date) DUMPS_DONE" >> $LOG
