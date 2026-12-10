#!/bin/bash
# One benchmark round of the default system: synthetic pages, real-composition pages and orchestral scores.
#     bash scripts/run_final_bench.sh <out dir> [sets: "pages corpus p2c e1" by default]
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
T=$1; mkdir -p $T
SETS=${2:-"pages corpus p2c e1"}
MODES=${MODES:-"clean photo"}
CK=${CK:-runs/reader/best.pt}; TIE=${TIE:-assets/recognizer/tie_rescoring.json}
DET=${DET-runs/detect/runs/yolo_dyn_v2/weights/best.pt}
LOG=$T/run.log
echo "$(date) start sets=[$SETS] modes=[$MODES] ck=$CK det=$DET env: $(env | grep '^OMR_' | tr '\n' ' ')" >> $LOG
for s in $SETS; do
  N=80
  case $s in
    pages)  META=data/synth_pages/meta.json;;
    corpus) META=data/corpus_pages/meta.json;;
    p2c)    META=data/fonts/p2_Leipzig/meta_bench.json; N=100;;
    e1) $PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $T/e1.json > $T/e1.log 2>&1; continue;;
  esac
  for mode in $MODES; do
    PH=""; [ $mode = photo ] && PH="--photo 0.8"
    MK=""; [ -n "$DET" ] && MK="--marks $DET"
    $PY -m omr.eval.evaluate_pages --ckpt $CK --tie-rescoring $TIE --meta $META --n $N $PH --ignore-tokens keySignature-CM --seed 0 \
        --out $T/${s}_${mode}.json --dump-staves $T/${s}_${mode}_staves.json --dump-conf --dump-extra $MK >> $LOG 2>&1
  done
done
echo "$(date) BENCH_DONE" >> $LOG
