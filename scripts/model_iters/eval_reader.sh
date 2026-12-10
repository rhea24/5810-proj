#!/bin/bash
# One reader through every benchmark, without the mark detector; three streams, as reading is CPU-bound.
#     bash scripts/model_iters/eval_reader.sh <name> <checkpoint> [tie thresholds json]
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMR_PAGE_TRACK_EXTENT=late
PY=${PY:-python}
R=$1; CK=$2; O=output/model_iters/readers/$R; mkdir -p $O
TIE=${3:-$O/tie.json}
if [ ! -f $TIE ]; then
  $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 12 --workers 2 --dump-tie-scores $O/val_ties.json --out $O/primus_val.json > $O/val.log 2>&1
  $PY scripts/tune_tie_rescoring.py --tune $O/val_ties.json --out $TIE --report $O/tie_tuning_report.json >> $O/val.log 2>&1
fi
[ -f $TIE ] || { echo "$R: no tie thresholds - FAILED" >> $O/val.log; exit 1; }
( [ -f $O/primus_test.json ] || $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 12 --workers 2 --tie-rescoring $TIE --dump-preds $O/primus_test_preds.json --out $O/primus_test.json > $O/s1.log 2>&1
  [ -f $O/e1.json ] || $PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $O/e1.json > $O/e1.log 2>&1 ) &
( [ -f $O/violin_test.json ] || { $PY scripts/violin_eval.py read --tag mi_$R --ckpt $CK --tie $TIE --pages-dir data/scores/tchaik_vc35/pages --pages 52 61 70 > $O/violin.log 2>&1
  $PY scripts/violin_eval.py score --tag mi_$R --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typing assets/benchmarks/tchaik35_t2_test_p052.json assets/benchmarks/tchaik35_t2_test_p061.json assets/benchmarks/tchaik35_t2_test_p070.json --out $O/violin_test.json >> $O/violin.log 2>&1; }
  [ -f $O/pages_clean.json ] || CK=$CK TIE=$TIE DET="" MODES=clean N=80 bash scripts/final_iters/run_dumps.sh $O "pages=data/synth_pages/meta.json" ) &
( [ -f $O/p2c_clean.json ] || CK=$CK TIE=$TIE DET="" MODES=clean N=100 bash scripts/final_iters/run_dumps.sh $O "p2c=data/fonts/p2_Leipzig/meta_bench.json" ) &
wait
echo "$(date) $R DONE" >> $O/val.log
