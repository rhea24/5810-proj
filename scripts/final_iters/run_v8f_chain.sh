#!/bin/bash
# Train reader v8f (page crops in two more music fonts) and its control v8c, then benchmark both.
#     bash scripts/final_iters/run_v8f_chain.sh [v8f v8c]
cd "$(dirname "$0")/../.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
PY=${PY:-python}
T=output/final_iters/it7; mkdir -p $T
LOG=$T/chain.log
READERS=${@:-"v8f v8c"}
COMMON="--extra-all data/synth_incipits_v4/index.json --extra-all data/page_crops_v5/index.json"
CORPUS="--extra-all data/page_crops_corpus/index.json"
FONTS="--extra-all data/fonts/crops_Bravura/index.json --extra-all data/fonts/crops_Gootville/index.json"
FONTSETS="Leipzig=data/fonts/p2_Leipzig/meta_bench.json Bravura=data/fonts/p2_Bravura/meta_bench.json Gootville=data/fonts/p2_Gootville/meta_bench.json Leland=data/fonts/p2_Leland/meta_bench.json Petaluma=data/fonts/p2_Petaluma/meta_bench.json"
echo "$(date) chain start [$READERS]; GPU apps: $(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | tr '\n' ';')" >> $LOG
for R in $READERS; do
  RUN=runs/crnn_$R; mkdir -p $RUN $T/$R
  [ -f $RUN/best.pt ] && continue
  # the control gets about as many page-crop staves, all in Leipzig
  if [ $R = v8f ]; then EXTRA="$COMMON $CORPUS $CORPUS $FONTS $FONTS"; else EXTRA="$COMMON $CORPUS $CORPUS $CORPUS $CORPUS $CORPUS $CORPUS"; fi
  ARGS="--out $RUN --init runs/crnn_v8/best.pt --sem-vocab semantic_v2.json --index data/primus_index_graceorder_sub8k.json --limit-val 1500 $EXTRA --epochs 2 --bs 24 --lr 5e-5 --warmup 100 --aug 0.6 --agn-weight 0.3 --workers 2 --log-every 100 --save-every 500"
  echo "$(date) $R training: $ARGS" >> $LOG
  $PY -m omr.train.train_recognizer $ARGS > $RUN/train.log 2>&1; RC=$?
  for attempt in 1 2; do
    if [ $RC -ne 0 ] && [ -f $RUN/last.pt ]; then
      echo "$(date) $R training exit $RC - resuming (attempt $attempt)" >> $LOG
      $PY -m omr.train.train_recognizer $ARGS --resume $RUN/last.pt > $RUN/train_resume$attempt.log 2>&1; RC=$?
    fi
  done
  echo "$(date) $R training exit $RC: $(tail -1 $RUN/log.csv 2>/dev/null)" >> $LOG
done
echo "$(date) TRAINING_DONE" >> $LOG
for R in $READERS; do
  RUN=runs/crnn_$R; O=$T/$R
  [ -f $RUN/best.pt ] || { echo "$(date) $R: no checkpoint - FAILED" >> $LOG; continue; }
  CK=$RUN/best.pt; TIE=$O/tie.json
  $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split val --bs 16 --workers 2 --dump-tie-scores $O/val_ties.json --out $O/primus_val.json >> $LOG 2>&1
  $PY scripts/tune_tie_rescoring.py --tune $O/val_ties.json --out $TIE --report $O/tie_tuning_report.json >> $LOG 2>&1
  [ -f $TIE ] || { echo "$(date) $R: tie tuning failed - FAILED" >> $LOG; continue; }
  ( $PY -m omr.eval.evaluate_recognizer --ckpt $CK --split test --bs 16 --workers 2 --tie-rescoring $TIE --dump-preds $O/primus_test_preds.json --out $O/primus_test.json >> $O/s1.log 2>&1
    $PY scripts/eval_symphony.py --ckpt $CK --tie-rescoring $TIE --measures 16 --save-example "" --out $O/e1.json > $O/e1.log 2>&1
    $PY scripts/violin_eval.py read --tag final_$R --ckpt $CK --pages-dir data/scores/tchaik_vc35/pages --pages 52 61 70 > $O/violin.log 2>&1
    $PY scripts/violin_eval.py score --tag final_$R --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typing assets/benchmarks/tchaik35_t2_test_p052.json assets/benchmarks/tchaik35_t2_test_p061.json assets/benchmarks/tchaik35_t2_test_p070.json --out $O/violin_test.json >> $O/violin.log 2>&1 ) &
  ( CK=$CK TIE=$TIE DET="" MODES=clean N=100 bash scripts/final_iters/run_dumps.sh output/final_iters/fonts/$R "$FONTSETS" ) &
  ( CK=$CK TIE=$TIE DET="" MODES=clean N=80 bash scripts/final_iters/run_dumps.sh $O "pages=data/synth_pages/meta.json corpus=data/corpus_pages/meta.json" ) &
  wait
  echo "$(date) $R DONE" >> $LOG
done
echo "$(date) V8F_CHAIN_DONE" >> $LOG
