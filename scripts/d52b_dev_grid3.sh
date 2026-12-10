#!/bin/bash
# Bar repair, third grid: value budget per bar (tau) against the most values one bar may change.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
MS="--skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json assets/benchmarks/mendel64_t2_train.skeleton.json --typings output/violin_t2/typings/mendel_p0*.json"
T1="--skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typings assets/benchmarks/tchaik35_t2_test_p0*.json"
T2="--set tchaik35_test2 --pages 55 59 66 73 --skeleton assets/benchmarks/tchaik35_t2_test2.skeleton.json --typings assets/benchmarks/tchaik35_t2_test2_p0*.json"
run() {
  $PY scripts/bar_repair_eval.py --tag d52_v8_mendel --set mendel64 --pages 1 2 4 6 7 9 11 12 13 $MS $2 --out output/bar_check/grid52b/v8_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_v8_tchaik --set tchaik35 --pages 52 61 70 $T1 $2 --out output/bar_check/grid52b/v8_tchaik_$1.json
  $PY scripts/bar_repair_eval.py --tag d52test_v8 $T2 $2 --out output/bar_check/grid52b/v8_tchaik2_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_mendel --set mendel64 --pages 1 6 12 $MS $2 --out output/bar_check/grid52b/stack_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_tchaik --set tchaik35 --pages 52 61 70 $T1 $2 --out output/bar_check/grid52b/stack_tchaik_$1.json
  $PY scripts/bar_repair_eval.py --tag d52test_stack $T2 $2 --out output/bar_check/grid52b/stack_tchaik2_$1.json
}
for t in 1 2 3 4; do for mc in 1 2 3; do
  run joint_c1_t${t}_mc$mc "--repair --steps metre,joint --triplet-cost 1 --tau $t --max-changes $mc"
done; done
