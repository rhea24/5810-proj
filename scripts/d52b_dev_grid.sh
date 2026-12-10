#!/bin/bash
# Bar repair, joint step: grid over the triplet cost, with and without the split step.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
MS="--skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json assets/benchmarks/mendel64_t2_train.skeleton.json --typings output/violin_t2/typings/mendel_p0*.json"
T1="--skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typings assets/benchmarks/tchaik35_t2_test_p0*.json"
T2="--set tchaik35_test2 --pages 55 59 66 73 --skeleton assets/benchmarks/tchaik35_t2_test2.skeleton.json --typings assets/benchmarks/tchaik35_t2_test2_p0*.json"
mkdir -p output/bar_check/grid52b
run() {  # name, extra args
  $PY scripts/bar_repair_eval.py --tag d52_v8_mendel --set mendel64 --pages 1 2 4 6 7 9 11 12 13 $MS $2 --out output/bar_check/grid52b/v8_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_v8_tchaik --set tchaik35 --pages 52 61 70 $T1 $2 --out output/bar_check/grid52b/v8_tchaik_$1.json
  $PY scripts/bar_repair_eval.py --tag d52test_v8 $T2 $2 --out output/bar_check/grid52b/v8_tchaik2_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_mendel --set mendel64 --pages 1 6 12 $MS $2 --out output/bar_check/grid52b/stack_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_tchaik --set tchaik35 --pages 52 61 70 $T1 $2 --out output/bar_check/grid52b/stack_tchaik_$1.json
  $PY scripts/bar_repair_eval.py --tag d52test_stack $T2 $2 --out output/bar_check/grid52b/stack_tchaik2_$1.json
}
run base ""
run d52 "--repair"
for c in 0.5 1 2 3 4 6; do
  run joint_c$c "--repair --steps metre,joint --triplet-cost $c"
  run splitjoint_c$c "--repair --steps metre,split,joint --triplet-cost $c"
done
