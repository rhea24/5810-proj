#!/bin/bash
# Bar repair: grid over its steps and settings on the development reads (scripts/run_d52_dev_reads.sh).
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
MS="--skeleton assets/benchmarks/mendel64_t2_dev.skeleton.json assets/benchmarks/mendel64_t2_train.skeleton.json --typings output/violin_t2/typings/mendel_p0*.json"
TS="--skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json --typings assets/benchmarks/tchaik35_t2_test_p0*.json"
run() {  # name, extra args
  $PY scripts/bar_repair_eval.py --tag d52_v8_mendel --set mendel64 --pages 1 2 4 6 7 9 11 12 13 $MS $2 --out output/bar_check/grid/v8_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_v8_tchaik --set tchaik35 --pages 52 61 70 $TS $2 --out output/bar_check/grid/v8_tchaik_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_mendel --set mendel64 --pages 1 6 12 $MS $2 --out output/bar_check/grid/stack_mendel_$1.json
  $PY scripts/bar_repair_eval.py --tag d52_stack_tchaik --set tchaik35 --pages 52 61 70 $TS $2 --out output/bar_check/grid/stack_tchaik_$1.json
}
mkdir -p output/bar_check/grid
for cfg in "none|" "metre|--repair --steps metre" "split|--repair --steps metre,split" "tuplets|--repair --steps metre,tuplets" \
           "values|--repair --steps metre,values" "all|--repair" "all_nosplit|--repair --steps metre,tuplets,values" \
           "tau2|--repair --tau 2" "tau6|--repair --tau 6" "tau8|--repair --tau 8" "tau12|--repair --tau 12" \
           "mc1|--repair --max-changes 1" "mc6_tau8|--repair --max-changes 6 --tau 8"; do
  run "${cfg%%|*}" "${cfg#*|}"
done 2>&1 | grep -v Warning
