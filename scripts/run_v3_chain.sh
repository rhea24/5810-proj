#!/bin/bash
# Wait for the v3 synthetic data, train v3, then evaluate and rerun the demos.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
until grep -q "GEN_EXIT=0" data/synth_incipits_v3/gen.log 2>/dev/null; do sleep 60; done
echo "$(date) v3 data ready -> training v3" >> runs/queue.log
bash scripts/run_train_v3.sh
export OMP_NUM_THREADS=2
PY=${PY:-python}
bash scripts/eval_all.sh runs/crnn_v3/best.pt v3 data/lm_semantic_v2.json > output/eval_v3.log 2>&1
echo "$(date) v3 eval finished" >> runs/queue.log
mkdir -p output/final_demo_v3
for v in "orchestra6_photo.jpg orch6_photo" "orchestra6_page.png orch6_page" "bach_bwv66_6_desk_photo.jpg bach_photo" "bach_bwv66_6_page.png bach_page" "synthetic_trio_photo.jpg trio_photo"; do
  set -- $v
  $PY -m omr.inference.full --image assets/examples/$1 --out output/final_demo_v3/$2 --ckpt runs/crnn_v3/best.pt --detector runs/yolo_dyn_v1/weights/best.pt --lm data/lm_semantic_v2.json --humanize 0.3 > output/final_demo_v3/$2.log 2>&1
done
$PY -m omr.inference.full --image assets/examples/duo_page1.png assets/examples/duo_page2.png --out output/final_demo_v3/duo --ckpt runs/crnn_v3/best.pt --detector runs/yolo_dyn_v1/weights/best.pt --lm data/lm_semantic_v2.json > output/final_demo_v3/duo.log 2>&1
PYTHONIOENCODING=utf-8 $PY scripts/summarize_results.py output/eval_v1 output/eval_v2 output/eval_v3 > output/eval_summary.md 2>&1
echo "$(date) v3 chain finished" >> runs/queue.log
echo "AFTER_V3_DONE" >> output/eval_v3.log
