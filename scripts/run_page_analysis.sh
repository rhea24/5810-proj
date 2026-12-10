#!/bin/bash
# Page analysis only (no reader) on the synthetic and real-composition pages, clean and photo.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2
PY=${PY:-python}
for cfg in "data/synth_pages/meta.json 0.0 synth_clean" "data/synth_pages/meta.json 0.8 synth_photo" "data/corpus_pages/meta.json 0.0 corpus_clean" "data/corpus_pages/meta.json 0.8 corpus_photo"; do
  set -- $cfg
  $PY -m omr.eval.evaluate_pages --meta $1 --n 40 --photo $2 --analysis-only --out output/eval_page_analysis/$3.json > output/eval_page_analysis/$3.log 2>&1
done
echo "PAGE_ANALYSIS_DONE" > output/eval_page_analysis/DONE
