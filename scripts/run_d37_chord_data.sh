#!/usr/bin/env bash
# Chord training data: corpus renders, synthetic chord pages, page crops; benchmark pieces are left out.
#   bash scripts/run_d37_chord_data.sh precheck|corpus|synth|crops
set -e
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
EXCL="--exclude-meta data/corpus_pages/meta.json --exclude-keys assets/benchmarks/c1_real_keys.txt"
OUT=data/corpus_chords_v9
case "${1:-all}" in
  precheck)
    $PY scripts/d37_precheck.py --out output/d37 --n 50 --seed 700
    ;;
  corpus)
    rm -rf $OUT
    # block chords on one staff
    $PY scripts/render_corpus.py --out $OUT --chords --composers monteverdi --n 40 --max-windows 1 --pages-per-window 2 --min-chords 20 --seed 9 $EXCL
    $PY scripts/render_corpus.py --out $OUT --chords --composers bach --n 30 --max-windows 1 --pages-per-window 2 --min-chords 20 --seed 9 --append $EXCL
    # string quartets: double stops
    $PY scripts/render_corpus.py --out $OUT --chords --composers beethoven --n 8 --max-windows 2 --pages-per-window 1 --min-chords 10 --seed 9 --append $EXCL
    $PY scripts/render_corpus.py --out $OUT --chords --composers schumann_robert,mozart --n 4 --max-windows 2 --pages-per-window 1 --min-chords 8 --seed 9 --append $EXCL
    # keyboard, and songs with piano
    $PY scripts/render_corpus.py --out $OUT --chords --composers weber --n 1 --max-windows 4 --pages-per-window 2 --min-chords 8 --seed 9 --append $EXCL
    $PY scripts/render_corpus.py --out $OUT --chords --composers schumann_clara,cpebach,schubert,liliuokalani,beach --n 4 --max-windows 2 --pages-per-window 2 --min-chords 8 --seed 9 --append $EXCL
    ;;
  synth)
    $PY scripts/gen_synthetic.py pages --out data/synth_chords_v9 --n 600 --seed 5 --workers 6 --p-chord 0.35 --grand-staff-frac 0.6
    ;;
  crops)
    $PY scripts/make_page_crops.py --meta data/synth_chords_v9/meta.json --start 0 --out-dir data/page_crops_chords_v9
    $PY scripts/make_page_crops.py --meta $OUT/meta.json --start 0 --out-dir data/page_crops_chords_v9_corpus
    $PY scripts/d37_data_report.py --out output/d37/data_report.json
    ;;
  *)
    echo "usage: $0 precheck|corpus|synth|crops"; exit 1 ;;
esac
