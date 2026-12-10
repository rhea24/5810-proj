#!/bin/bash
# Chord tones snapped to the printed heads (reader v9): chord pages, benchmarks, concerto piano pages.
#   bash scripts/run_d43_eval.sh
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONIOENCODING=utf-8
PY=${PY:-python}
OUT=output/eval_d43; LOG=runs/d43_eval.log
CK9=runs/crnn_v9/best.pt; TIE9=assets/recognizer/tie_rescoring_v9.json; CK8=runs/crnn_v8/best.pt; TIE8=assets/recognizer/tie_rescoring_v8.json
C1B=data/synth_chords_snap_test/meta.json; P=data/scores/rach2/pages
mkdir -p $OUT runs
free_gb() { powershell.exe -NoProfile -Command "[math]::Round((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory / 1MB, 2)" | tr -d '\r'; }
wait_mem() { local ok=0; while [ $ok -lt 4 ]; do if awk "BEGIN{exit !($(free_gb) >= 7)}"; then ok=$((ok+1)); else ok=0; fi; sleep 15; done; }
step() { local name=$1; shift; local a=0; while [ ! -f "$name" ] && [ $a -lt 6 ]; do a=$((a+1)); wait_mem; echo "$(date) $name (attempt $a)" >> $LOG; "$@" >> $LOG 2>&1; done; }
echo "$(date) D43 eval start ($(git log -1 --format=%h))" >> $LOG
# synthetic chord pages
step $OUT/c1b_v9.json env OMR_CHORD_SNAP=0 $PY scripts/eval_chords.py c1 --meta $C1B --ckpt $CK9 --tie-rescoring $TIE9 --device cpu --out $OUT/c1b_v9.json
step $OUT/c1b_v9_snap.json env OMR_CHORD_SNAP=1 $PY scripts/eval_chords.py c1 --meta $C1B --ckpt $CK9 --tie-rescoring $TIE9 --device cpu --out $OUT/c1b_v9_snap.json
step $OUT/c1b_v8.json env OMR_CHORD_SNAP=0 $PY scripts/eval_chords.py c1 --meta $C1B --ckpt $CK8 --tie-rescoring $TIE8 --device cpu --out $OUT/c1b_v8.json
# page and orchestral benchmarks
step $OUT/pages_clean_v9.json env OMR_CHORD_SNAP=0 $PY -m omr.eval.evaluate_pages --ckpt $CK9 --tie-rescoring $TIE9 --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --device cpu --out $OUT/pages_clean_v9.json
step $OUT/corpus_clean_v9.json env OMR_CHORD_SNAP=0 $PY -m omr.eval.evaluate_pages --ckpt $CK9 --tie-rescoring $TIE9 --meta data/corpus_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --device cpu --out $OUT/corpus_clean_v9.json
step $OUT/symphony_v9.json env OMR_CHORD_SNAP=0 $PY scripts/eval_symphony.py --ckpt $CK9 --tie-rescoring $TIE9 --measures 16 --save-example "" --device cpu --out $OUT/symphony_v9.json
step $OUT/pages_clean_snap.json env OMR_CHORD_SNAP=1 $PY -m omr.eval.evaluate_pages --ckpt $CK9 --tie-rescoring $TIE9 --meta data/synth_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --device cpu --out $OUT/pages_clean_snap.json
step $OUT/corpus_clean_snap.json env OMR_CHORD_SNAP=1 $PY -m omr.eval.evaluate_pages --ckpt $CK9 --tie-rescoring $TIE9 --meta data/corpus_pages/meta.json --n 80 --ignore-tokens keySignature-CM --seed 0 --device cpu --out $OUT/corpus_clean_snap.json
step $OUT/symphony_snap.json env OMR_CHORD_SNAP=1 $PY scripts/eval_symphony.py --ckpt $CK9 --tie-rescoring $TIE9 --measures 16 --save-example "" --device cpu --out $OUT/symphony_snap.json
# concerto piano pages
for r in "v8 $CK8 $TIE8 0" "v9 $CK9 $TIE9 0" "v9_snap $CK9 $TIE9 1"; do
  set -- $r
  for pg in 041 047 001; do
    mkdir -p $OUT/read_$1_p$pg
    step $OUT/read_$1_p$pg/score.json env OMR_CHORD_SNAP=$4 $PY -m omr.inference.full --image $P/p$pg.png --out $OUT/read_$1_p$pg/score --tempo 66 --condensed on --ckpt $2 --tie-rescoring $3 --device cpu
  done
done
echo "$(date) reads done; waiting for the frozen C2b truth (assets/benchmarks/rach2_piano_chords_d43.sha256)" >> $LOG
n=0
until [ -f assets/benchmarks/rach2_piano_chords_d43.sha256 ]; do
  n=$((n + 1)); [ $n -gt 360 ] && { echo "$(date) the C2b truth was not frozen within 12 h - D43_EVAL_FAILED" >> $LOG; exit 1; }
  sleep 120
done
echo "$(date) C2b truth frozen: $(cat assets/benchmarks/rach2_piano_chords_d43.sha256)" >> $LOG
for r in v8 v9 v9_snap; do
  $PY scripts/eval_chords.py c2 --truth assets/benchmarks/rach2_piano_chords_d43.json --run $OUT/read_${r}_p041/score.json:41 --run $OUT/read_${r}_p047/score.json:47 --verbose --out $OUT/c2b_$r.json >> $LOG 2>&1
  $PY scripts/eval_chords.py c2 --run $OUT/read_${r}_p001/score.json:1 --pages p001 --verbose --out $OUT/c2_p001_$r.json >> $LOG 2>&1
done
# the last step uses the v9 chain's results
until grep -q "V9_CHAIN_DONE" runs/v9_chain.log; do sleep 60; done
$PY scripts/d43_verdict.py --out $OUT/verdict.json >> $LOG 2>&1
tail -n 8 $LOG
echo "$(date) D43_EVAL_DONE" >> $LOG
