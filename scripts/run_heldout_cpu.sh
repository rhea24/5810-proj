#!/bin/bash
# Evaluate v1 and v2 on the held-out synthetic sets and the page sets, on the CPU.
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
export OMP_NUM_THREADS=4
PY=${PY:-python}; O=output/eval_heldout; mkdir -p $O; L=$O/recognizer.log
IGN="--ignore-tokens keySignature-CM"
until grep -q GEN_TEST_DONE output/gen_inc_test_cont.log 2>/dev/null; do sleep 30; done
echo "$(date) incipit test sets ready" >> $L
for V in v1 v2; do
  $PY -m omr.eval.evaluate_recognizer --ckpt runs/crnn_$V/best.pt --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 --workers 2 --device cpu $IGN --out $O/${V}_synth_incipits.json >> $L 2>&1
  $PY -m omr.eval.evaluate_recognizer --ckpt runs/crnn_$V/best.pt --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 --workers 2 --device cpu $IGN --out $O/${V}_synth_incipits_cont.json >> $L 2>&1
done
echo "$(date) INCIPITS_DONE" >> $L
for V in v1 v2; do
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_$V/best.pt --meta data/synth_pages/meta.json --n 80 --device cpu $IGN --out $O/${V}_pages_clean.json >> $L 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_$V/best.pt --meta data/synth_pages/meta.json --n 80 --photo 0.8 --device cpu $IGN --out $O/${V}_pages_photo.json >> $L 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_$V/best.pt --meta data/corpus_pages/meta.json --n 80 --device cpu $IGN --out $O/${V}_corpus_clean.json >> $L 2>&1
  $PY -m omr.eval.evaluate_pages --ckpt runs/crnn_$V/best.pt --meta data/corpus_pages/meta.json --n 80 --photo 0.8 --device cpu $IGN --out $O/${V}_corpus_photo.json >> $L 2>&1
done
echo "$(date) PAGES_DONE" >> $L
# beam search and language model on validation staves
B="--ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split val --limit 400 --bs 16 --workers 2 --device cpu"
$PY -m omr.eval.evaluate_recognizer $B --out $O/v1_val400_greedy.json >> $L 2>&1
$PY -m omr.eval.evaluate_recognizer $B --beam 8 --out $O/v1_val400_beam8.json >> $L 2>&1
$PY -m omr.eval.evaluate_recognizer $B --beam 8 --lm data/lm_semantic_v1.json --lm-weight 0.1 --len-bonus 0.1 --out $O/v1_val400_beam8_lm01.json >> $L 2>&1
$PY -m omr.eval.evaluate_recognizer $B --beam 8 --lm data/lm_semantic_v1.json --lm-weight 0.5 --len-bonus 0.3 --out $O/v1_val400_beam8_lm05.json >> $L 2>&1
echo "$(date) HELDOUT_CPU_DONE" >> $L
