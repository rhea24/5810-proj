#!/bin/bash
# Run the whole evaluation suite for one recognizer checkpoint.
#   bash scripts/eval_all.sh runs/crnn_v1/best.pt v1 [lm.json]
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
CKPT=$1; TAG=$2; LM=${3:-data/lm_semantic_v1.json}
OUT=output/eval_$TAG; mkdir -p $OUT
export OMP_NUM_THREADS=2
PY=${PY:-python}
echo "== PRIMUS test (clean)";            $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/primus_index.json --split test --bs 16 --out $OUT/primus_test.json
echo "== PRIMUS test 1000, beam8+LM";       $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/primus_index.json --split test --limit 1000 --beam 8 --lm $LM --lm-weight 0.1 --len-bonus 0.1 --out $OUT/primus_test_beam_lm.json
echo "== PRIMUS test, photo aug 0.6";     $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/primus_index.json --split test --aug 0.6 --normalize --bs 16 --out $OUT/primus_test_aug06.json
echo "== Camera-PrIMuS test (raw)";       $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/camera_primus_index.json --split test --bs 16 --out $OUT/camera_test.json
echo "== Camera-PrIMuS test (normalized)";$PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/camera_primus_index.json --split test --normalize --bs 16 --out $OUT/camera_test_norm.json
# C major has no key signature token in the synthetic ground truth, so that token is not scored
IGN="--ignore-tokens keySignature-CM"
echo "== Synthetic incipits, held-out";          $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/synth_incipits_test/index.json --split all --limit 3000 --bs 16 $IGN --out $OUT/synth_incipits.json
echo "== Synthetic incipits, continuation style, held-out"; $PY -m omr.eval.evaluate_recognizer --ckpt $CKPT --index data/synth_incipits_test_cont/index.json --split all --limit 1000 --bs 16 $IGN --out $OUT/synth_incipits_cont.json
echo "== Synthetic pages (clean)";        $PY -m omr.eval.evaluate_pages --ckpt $CKPT --meta data/synth_pages/meta.json --n 80 $IGN --out $OUT/pages_clean.json
echo "== Synthetic pages (photo 0.8)";    $PY -m omr.eval.evaluate_pages --ckpt $CKPT --meta data/synth_pages/meta.json --n 80 --photo 0.8 $IGN --out $OUT/pages_photo.json
echo "== Corpus pages (real music)";      $PY -m omr.eval.evaluate_pages --ckpt $CKPT --meta data/corpus_pages/meta.json --n 80 $IGN --out $OUT/corpus_clean.json
echo "== Corpus pages (photo 0.8)";       $PY -m omr.eval.evaluate_pages --ckpt $CKPT --meta data/corpus_pages/meta.json --n 80 --photo 0.8 $IGN --out $OUT/corpus_photo.json
echo "== Detector: synthetic pages (held-out, seed 11)"; $PY -m omr.eval.evaluate_detector --meta data/synth_pages_test/meta.json --n 40 --out $OUT/detector_synth.json
echo "== Detector: corpus pages";          $PY -m omr.eval.evaluate_detector --meta data/corpus_pages/meta.json --n 40 --out $OUT/detector_corpus.json
echo "== Detector: synthetic photo 0.4";   $PY -m omr.eval.evaluate_detector --meta data/synth_pages_test/meta.json --n 40 --photo 0.4 --normalize --out $OUT/detector_synth_photo04.json
echo "== Detector: synthetic photo 0.8";   $PY -m omr.eval.evaluate_detector --meta data/synth_pages_test/meta.json --n 40 --photo 0.8 --normalize --out $OUT/detector_synth_photo.json
echo "EVAL_DONE"
