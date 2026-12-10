# Development stages — Sheet Music → MIDI

**Note on terminology.** The "iterations" below are numbered by *component* (recognizer, detector, photos, …) because
the proposal planned the work that way. The record of *design iteration* — earlier decisions revisited, what worked and what did not,
result-driven changes and before/after measurements on a fixed benchmark suite — is `docs/ITERATIVE_DESIGN.md`, with the numbers in
`metrics/SCORECARD.md`; this file remains the reference for how each component works and how to reproduce it.

This document is the detailed record of what was built, in the order it was built, with the exact
data, models, algorithms, commands and measurements for each iteration. Numbers are copied from
`RESULTS.md` (which is updated automatically by the evaluation scripts); where a measurement is still
running it is marked *pending*.

Numbering used throughout the reports:

| iteration | deliverable | status |
|---|---|---|
| 0 | heuristic baseline (projection profiles, connected components) | done |
| **1** | **pitch & rhythm recognizer** (CRNN-CTC): notes, rests, dots, ties, clefs, key/time signatures and their changes, barlines incl. repeats | done: v1 0.686 % / v2 0.564 % / **v3 0.543 %** test SER |
| 2 | expressive-marking detector (dynamics, hairpins, articulations, ornaments, fermatas, tuplets, slurs/ties, pedal, bowing) | done |
| 3 | photo robustness: paper rectification, deskew/keystone, lighting normalisation, robust staff detection; recognizer v2 trained on Camera-PrIMuS + synthetic | done (v2 and v3 trained) |
| 4 | single sheet → MIDI (full music semantics) + MusicXML + audio | done |
| 5 | orchestra: systems/parts, instrument OCR + transposition, measure synchronisation, multi-page, multi-track MIDI | done |
| 6 | add-ons: language-model beam search, SoundFont audio, demo app with webcam, confidence overlays | done / in progress |
| 7 | AI musician + symphony mode: ensemble timeline (one clock), condensed full scores and movements, music-theory analysis, expressive performance (styles, plain language, learned personal style), arranging, interactive player | done — `docs/MUSIC_AI.md` |

The **iteration reports** (`docs/ITERATION_REPORTS.md`, the numbering the README and the course reports use) are numbered by
*loop*, not by component: report iteration 2 = the detector (component 2), 3 = pages, part sheets and sheet → MIDI
(components 3–5), 4 = the orchestra's clock (components 5 and 7), 5 = the recognizer revisited (component 1, decoding, ties,
the unit of success, the confidence model — its files keep the name `review_queue_v2`), 6 = the music layer (component 7), 7 = the loops still to run.

---

## Iteration 0 — heuristic baseline

`src/` + `main.py`. Otsu binarisation → staff lines from the horizontal projection → morphological staff removal →
connected components → geometric rules for noteheads/stems/flags → notehead y-position → pitch (treble assumed),
template-matched clef in "iteration 0b". No key/time signatures, accidentals, rests or beams.

Result on 1,000 PRIMUS incipits (`python main.py --iteration 0 batch --primus-dir data/primus --num-samples 1000`):
pitch accuracy 22.9 %, rhythm accuracy 25.2 %, note-level 8.8 %, symbol error rate 89.3 %. This is the reference
point every later iteration is compared with.

---

## Iteration 1 — pitch & rhythm recognizer (CRNN-CTC)

### What it reads
One staff at a time, into the PRIMUS *semantic* token language (1,781 symbols in PRIMUS, 2,286 with our extensions):

* `clef-G2`, `clef-F4`, `clef-C3` … (10 clefs);
* `keySignature-DM` … (all 15 major-key spellings; **a key change anywhere in the staff is a new token** —
  the pitches that follow are already written as sounding pitches, e.g. `note-F#4_quarter`, so the MIDI writer
  never has to re-apply a signature);
* `timeSignature-3/4`, `timeSignature-C`, `timeSignature-C/` … (39 meters; changes mid-staff are tokens too);
* `note-<pitch><accidental><octave>_<duration><dots>[_fermata]` with durations from quadruple-whole to 128th
  (`eighth.` = dotted, `eighth..` = double-dotted), `gracenote-…`, `rest-…`, `multirest-N`, `tie`;
* `barline`, and (added by us through synthetic data for v2) `barline-double`, `barline-final`,
  `barline-repeat-start`, `barline-repeat-end`, `barline-repeat-both`.

### Data
* **PRIMUS** (Calvo-Zaragoza & Rizo 2018): 87,678 rendered incipits, median 1,274 × 144 px, deterministic 80/10/10 split by
  incipit id (`data/primus_split.json`, seed 1234 → 70,142 / 8,768 / 8,768). The semantic *and* the agnostic
  encoding of every incipit are used (the agnostic one only as an auxiliary target).
* **Camera-PrIMuS**: the same incipits with simulated camera distortion (v2 training; train ids only, no leakage).
* **Synthetic incipits** (ours, `omr/data/synth.py`): 13,153 single-staff renders made with Verovio from random
  but well-formed music (any clef, key, meter; key/time/clef changes mid-staff; ties, dots, grace notes, fermatas,
  multi-rests; repeat/double/final barlines; dynamics, hairpins, articulations and slurs **drawn but not in the
  target**, so the recognizer learns to ignore them). Crops start at the staff like PRIMUS; staff spacing is
  randomised 15–24 px.

### Model (`omr/models/crnn.py`)
Input: grayscale staff image resized to height 128 (width free, ink = 1).
```
conv3×3(1→32)+BN+LeakyReLU ─ maxpool 2×2                      (H/2,  W/2)
[conv3×3(32→64)+BN+LReLU]×2 ─ maxpool 2×2                     (H/4,  W/4)
[conv3×3(64→128)+BN+LReLU]×2 ─ maxpool 2×1                    (H/8,  W/4)
[conv3×3(128→256)+BN+LReLU]×2 ─ maxpool 2×1                   (H/16, W/4)
column collapse (256×8 = 2048) → Linear 512 + LayerNorm + dropout
BiLSTM 256 ×2 (fp32, packed by true width so padding is never read)
→ CTC head over the semantic vocabulary   (primary)
→ CTC head over the agnostic vocabulary   (auxiliary, loss weight 0.3)
```
6.7 M parameters; one output frame per 4 input pixels (≈ 300 frames for a typical staff, ≥ 5× the token count).

### Training (`omr/train/train_recognizer.py`)
AdamW (lr 1e-3, wd 1e-4, betas 0.9/0.98), 500 warm-up iterations then cosine decay, batch 24 with width bucketing,
gradient clipping 5, mixed precision for the CNN, EMA of the weights (0.999) used for evaluation,
`PhotoAugment(0.3)` (slight rotation/perspective/blur/noise/lighting/ink thickness/imperfect cropping).
10 epochs ≈ 58 min each on the RTX 4060 laptop GPU. Engineering notes that mattered: `cudnn.benchmark` must be
off with variable widths; Windows DataLoader workers need single-threaded BLAS/OpenCV; validation runs with
small batches after freeing the cache and *after* saving the checkpoint.

### Extending the vocabulary (v2)
v2 adds 505 tokens (repeat/double/final barlines and rare pitch–duration combinations from the synthetic data).
The classifier rows of the v1 head are copied by token name; **new rows start with zero weights and a bias 20 below
the smallest trained bias**. This matters: a trained CTC head keeps every non-blank logit strongly negative
(≈ −9 on average, blank ≈ −1), so default-initialised rows (logit ≈ 0) would win every frame — the first
attempt produced 456 % SER before fine-tuning. With the fix the transferred model reproduces v1 exactly.

### v3 — closing the page-crop gap
Error analysis of v2 on page crops showed that the remaining errors are almost all caused by the *start* of
continuation staves (clef + key, no time signature, a measure number above the bar), a layout no training staff
ever had: 60 spurious time signatures and 26 clef confusions in 103 staves. v3 continues v2 for 3 epochs with a
new synthetic set in which half of the staves are rendered like continuation systems, the key token is omitted for
C major as in PRIMUS, and crops start 0.6 spacings after the staff edge (no system barline sliver).

Result (`output/eval_v3/`, every synthetic set held out): validation SER 0.530 / 0.519 / **0.514 %** over the three
epochs (v2: 0.536 %); test 0.543 % (v2: 0.564 %); continuation-style synthetic staves 10.1 % → **3.78 %** with the
spurious time signatures gone (793 → 0 in 1,000 staves); standard synthetic incipits 6.19 % → 3.49 %; page-level staff
SER synthetic 16.8 % → **11.9 %** and real music 12.2 % → **9.4 %** (clean), 11.6 % / 9.6 % on simulated photos. v3 is
the final recognizer (`runs/crnn_v3/best.pt`, vocabulary `semantic_v2`, LM `lm_semantic_v2`).

### Decoding
Greedy best-path CTC by default. Optional prefix beam search (`--beam 8`) with shallow fusion of a 3-gram token
language model (Witten-Bell smoothing, trained on the train split + synthetic incipits; validation perplexity 19.6 for the
v2 LM, 19.3 for the v1 LM)
and a length bonus — `omr/models/ngram.py`, `ctc_beam_search`.

### Results (validation split, 8,768 incipits, greedy, EMA weights)

| epoch | train loss | SER | SeqER | pitch acc. | rhythm acc. | note-level acc. |
|---|---|---|---|---|---|---|
| 0 | 3.33 | 10.12 % | 71.3 % | 87.9 % | 98.1 % | 86.8 % |
| 1 | 0.168 | **1.34 %** | 16.3 % | **98.7 %** | **99.6 %** | 98.5 % |
| 2 | 0.068 | **0.76 %** | 11.0 % | 99.4 % | 99.8 % | 99.3 % |
| 3 | 0.059 | **0.70 %** | 10.4 % | 99.4 % | 99.9 % | 99.3 % |
| 4–9 | *not run — the process crashed in epoch 4 when a second GPU process was started by mistake; epoch 3 is the final v1 checkpoint* | | | | | |

**Test split (8,768 unseen incipits), final v1 (epoch 3), greedy: SER 0.686 %, sequence error 10.2 %, pitch accuracy
99.43 %, rhythm accuracy 99.85 %, note-level accuracy 99.33 %. Final v2: SER 0.564 %, pitch 99.59 %, rhythm 99.88 %,
note-level 99.51 %; Camera-PrIMuS 1.27 % (v1: 14.5 %); photo-augmented 0.77 % (v1: 1.39 %). Final v3: SER 0.543 %,
pitch 99.61 %, rhythm 99.88 %, note-level 99.53 %; Camera-PrIMuS 1.21 %; photo-augmented 0.69 %; held-out synthetic
incipits 3.49 % (v2: 6.19 %), continuation-style staves 3.78 % (v2: 10.1 %).** Beam search with the 3-gram LM helps only marginally and only at a low
weight (first 400 validation staves: greedy 0.923 % → 0.878 % SER with beam 8 + LM weight 0.1; weight 0.5 hurts, 1.101 %;
`output/eval_heldout/v1_val400_*.json`), so greedy is the default; all other
v1 numbers (photo augmentation, Camera-PrIMuS, synthetic, pages) are in `RESULTS.md`.

For reference, the PRIMUS paper (Calvo-Zaragoza & Rizo, *Applied Sciences* 8(4):606, 2018) reports 0.8 % SER / 12.5 %
sequence error with the semantic encoding (1.0 % / 17.9 % agnostic) on its own partition of the same data; v1 after four
epochs is at 0.686 % and v2 at 0.564 % on our 80/10/10 split (same corpus, different partition, so indicative only).

### How to reproduce
```
python scripts/build_index.py
python scripts/gen_synthetic.py incipits --out data/synth_incipits --n 20000
bash scripts/run_train_v1.sh                      # or: powershell -File scripts/detach.ps1 -Script .../run_queue2.sh
python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split test
python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split test --beam 8 --lm data/lm_semantic_v1.json
```

---

## Iteration 2 — expressive-marking detector

### What it finds
48 classes (`omr/data/marking_classes.py`): dynamics as **words** (`dyn_p`, `dyn_pp`, `dyn_mf`, `dyn_sfz`, …),
crescendo/diminuendo hairpins, accent / staccato / tenuto / marcato / staccatissimo, fermata, trill / turn /
inverted turn / mordent / arpeggio / tremolo, repeat dots, segno, coda, tuplet numbers and brackets, ottava
brackets, caesura, slurs, ties, pedal down/up, up-/down-bow.

### Data
* **DeepScoresV2-dense**: 1,362 train / 352 test pages, cut into 1024-px tiles (192-px overlap). DeepScores labels
  dynamics letter by letter; adjacent letters are merged into words (`merge_dynamic_letters`).
* **Synthetic pages** (ours): 413 Verovio pages with exact boxes from Verovio's bounding-box output (word-level
  dynamics, hairpins, articulations resolved to their note, fermatas, slurs, ties).
* 16,349 training / 3,822 validation tiles at training time (the synthetic tiles were regenerated after the
  `PhotoAugment` geometry fix; the detector was trained before it, when ≈1,100 augmented synthetic training tiles had
  shifted boxes — validation tiles are unaugmented; a retrain is a known follow-up).

### Model and training
Ultralytics YOLO11s, 1024 px, 12 epochs, AdamW 2e-3 cosine; horizontal and vertical flips disabled (a mirrored
hairpin changes meaning), no hue/saturation jitter, mosaic 0.6. `python -m omr.train.train_detector`.

### Results
Validation mAP50 95.2 % (mAP50-95 87.8 %), precision 93.4 %, recall 94.2 %. Page-level (tiled inference + cross-tile
NMS, all pages held out from training): precision/recall 98.8 % / 98.2 % on synthetic pages (seed 11) and 98.6 % / 98.7 % on
real Bach/Monteverdi pages; under photometric degradation (blur, motion blur, shadows, paper texture, JPEG) 98.6 % / 98.2 %
(mild, synthetic), 99.0 % / 95.2 % (strong, synthetic) and 98.7 % / 98.7 % (strong, real music). Earlier numbers measured on
YOLO training pages were withdrawn (`RESULTS.md`, Verification section).
Weak classes: `tenuto` (thin dash, mAP50 0.72), `ottavaBracket` (33 validation instances, 0.55).

### Association with the music (`omr/inference/dynamics.py`)
Each detection is assigned to a staff by vertical zone (dynamics prefer the staff *above* them, i.e. they sit below
their staff), then to a token position using the x-position of each recognised token (from the CTC frame index):
dynamics → `dynamic-X` before the next note; hairpins → `cresc/dim-start … -end` around the spanned notes;
articulations and ornaments → attached to the nearest note; fermatas → `_fermata` suffix; tuplet numbers → the
`n` equal-duration notes centred on the digit get `tuplet-start-n … tuplet-end`; ottava brackets →
`ottava-start-8/-8 … ottava-end`; pedal marks → `pedal-down/up`; slurs → `slur-start … slur-end` (legato).

---

## Iteration 3 — reading photos

`omr/inference/page.py`, `omr/inference/recognize.py`:

1. **Paper detection**: when the photo shows a darker surround, the sheet's quadrilateral is found (Otsu mask →
   largest contour → 4 corners) and rectified with a homography (corner error ≈ 5 px on simulated desk photos).
2. **Lighting normalisation**: grayscale closing larger than any symbol estimates the paper, the image is divided
   by it, then percentile-stretched (shadows and gradients vanish; clean renders are unchanged).
3. **Deskew**: the rotation that maximises the peakiness of the row projection, coarse-to-fine 1° → 0.05°
   (mean absolute error 0.4–0.8° on simulated photos); **keystone** correction from the angle difference of the
   top and bottom staff lines.
4. **Staff detection**: a row is a staff-line candidate when its *long contiguous ink runs* cover ≥ 15 % of the
   page width (noteheads, lyrics and beams are short runs; short final systems still qualify); candidates are
   grouped into 5-line staves by searching each next line at the expected spacing with overlap-tolerant extents,
   allowing one broken/undetected line per staff. Content-aware crops exclude the system bracket (PRIMUS staves
   start at the clef) and include ledger lines and dynamics. **Binarisation** combines an adaptive threshold with a
   global one; on a sparse page (a part sheet with two staves and a lot of textured paper) Otsu's global threshold
   falls inside the paper texture and turned the paper into "ink" (bogus 3-px staves, deskew stuck at 0°), so the
   global threshold is now clamped to median − 6 MAD of the paper and the adaptive offset grows with the texture
   amplitude; staves narrower than 0.25 % of the page width are rejected. Two more robustness rules from the same
   investigation: the paper quadrilateral is only used for rectification when it is plausible (all corners inside the
   frame but at most one on the border, angles within 90° ± 25°; a lighting gradient otherwise yields a bogus "page" that
   cuts the music off), and short final systems whose blurred lines break into runs below the 15 % threshold are
   rescued by a second line-detection pass at 6 % that only accepts new staves with the page's staff spacing.
   **Shadows**: the paper estimate of the lighting normalisation is a grayscale closing, i.e. a max filter — bright
   specks of paper texture inside a shadow made it report white there, so a hard shadow across half the page survived
   the normalisation and was then binarised as ink (no staff found). The estimate is now computed on an area-averaged
   4× downscaled copy (noise suppressed) and resampled; a global threshold that would mark more than 12 % of the page
   is ignored in favour of the adaptive one. Found through piano pages under a simulated hard shadow (0 → 12 of 12
   staves).
5. **Recognizer v2** (done, best validation SER 0.536 % vs 0.695 % for v1): v1 fine-tuned on 118,314 staves per epoch — 70,142 PRIMUS + 35,071 Camera-PrIMuS
   (train ids only) + 13,101 synthetic incipits — with the extended 2,287-token vocabulary, `PhotoAugment(0.6)`,
   AdamW 4e-4 cosine over 6 epochs (≈ 43 min each), EMA; lossless head transfer from v1 (see iteration 1).

Measurements (80 synthetic + 80 real-music pages, `python -m omr.eval.evaluate_pages`, `output/eval_v2/`): staff recall 100 % / 97.9 %
clean, 81–90 % on simulated photos with precision ≥ 98 %; system-count accuracy 100 % / 96 % clean, 84–90 % photo;
skew error < 0.6° (after the binarisation, page-quad plausibility and short-staff rescue fixes of 2026-10-09,
`output/eval_page_analysis_v2/`: photo staff recall **96 % synthetic / 98 % real music**, system count 97.5 % / 100 %,
clean real-music recall 100 %). Camera-PrIMuS: 14.5 % SER with v1 → **1.27 % with v2**. Page-level staff SER: synthetic 47.5 % → 21.4 %,
real music 19.6 % → 16.3 % (clean), 27.7 % → 14.3 % (photo). With the current page pipeline (crops start 0.6 staff spaces
before the clef, C-major token ignored — the reference for v3): synthetic 43.5 % → 16.8 %, real music 17.2 % → 12.2 %
(clean), 22.4 % → 11.6 % (photo); v3: 11.9 % / 9.4 % clean, and with the final page pipeline 12.6 % / 8.3 % on photos
at 96.7 % / 90.7 % staff recall (part level 15.8 % / 12.9 %). Full tables in `RESULTS.md`.

---

## Iteration 4 — single sheet → MIDI

`omr/music/semantic.py` parses tokens into events; `omr/music/midi.py` renders them:

* durations with dots and double dots, ties (merged into one note), grace notes (steal ⅛ beat from the next note),
  fermatas (×1.8), multi-measure rests (N × current meter), tuplets (`tuplet-start-3` = ×⅔ … ratios for 2–9),
* repeats expanded (`barline-repeat-start/end/both`; an end-repeat with no start repeats from the beginning),
* key / clef / time signature changes anywhere,
* dynamics → velocity (ppppp … fffff, sfz, fp, …), hairpins → linear velocity ramps to the next dynamic,
  accents (+20 velocity), staccato (½ length), tenuto / slurs (full length), trills / mordents / turns / tremolos
  expanded into 32nd-note figures using the key's diatonic neighbour, ottava ±12/24, pedal → CC64,
* every part gets its own track, channel, General-MIDI program and transposition.

Also produced: MusicXML (`omr/music/musicxml.py`, via music21; opens in MuseScore), WAV preview
(`omr/music/audio.py`: SoundFont rendering with FluidR3_GM through `tinysoundfont` when available, otherwise a
built-in additive synth), a JSON report and an overlay image.

---

## Iteration 5 — orchestra

* **Systems and parts** (`group_systems`, `assign_parts`): adjacent staves joined by a left connector, by barlines
  running through the gap, or by tight spacing belong to one system; the k-th staff of every system is part k.
  Staves of a part are concatenated across systems and pages, dropping re-stated clefs/keys (`merge_part_tokens`).
* **Instruments** (`omr/inference/instruments.py`): Tesseract OCR of the label region left of each staff of the
  first systems; fuzzy matching against a multilingual table (Violin/Violino/Vln., Klarinette in B, Cor anglais, …)
  → General-MIDI program and the written→sounding transposition (Clarinet in Bb −2, in A −3, Horn in F −7, Alto Sax −9,
  Piccolo +12, Contrabass −12, …); "in X" keys are only trusted when plausible for that instrument (OCR misreads);
  fallback by clef; "Bass" next to Soprano/Alto/Tenor is the bass *voice*; prefix matches are weighted by how
  much of the OCR text they explain so "Violonceilo" is a cello, not a (French) violon. Measured: 6/6 labels on
  synthetic pages; on the 6-part desk photo 5/6 (the cello label was blurred) with correct transpositions.
* **Measure synchronisation** (`omr/music/sync.py`): parts are split into bars; a missed barline (a bar of twice the
  nominal length) is split with a tie across the cut, a spurious barline (two bars summing to one) is merged, bars
  are padded with rests or trimmed to the common length (pick-ups kept when the majority of parts agree). When the
  parts still disagree on the number of bars, every part is merged/split to the existing bar count closest to what
  its total duration implies, so one part with spurious barlines cannot inflate the whole ensemble. Guarantees
  that all tracks of the MIDI file stay aligned bar by bar.
* Output: one multi-track MIDI for the whole ensemble **and one MIDI stem per instrument**
  (`x_part1_Flute.mid`, …), plus MusicXML with named parts — `python -m omr.inference.full --image p1.jpg p2.jpg`.
  `--humanize 0.5` adds performance nuance (velocity/timing jitter, longer notes slightly louder, ritardando
  into the final bar). Example assets: `assets/examples/orchestra6_page.png` (flute, oboe, clarinet in Bb,
  horn in F, violin, cello; tempo mark) and its desk-photo version.
* **Part sheets instead of a score** (`OMRSystem.transcribe_parts`, CLI `--part` repeated per instrument, web-UI
  checkbox): an orchestra's music usually exists as the players' separate parts, not as a conductor score. In this
  layout every staff of a sheet belongs to one instrument (one staff per system, top to bottom, continued over the
  sheet's pages), the instrument is read from the staff label or — part sheets carry the name as a page header — from
  the header band above the first staff (`instrument_from_header`, tempo words skipped), and the parts are then
  assembled exactly as before (measure synchronisation, transpositions, one track + one stem each). The synthetic
  generator renders such sheets (`render_part_sheets`: MEI `pgHead` with the part name, no bracket, no label) so the
  mode can be measured; `scripts/eval_part_sheets.py` renders multi-part pieces as part sheets, clean and as
  simulated photos, transcribes them and scores every part against its ground truth, the instrument against the
  rendered program and the bar count against the score. Example: `assets/examples/quartet_parts/` (alto voice,
  flute, trombone, violin; clean and photo), output `output/final_demo_v3/quartet_parts*`: all four instruments read
  from the headers, 10 bars synchronised with no repairs. The measurement
  uncovered three defects, all fixed: the synthetic generator drew a multi-measure rest in one part of a score while
  the other parts had a single bar there (multirests are now drawn in single-staff pieces only, as in PRIMUS); OCR of
  the empty margin left of a staff on a degraded photo produced short fuzzy matches such as "Alto", so part sheets are
  now read header-first; and sparse part-sheet photos broke the page analysis (iteration 3: binarisation, page-quad
  plausibility, short-staff rescue).
* **Grand staff (piano, harp, organ)** — most sheet music people photograph is piano music, where two staves joined
  by a curly brace are *one* instrument. `detect_braces` (`omr/inference/page.py`) looks in the band just left of each
  adjacent staff pair of a system for a tall stroke whose left edge wanders (the tip in the middle, the hooks at the
  ends — a bracket is straight, a system barline is thin; broken strokes on photos are merged first). A braced pair
  becomes one instrument group: the label is OCR'd once across both staves (default piano), both parts share the
  General-MIDI program and the MIDI channel, the MIDI stems contain one file for the whole instrument with two
  tracks ("Piano (upper staff)" / "Piano (lower staff)"), and the MusicXML carries a real grand staff (music21
  `PartStaff` + `StaffGroup`, one part with two staves and a brace). A piano *part sheet* in the part-sheet mode is
  recognised the same way (two streams per sheet). When the brace itself is lost on a photo, a page whose every
  system is exactly a treble + bass pair with no instrument label read is still treated as a piano. The synthetic
  generator renders braced pieces (`random_piece(grand_staff=True)`: MEI `staffGrp symbol="brace"` with one label),
  `scripts/eval_grand_staff.py` measures brace detection, instrument grouping and per-part recognition on clean pages
  and simulated photos; example `assets/examples/piano/`, output `output/final_demo_v3/piano*`. The recognizer is
  still monophonic per staff, so chords inside one staff are not read — two-voice piano music (inventions, chorale
  settings, beginner pieces) is the target.

---

## Iteration 6 — add-ons

* **Language-model beam search** (iteration 1): 3-gram shallow fusion, `--beam 8 --lm data/lm_semantic_v1.json`.
* **Real-instrument audio**: the multi-track MIDI is rendered with the FluidR3 General-MIDI SoundFont through
  `tinysoundfont` (`omr/music/audio.py::render_midi_soundfont`, ~0.1× real time); the built-in additive synth
  remains as a dependency-free fallback.
* **Tempo from the page** (`omr/inference/tempo.py`): OCR of the region above the first staff; tempo words
  (Allegro = 132, Andante = 84, … incl. German/French terms) and metronome marks (`♩ = 96`, `q. = 60`, `M.M. 72`)
  set the MIDI tempo; otherwise the user's default applies. Synthetic pages now carry such marks for testing:
  36/40 freshly rendered pages read correctly (tempo words 18/18, metronome marks 18/22; 35/40 after photometric
  degradation; `scripts/check_tempo_ocr.py`, `output/addons/tempo_ocr_v2.json`). Text-sized connected components are
  isolated before OCR; a quarter-note glyph misread as "e" no longer halves the tempo (the letter is trusted only when
  the converted value is a sane tempo); a digits-only OCR pass backs up the text pass; words are matched
  fuzzily; a lone 40–240 number next to an unreadable note glyph counts as a metronome mark).
* **"What the system read"**: the recognised score is re-engraved with Verovio (`omr/music/render.py`, via
  MusicXML) and shown next to the input; it makes recognition errors visible at a glance and is used for the
  error analysis in the reports (bars are padded with standard rests so odd lengths never break the export).
* **Measure synchronisation report** (iteration 5) and **instrument/transposition report** in the JSON summary.
* **Transposition from key signatures** (`infer_transpositions_from_keys`): when a label is unreadable, a part whose
  key signature sits +2 / +3 / +1 fifths above the ensemble's concert key is treated as a B♭ / A / F instrument and
  transposed accordingly (−2 / −3 / −7 semitones); reported in the JSON `notes`.
* **Confidence overlay**: every recognised token gets a tick under its staff coloured by CTC confidence
  (green/orange/red) and low-confidence tokens are labelled, so the doubtful bars stand out first.
* **Demo** (`python -m omr.app.demo`): upload or webcam capture, overlay, re-engraving, MIDI/MusicXML downloads,
  audio preview, note table, JSON; CTC beam width and tempo controls.


---

## Iteration 7 — the AI musician and symphony mode

Full description, methods and measurements: **`docs/MUSIC_AI.md`**. In short:

* **One clock for the ensemble** (`omr/music/timeline.py`): parts rendered in score time, one shared tempo map (fermatas
  are held by everyone, rubato never pulls parts apart), conductor-track MIDI with time/key signatures and markers,
  channel allocation for > 15 instruments, orchestral seating pan and section balance, stems and minus-one practice
  tracks cut from the same performance.
* **Symphony mode** (`omr/inference/symphony.py`): condensed full scores (hidden staves, abbreviated labels) aligned to the
  instrument roster by a monotonic DP over OCR'd abbreviations, clefs, key signatures and register; bars synchronised
  system by system; tempo changes above every system; several movements joined. Held-out seed 61, 268 staves: staff →
  instrument 56.0 % → **99.6 %**, bar-level pitch F1 0.28 → **0.69**, parts ending on time 0/48 → **36/48**
  (`output/addons/symphony*.json`).
* **Analysis** (`omr/music/analysis.py`): key + modulations (Albrecht–Shanahan profiles, HMM), Roman numerals (Viterbi
  chord labelling, applied chords), cadences, phrases (LBDM + DP), melody tracking across instruments, tension, motifs,
  range checks. Held-out Bach chorales (expert RomanText annotations): key 100 %, root 85.2 %, Roman numeral 62.0 %,
  phrase F1 0.65 (`output/addons/harmony_test.json`).
* **AI performer** (`omr/music/performance.py`): Director-Musices-style rules on the analysis, 11 styles, plain-language
  direction, and **learning a player's style from their MIDI** by alignment + non-negative least squares (re-performance
  onset error 32 ms vs. 1,193 ms for the default; `output/addons/music_ai.json`).
* **AI arranger** (`omr/music/arrange.py`): embellishment in 5 styles (rhythm and key preserved 100 %), harmonisation
  (4-part chorale with 0 parallel fifths/octaves on 20 held-out chorales, strings, piano patterns, jazz trio), piano
  reduction, transposition for another instrument.
* **Interactive player** (`omr/music/player.py`) and the **studio** (`omr/music/studio.py`, also for MusicXML / MIDI / corpus
  scores); CLI flags in `omr.inference.full`, an "AI musician" panel in the web demo.
* Fixes that affect every output: spelled MusicXML (no spurious naturals, chords, pick-up bars), barline-consensus bar
  synchronisation, per-system synchronisation for all multi-system scores, numbering of duplicate instruments.

Reproduce: `python -m pytest tests/test_music_ai.py -q`, `python scripts/eval_symphony.py --n 4 --measures 16`,
`python scripts/eval_harmony.py --split test`, `python scripts/eval_music_ai.py`, `bash scripts/run_ai_demos.sh`.

## 2026-10-28 additions (design iterations D17–D19 and two bare features — see `docs/ITERATIVE_DESIGN.md`)

* **Detector (D17).** `MarkingDetector` stitches the pieces of elongated markings (hairpins, slurs, ties, brackets) cut by
  tile borders (`_stitch`; `stitch=False` reproduces the old behaviour), takes a per-class threshold table
  (`class_conf`, tuned on development pages with `scripts/tune_detector_thresholds.py`, shipped as
  `assets/detector/class_conf.json`), and the default weights are v2 (`runs/detect/runs/yolo_dyn_v2/weights/best.pt`).
  `evaluate_detector` gained `--start`, `--dump`, `--class-conf`, `--ignore-classes`, `--no-stitch`.
* **Tie rescoring (D18).** `omr/inference/postprocess.py: rescore_ties` — a context-dependent threshold for the `tie` token
  using the per-gap tie probability that `ctc_greedy_decode_with_conf(..., gap_token)` reports; thresholds tuned on PRIMUS
  validation (`scripts/tune_tie_rescoring.py` → `assets/recognizer/tie_rescoring_v3.json`); on by default in
  `StaffRecognizer` / `OMRSystem` (`--no-tie-rescoring`), in `evaluate_recognizer` / `evaluate_pages` via `--tie-rescoring`.
  The evaluator can also dump predictions (`--dump-preds`) and tie scores (`--dump-tie-scores`) for offline analysis.
* **Metre and bars from evidence (D19).** `omr/inference/symphony.py`: `decide_meter` (read tokens, carried-over metre and bar
  lengths weighed), `system_bar_count_image` (barlines aligned across the system in the page image; `system_bar_count` on
  tokens as fallback), `_insert_meter` (every part's stream carries the metre in force); `synchronize_parts(..., bar_hint)`.
  The transcription report lists every metre decision (`symphony["meter_decisions"]`).
* **Confidence model (bare).** Every `OMRSystem.export` writes `<prefix>_review.json` (`review_queue`, threshold
  `REVIEW_MIN_CONF` = 0.587 from validation); baseline measured by `scripts/eval_confidence.py`.
* **Recognizer v4 and the metre tie-break (D23–D24, 2026-11-01).** v3 fine-tuned on `data/synth_incipits_v4` (4,962 grace-dense
  incipits) by `scripts/run_v4_chain.sh`, judged by `scripts/v4_verdict.py` under a rule written before the run; the E1 guard
  (`scripts/eval_symphony.py`) failed on the 5/4 piece and `scripts/diag_e1_piece.py` traced it to a tie in `decide_meter`, now
  broken by the bar lengths. `runs/crnn_v4/best.pt` was the default reader until D25 (the `--ckpt` defaults of `omr.inference.full`, `omr.eval.evaluate_pages`, `omr.app.demo` and the evaluation scripts) with `assets/recognizer/tie_rescoring_v4.json` (the same thresholds as v3`s).
  The design record reports the size of the effect — two grace-note substitutions on S1, 12–16 % of SER on S3/S4.
* **Recognizer v5 — the page staves (D25, 2026-11-01).** The error analysis of the page staves (a flagged eighth read as a quarter
  of the same pitch: 845 of P1's 1,570 note errors, 326 of P2's 1,596) pointed at the training data, not the model: the reader had
  never seen a staff as the page pipeline cuts it. `scripts/make_page_crops.py` cuts 3,038 staves from synthetic pages outside P1 with
  the page pipeline itself (`data/page_crops_v5`); `scripts/run_v5_chain.sh` fine-tunes v4 on them (three times per epoch) and scores
  every benchmark; `scripts/v5_verdict.py` applies the rule written first (P1 −20 %, P2 −0.3 pt, S1 final-barline-aside +0.02 pt at
  most, E1 48 of 48). P1 11.0 → 3.7 %, P2 9.1 → 5.3 %, E1 bar-level pitch F1 0.864 → 0.951, S1 0.529 → 0.521 %; adopted.
  `runs/crnn_v5/best.pt` was the default reader from D25 to D30 with `assets/recognizer/tie_rescoring_v5.json` (thresholds unchanged). Queued for the
  next loop: `data/page_crops_v6` (4,973 crops from 544 freshly rendered pages) and `scripts/run_v6_chain.sh`.
* **Listening-study kit (bare).** `scripts/listening_study.py make | analyse` — blind A/B pairs from held-out chorales,
  rating sheet, protocol, sign test. No participants yet.

## 2026-10-29 addition (design iteration D20 — the musician's unit of success)

* `omr/eval/metrics.py: error_kinds / staff_level_summary` — per staff: exact, or an *audible* error (pitch: wrong pitch,
  clef, key signature; rhythm: wrong duration, missing / extra note or rest), *tie only*, *notation only* (barline, time
  signature). `evaluate_recognizer` prints it and archives it as `staff_level` in every `--out` artifact; every
  recognizer version was re-run on S1/S2 (`output/postproc/v*_test.json`, group `staff_level` of `collect_metrics`).
* `scripts/staff_level_metrics.py` — the same split from the D18 dumps (S3/S4, with and without tie rescoring) and
  what the confidence model catches of the audible vs inaudible errors (74.8 % vs 15.5 % at a 10 % load).
* Scorecard: table "staves that play back right"; design record §2 (the reasoning) and D20; report layers 1C′ (the
  report paragraph).

## 2026-10-30 addition (design iterations D21 and D22; `omr/data` now tracked)

* **D21 — confidence model v2.** The bare confidence model (lowest confidence of any token) was revisited with the musician's unit as
  the label: fourteen per-staff signals from tokens + confidences, five methods compared under one validation-only protocol,
  the verdict rule written before the test split was read. A logistic model is adopted and shipped as the default
  (`assets/recognizer/review_queue_v2.json`; `omr/inference/postprocess.py: review_features / review_score / review_queue`;
  `scripts/review_queue_v2.py`). S1 test, 10 % load: audibly wrong staves caught 74.8 → **89.1 %**, inaudible flags
  15.5 → 5.3 %, audible errors escaping the flags 11.1 → 4.8 per 1,000 staves. Every export's `_review.json` names its signal.
* **D22 — the photo benchmark was not reproducible.** `evaluate_pages.py` never seeded Python's global `random`, which the
  photo augmentation draws from: three identical runs of one A1 cell gave 92.7 / 98.4 / 97.6 % recall. Fixed (`--seed` now
  seeds both generators); A1 photo cells re-measured over seeds 0–4 for the final pipeline (99.5 % [98.1–100.0] synthetic,
  98.1 % [95.2–100.0] real music) and for the 10-09 10:10 state from a git worktree (94.9 % [92.2–97.2] / 94.1 % [82.7–97.6]);
  P1/P2 photo rows re-measured under one seed for v1, v2, v3, v3 + tie rescoring. D6's "extent union −4.7, reverted" is
  re-labelled inconclusive. Scorecard rows measured before D22 carry †.
* **Repository fix.** `omr/data/` (augmentation, vocabulary, PRIMUS index, synthetic generator, corpus converter) had never
  been committed: the ignore pattern `data/` matched the package directory too. Now `/data/`; the package is tracked.
* **D14's "before" archived.** `scripts/eval_music_ai.py --only learning --estimator v0` re-runs the first style estimator with
  its two defects re-enabled and reproduces the 633 ms (632.9 ms) the design record had quoted from the development log.

## 2026-11-01 additions (design iterations D26–D31 — see `docs/ITERATIVE_DESIGN.md`)

* **Recognizer v6 — more page crops, not adopted (D26).** `scripts/run_v6_chain.sh` fine-tunes v5 on its own mix plus
  `data/page_crops_v6` (4,973 staves the page pipeline cut from 544 freshly rendered synthetic pages, seed 29; the v5 and v6
  crops twice each per epoch), re-tunes the tie thresholds on validation (`assets/recognizer/tie_rescoring_v6.json`: `t_ins`
  0.4, `t_del` 0.7) and scores every benchmark; `scripts/v5_verdict.py` with v6 paths applies v5's rule against v5
  (`output/eval_v6/verdict.json`, where the generic keys "v4"/"v5" mean v5/v6). P1 clean staff-level SER 3.71 → 3.06 %
  (−17.5 %; the rule asked for −20 %), P2 real clean 5.27 → 5.46 % (the rule asked for −0.3 points); S1 0.521 → 0.514 %,
  E1 48 of 48. Not adopted; `runs/crnn_v5/best.pt` stayed the default reader until D30.
* **The ensemble, measured by its oracle and rejected (D27).** `scripts/d27_ensemble_oracle.py` scores a committee of
  v3/v4/v5 on the archived PRIMUS *validation* decodes (CPU, no torch) under a bar written first: run on test only if some
  member removes the audible error on at least 25 % of v5's audibly wrong staves and the risk pool is smaller than that
  ceiling. Ceiling 22 of 330 (6.7 %), risk pool 23, 3-way vote 330 → 326 audibly wrong staves; rejected, no test read
  (`output/ensemble/oracle_val.json`, which also archives the earlier TTA / picking / posterior-averaging runs of
  `scripts/eval_ensemble_tta.py`: frame-wise posterior averaging SER 0.71 → 2.74 % on 300 staves).
* **The tie label audit (D28).** `scripts/tie_label_audit.py sample | summarize | score | score-all`: 80 blind crops from the
  v5 validation tie dump (the key hidden until the answers were written) — 40 of 40 "wrong" insertions are drawn arcs the
  label omits, 1 of 10 missed ties a reader miss; and the *set-aside* tie row (same pitch, exactly one barline between,
  removed from prediction and truth) for every version's S1 dump (`output/tie_audit/score_s1.json`: v5 10.0 % official,
  8.8 % set aside). No decoding or model change; the planned tie verifier dropped.
* **Grace-run order (D29).** `scripts/grace_run_order.py score | detect | canonicalize`: the order-free S1 grace row (runs
  sorted by pitch in prediction and truth; v3 13.0 → 6.8 %, v5 12.7 → 6.6 %, `output/grace_order/s1_grace_rows.json`); an
  image-based detector of the drawn order of every grace run (no reader; 99.5 % of val/test runs resolved; the label order
  equals the drawn order in 44 % of test runs; blind audit 50 of 50 with the detector, `output/grace_order/audit/`); and the
  TRAIN labels rewritten into the drawn order — 954 of 1,545 train runs, 776 staves — as `data/primus_index_graceorder.json`
  / `data/camera_primus_index_graceorder.json`, validation and test entries byte-identical
  (`output/grace_order/canonicalize_stats.json`). Iteration 1's grace diagnosis is corrected a second time: the official
  row is mostly the dataset's label order.
* **Recognizer v7 — the training-label iteration (D30, adopted).** `scripts/pick_base.py` (v6 if adopted, else v5 → v5),
  `scripts/run_v7_graceorder_chain.sh` (v5's recipe and mix with the re-ordered train indices; tie re-tuning on validation;
  every benchmark once, with the D28/D29 scores and a confidence-model re-calibration on the v7 dumps), verdict
  `scripts/d30_verdict.py` → `output/eval_v7/verdict.json` under the rule committed before the launch (order-free grace
  error −25 %; official ≤ +5 %; S1, the S3/S4/P1 grace substitutions, P1/P2 and E1 as guards). Result: every clause met —
  order-free S1 grace error 6.62 → 1.33 % (164 → 33 of 2,478, −79.9 %), official 12.71 → 10.82 % (315 → 268, the test labels
  untouched), S1 SER 0.521 → 0.495 % (final barline aside 0.388 → 0.366 %), audibly wrong staves 376 → 342, staves with no
  error 8,022 → 8,068 of 8,768; grace substitutions S3 133 → 108, S4 54 → 47, P1 clean 31 → 30; P1 clean staff-level SER
  3.71 → 3.31 %, P2 5.27 → 5.41 % (inside the +0.2-point guard, no gain); E1 48 of 48, onset F1 0.899 → 0.892, bar-level
  pitch F1 0.951 → 0.954. Also: S2 1.190 → 1.143 %; the S1 tie row 125 → 125 — v7's thresholds
  (`assets/recognizer/tie_rescoring_v7.json`: `t_ins` 0.4, `t_del` 0.7; validation tie errors 128 → 120) trade insertions for
  deletions (103 → 70, 19 → 53), set-aside row 58 → 59 of 660 — no tie gain. **Adopted; v7 was the default reader from D30 to D35
  (`runs/crnn_v7/best.pt`, `tie_rescoring_v7.json`; v8 since D35, below)**: it set the `--ckpt` and tie-rescoring defaults of `omr.inference.full`
  (`DEFAULT_TIE_RESCORING`), `omr.eval.evaluate_pages`, `omr.app.demo`, `scripts/eval_symphony.py`,
  `scripts/eval_grand_staff.py`, `scripts/eval_part_sheets.py` and `docs/DEMO_SCRIPT.md`; the full suite passes with them
  (81 passed, `output/pytest_full_2026-11-01_v7.log`). `scripts/eval_symphony.py` gained `--tie-rescoring`.
  The run: both epochs trained to the end (4,790 of 4,790 iterations each), but the trainer's end-of-epoch validation
  crashed twice with a driver-level `torch.AcceleratorError: CUDA error: out of memory` — another process (an Ollama
  `llama-server`) held GPU memory, and the trainer frees its cached pool right before validating
  (`runs/crnn_v7/train.log`, `train_resume1.log`); the chain's second resume found nothing left to train and wrote no
  `best.pt`. Recovery, no training and no label touched: `scripts/d30_package_last.py` packages the end-of-training
  `last.pt` (epoch 1, model + EMA) as `runs/crnn_v7/best.pt` (provenance `runs/crnn_v7/best_pt_provenance.json`) and
  `scripts/run_v7_eval_chain.sh` re-runs the chain's evaluation steps verbatim (log `runs/v7_chain.log`). So v7 has no
  in-trainer validation row (`log.csv` is header-only; its validation SER is `output/eval_v7/primus_val.json`) and no
  best-of-two-epochs choice (v5 and v6 both chose their final epoch); the pre-declared rule is unchanged. The evaluation
  half ended with `V7_CHAIN_DONE` at 23:12:14 (`runs/v7_chain.log`).
* **The confidence model re-fitted on the final reader (D31).** D21's model was fitted on v3's validation confidences; at its
  shipped threshold it catches 90.0 % of the audibly wrong validation staves on v5's dump but 73.0 % on v7's
  (`output/eval_v7/verdict.json`, `validation_chosen_on`). `scripts/review_queue_v2.py --calibrate
  output/postproc/v7_primus_val_ties.json --apply output/postproc/v7_primus_test_ties.json --transfer
  output/postproc/v7_camera_test_ties.json --tie-params assets/recognizer/tie_rescoring_v7.json --out
  output/addons/review_queue_v2_v7.json --ship assets/recognizer/review_queue_v2.json --design-iteration D31` (the flag is
  new; it only labels the shipped file) re-runs D21's protocol and rule unchanged: the logistic model chosen on validation
  (94.7 % at the 10 % load; C 0.1 of 0.1 / 1.0 / 10.0); S1 test 319 of 342 audibly wrong staves caught (**93.3 %**) at a
  10.9 % load, 63 inaudibly wrong flagged, 2.6 audible errors escaping per 1,000 staves (v1's rule 271 / 159); S2 at the S1
  threshold 20.0 % flagged, 89.3 % caught. Adopted and shipped: `assets/recognizer/review_queue_v2.json` carried
  `design_iteration` D31 (threshold 0.0222 at the 10 % load, created 2026-11-01) until the D35 re-fit on v8 replaced it (below;
  the D31 fit is kept at `output/addons/review_queue_v2_shipped_D31_backup.json`); the D21 model is kept at
  `output/addons/review_queue_v2_shipped_D21_backup.json`; `omr/inference/postprocess.py` unchanged.

## 2026-11-02 additions (design iterations D32–D45, the R1, R1-A, T1, C1 and C2 benchmarks, the page-follow player and a real orchestral score — see `docs/ITERATIVE_DESIGN.md`)

* **Page-follow player (feature, bare).** `omr/music/page_player.py: write_page_player()` writes one self-contained HTML
  file — the pages as the pipeline read them (after deskew; JPEG data URIs), the audio as a data URI when it is at most 12 MB
  and next to the file otherwise, and the anchors `{t, p, s, x, y0, y1, part, bar}` as JSON — with a red 3-px bar (70 %
  opacity) that binary-searches the current note on every animation frame, glides toward the next anchor on the same page and
  system and snaps otherwise, auto-scrolls, seeks on click (the nearest note on the clicked staff) and answers space and the
  arrow keys. It differs from the interactive player of iteration 7 (`omr/music/player.py`, which follows the score
  *re-engraved*): this one follows the *original* print, so a listener can follow the reading on the page. *How the
  origins flow:* every event carries its `(page, staff, token)` origin from `parse_sequence` (`Event.extra["origin"]`);
  `merge_part_tokens` keeps it across systems and pages (`merged_part_indices` / `merge_part_origins`), `condensed_streams`
  marks synthesised rests with `None`, `transcribe_parts` and `transcribe_symphony` (page offsets per movement) carry it,
  measure synchronisation preserves it (`dataclasses.replace` keeps `extra`), repeat expansion keeps the printed event's
  index (`TNote.source_idx`), and the export writes `part_origins`, the per-staff `x_positions` and `<out>_page<k>.jpg`;
  `full.export` writes `<out>_pages.html` (`files["page_player"]`) and `omr.app.demo` offers it as a download. *CLI:*
  `python -m omr.music.page_player --json <out>.json --audio <out>.wav` (`--out`, `--style`, `--title`, `--max-width 1400`)
  rebuilds the player from an exported JSON. *Demo output:* `output/rach2/final_p1_8/score_pages.html` (8 pages, 1,552
  anchors, 264.6 s of audio next to it); a shareable copy with 12 kHz mono audio embedded (`score_pages_shareable.html`,
  13.7 MB) is written next to it. *Fixes found on the way:* `associate_markings`
  keeps `x_positions` parallel to inserted markings; grace notes carry their event index; `draw_overlay` pairs confidences
  with the recognizer's tokens; a Firefox double-toggle of the space bar. *Tests:* `tests/test_page_player.py` (9: origins
  survive merging; a two-page two-part player; repeats keep the printed index; the CLI rebuild; synthesised rests in the
  condensed path; origins with and without sync; movement page offsets; a hidden instrument reappearing on a later system;
  anchors skipping what has no place on the page). *Two residuals, documented:* the CLI rebuild re-parses the token lists and
  does not repeat the pipeline's measure synchronisation, so its timing matches the WAV only where the synchroniser made no
  repair (the module docstring says so); and a pre-existing synchroniser defect — a forward repeat can be dropped when a
  staff's bars are merged (seen on the cello of the two-page smoke run) — belongs to the next loop, not to the player.

* **R1 — a benchmark of real engraved score pages, and D33 / D34 (page analysis only).** Rachmaninoff, Piano Concerto No. 2
  Op. 18, full score, A. Gutheil 1901 (public domain; archive.org item `rachmaninoff-1901-piano-concerto-no.-2-op.-18-full-score`),
  114 pages rasterised at 200 dpi by `scripts/pdf_to_pages.py` (pypdfium2; `data/scores/rach2/pages`, ignored by git). Truth
  labelled by hand (`assets/benchmarks/real_score_pages.json`): systems and staves per system for pages 1–8 — pages 1–4
  inspected while diagnosing (development), 5–8 labelled before any change ran on them (held out) — and page 1's 17
  instrument names; evaluators `scripts/eval_real_score_pages.py` and `scripts/eval_real_score_instruments.py`. **D33**
  (`omr/inference/page.py`; rule `scripts/d33_verdict.py`, committed before the measurement; `scripts/run_d33_eval.sh` →
  `output/eval_d33/verdict.json`): a continuous left connector (≥ 0.9 of the gap rows inked) joins staves up to 24 spacings —
  the concerto's grand staff sat 12.5–12.7 spacings from its neighbours and the 17-staff system had split into three; every
  candidate staff is scored by the ink fill of its five lines over its own extent, overlapping candidates go to the
  better-inked one and a candidate with fewer than three lines at fill ≥ 0.4 is dropped — spurious staves seeded by slur and
  hairpin rows carried 3–39 % ink against 97–100 % (development study `output/real_score_pages/fill_study2.json`). R1 layouts
  exact 4 → 7 of 8, spurious staves 2 → 0; the P1 / P2 / E1 guards met with v7 (P2 clean recall 0.988 → 0.991 at
  5.414 → 5.427 %, the rest identical). **D34** (`page.py`, `omr/inference/instruments.py`; rule `scripts/d34_verdict.py`;
  `scripts/run_d34_eval.sh` → `output/eval_d34/verdict.json`): the join window anchored at the page's robust left staff edge
  (page 7 rejoined), braces detected before the system extents are unified and a stroke reaching a spacing left of the staff
  start kept (the piano's brace), two adjacent unlabelled staves retried on the band spanning both ("4 Corni (F)" names both
  horns, source `group-label`). Page-1 names 12 → 16 of 17, layouts 7 → 8 of 8, every guard identical to the D33 state. The
  first measurement had also taken each staff's extent as the median of its five lines' extents; it passed R1 and failed the
  page guards (P1 photo staff SER 4.201 → 5.447 %) and was withdrawn
  (`output/eval_d34/verdict_first_attempt_median_extents.json`). Tests: `tests/test_page_analysis_d33.py` (4),
  `tests/test_page_analysis_d34.py` (3). The reader is still v7.

* **D32 — the error analysis of reader v7.** `scripts/error_analysis_v7.py` → `output/error_analysis_v7/{summary.md,
  summary.json, s1_test.json, s1_val.json, s2_camera.json, p1_pages.json, p2_pages.json}`: every error of the archived v7 dumps
  on S1 (test and validation), S2, P1 and P2 classified on the evaluator's own alignment, the S1 verdict block reproduced to
  the digit first and the staff-position formula checked against 136,027 agnostic labels. The largest class once the label
  classes are set aside is the same on every benchmark — a main note at the wrong pitch with the right duration (S1 165,
  S2 654, P2 437) — with three different mechanisms: on S1 the dropped accidental is the key signature's in 66 of 99 cases; on
  S2 the key signature is lost under the camera (243 of 297); on P2 216 of 525 pitch errors sit at or beyond the second ledger
  line, 146 a third off, 22.6 % of such notes wrong (the chorale tenor in the bass clef). Three data changes are written with
  their rules in `summary.md` §6; the P2 one is D35 (`--reader v8` scores the next reader's dumps for its clause (b)).

* **D35 — recognizer v8 (adopted).** `scripts/render_corpus.py --exclude-meta data/corpus_pages/meta.json` rendered 377
  real-music pages from 329 music21 corpus pieces outside P2 (345 Bach, 32 Monteverdi; seeds 5 / 6; `data/corpus_pages_train`;
  no source file shared with P2, though four pieces recur under another encoding — `bwv281.krn`, and the `.rntxt` / `.mxl` pair
  of madrigals 3.1, 3.8 and 3.13 — see D35 in `docs/ITERATIVE_DESIGN.md`), `scripts/make_page_crops.py` cut 4,313 staff crops
  from them with the page pipeline (`data/page_crops_corpus`; 20 unmatched staves skipped), and `scripts/run_v8_corpus_chain.sh`
  fine-tuned v7 for two epochs at 1e-4, batch 24 (`runs/crnn_v8/args.json`), on its mix plus those crops three times over,
  re-tuned the tie thresholds on validation (`assets/recognizer/tie_rescoring_v8.json`: `t_del` 0.9, no `t_ins`, no
  `t_del_same`; validation tie errors 122 → 118), read every benchmark once and judged by `scripts/d35_verdict.py` (committed
  before the run, 922fe41) → `output/eval_v8/verdict.json`. *The run* (`runs/crnn_v8/train.log`, `train_resume1.log`,
  `log.csv`; `runs/v8_chain.log`): epoch 0 validated at 0.4616 % SER; in epoch 1, after iteration 4,200 of 5,324, the trainer
  crashed in the backward pass with `RuntimeError: cuDNN error: CUDNN_STATUS_INTERNAL_ERROR` — the GPU was shared with an
  Ollama `llama-server` (421–523 ms per iteration in epoch 0, 697–965 ms in epoch 1); the chain resumed from `last.pt`
  (saved at iteration 4,000), and because a mid-epoch save records the previous epoch, epoch 1 ran again from its first batch
  with the interrupted weights at the annealed learning rate (6.57e-06 at iteration 200, the 2e-06 floor from iteration
  1,800; 348–442 ms per iteration); it validated at 0.4568 % and `best.pt` is epoch 1 (`done. best val SER = 0.457%`,
  18:13); the chain ended with `V8_CHAIN_DONE` at 18:33:06. *Result* (base = v7 with its thresholds; page rows and E1 from
  the D34 state, `output/eval_d34`): every clause met — (a) P2 clean staff-level SER 5.427 → **2.679 %** (the rule asked for
  ≤ 5.127 %); (b) the P2 pitch-only class 437 → 255 (≤ 349) and its second-ledger-line subclass 216 → 79 (≤ 151), scored by
  `scripts/error_analysis_v7.py --reader v8` (`output/error_analysis_v8/p2_pages.json`; the duration-only class 317 → 135,
  reported); (c) P1 clean 3.308 → 3.279 %, P2 photo (seed 0) 5.421 → 2.790 %; (d) S1 SER with the final barline aside
  0.366 → 0.362 % (official 0.4949 → 0.4901 %), audibly wrong staves 342 → 335, staves with no error 8,068 → 8,082 of
  8,768, order-free grace 33 → 31 of 2,478, official 268 → 268; (e) grace substitutions S3 108 → 100, S4 47 → 46; (f) E1
  48 of 48 parts on time, onset F1 0.8906 → 0.9215, bar-level pitch F1 0.9538 → 0.9631, staff → instrument 1.000
  (`output/addons/symphony_final_versions/v8.json`). Also reported: S2 1.143 → 1.125 % (staves with no error 7,377 → 7,418);
  validation SER 0.4644 → 0.4563 %; S3 2.46 → 2.22 %, S4 2.53 → 2.42 %; the S1 tie row 125 → 129, set-aside 59 → 61 of 660
  (`output/eval_v8/tie_audit_v8_test.json`) — no tie gain, D28's floor. *The overlap caveat, beside the rule:* the renderer
  excluded P2's pieces by source file name, and four of the 80 evaluated P2 pages share a piece with the training renders
  (`bach_bwv281_1`, `monteverdi_madrigal.3.1_1`, `monteverdi_madrigal.3.13_1`, `monteverdi_madrigal.3.13_2`);
  `scripts/p2_overlap_free_rows.py` → `output/eval_v8/p2_overlap_free.json`: on the other 76 pages (861 staves, 21,966 tokens)
  v7 5.294 % → v8 2.554 %, pitch errors 498 → 266, second-ledger-line pitch errors 198 → 63; on the four shared pages
  7.961 → 5.340 %. `scripts/render_corpus.py` now excludes by piece key, any encoding (`piece_key`), for every later render;
  the v8 renders are left as they were made. **Adopted; v8 is the default reader (`runs/crnn_v8/best.pt`,
  `tie_rescoring_v8.json`)**: the `--ckpt` and tie-rescoring defaults of `omr.inference.full` (`DEFAULT_TIE_RESCORING`),
  `omr.eval.evaluate_pages`, `omr.app.demo`, `scripts/eval_symphony.py`, `scripts/eval_grand_staff.py`,
  `scripts/eval_part_sheets.py`, `docs/DEMO_SCRIPT.md` and the README's command lines (commit 2ab103e). *The confidence
  model re-fitted on v8* (D21's protocol and rule unchanged, as in D31): `python scripts/review_queue_v2.py --calibrate
  output/postproc/v8_primus_val_ties.json --apply output/postproc/v8_primus_test_ties.json --transfer
  output/postproc/v8_camera_test_ties.json --tie-params assets/recognizer/tie_rescoring_v8.json --out
  output/addons/review_queue_v2_v8.json --ship assets/recognizer/review_queue_v2.json --design-iteration D35` (log
  `output/addons/review_queue_v2_v8.log`): the logistic model chosen on validation (94.5 % of the audibly wrong staves among
  the 10 % it ranks highest; C 0.1 / 1.0 / 10.0 tie, 1.0 taken); S1 test at the threshold 0.0200 from validation: 987 staves
  (11.3 %) above it, among them 311 of the 335 audibly wrong (**92.8 %**) and 68 of the 351 inaudibly wrong (19.4 %), 2.7
  audible errors below the threshold per 1,000 staves (v1's rule at the same load 262 / 156); S2 at the S1 threshold: 20.0 %
  of the staves above it, 855 of the 964 audibly wrong among them (88.7 %). Shipped: `assets/recognizer/review_queue_v2.json`
  carries `design_iteration` D35 (created 2026-11-02); the D31 fit is kept at
  `output/addons/review_queue_v2_shipped_D31_backup.json`; `omr/inference/postprocess.py` unchanged.

* **D36 — the performance of the real score (measured; the previous performance kept).** The first listen to the Rachmaninoff
  read lurched; `scripts/playback_smoothness.py` → `output/rach2/final_p1_8/smoothness_before.json` (reader v7, D34 page
  analysis, 262.5 s) measured why: 25 tempo changes between 66 and 36.7 bpm with 17.7 % of the playing time below 0.8× the
  base tempo — every one a fermata hold from the 19 fermata tokens read on pages that print no fermata —, 293 bar repairs by
  the measure synchroniser (23 bars trimmed, none padded), 10 stretches of at least 0.5 s with no part sounding (26.2 s in
  all), 122 gaps of at least 1 s inside parts, and 14.0 % of notes shorter than half their inter-onset interval under the
  literal performance profile. The change (an ensemble fermata holds the shared tempo map only when at least half the
  sounding parts carry one; a bar off its target by at most a quarter is time-scaled instead of padded or trimmed; printed
  tempo words above any staff become tempo changes; the natural profile and a hall reverb for the demo WAV; the token stream
  untouched; branch `d36-playback`, merged 6030e7c) and its rule were committed before the change was measured (605907b,
  `scripts/d36_verdict.py`; `scripts/run_d36_eval.sh` → `output/eval_d36/verdict.json`): (a) tempo changes 25 → at most 3 and
  the slow share 17.7 % → at most 2 %; (b) silences 10 → at most 4 totalling at most 8 s, part gaps 122 → at most 61; (c)
  `part_tokens` identical to the baseline's; (d) E1 48 of 48 with onset and bar-level pitch F1 within 0.01 of
  `output/eval_d34/symphony.json`; (e) P1 / P2 clean staff-level SER identical, part-level within +0.1 points. Amended before
  the measurement (written 19:40, committed 07afdb5 at 21:34:06; the chain started 21:34:29, `runs/d36_eval.log`): the
  baseline's ten silences all lie in its first 36.5 s, the piano introduction the monophonic reader leaves almost empty
  (D37's subject), after the orchestra's first entry it has none, and the 122 part gaps count the genuine rests of winds and
  brass, so clause (b′) judges continuity after that entry — global silences of at least 0.5 s stay at 0 and the gaps of at
  least 1 s inside the piano parts fall 16 → at most 8 (`after_first_non_piano_onset` in `smoothness_before.json`); the verdict
  reports (b) and (b′), adoption needs (a), (b′), (c), (d) and (e). Measured (`CK=runs/crnn_v7/best.pt
  TIE=assets/recognizer/tie_rescoring_v7.json bash scripts/run_d36_eval.sh`, 21:34:29 → 21:41:33; `output/eval_d36/verdict.json`,
  `output/eval_d36/rach2/smoothness_after.json`, 242.5 s): (a) tempo changes 25 → 3 (≤ 3), the slow share 17.7 → 0.0 % (≤ 2 %;
  19 fermata tokens read, no hold applied) PASS; (b) silences 10 → 9 (≤ 4), 26.2 → 25.9 s (≤ 8 s), part gaps 122 → 122 (≤ 61)
  FAIL; (b′) silences after the orchestra's entry 0 → 0, piano gaps 16 → 14 (≤ 8) FAIL; (c) `part_tokens` identical, 17 parts,
  PASS; (d) E1 48 of 48, mean onset F1 **0.8906 → 0.8728** (≥ 0.8806) FAIL, bar-level pitch F1 0.9538 → 0.9577 PASS; (e) P1
  3.308 / 3.442 % and P2 5.427 / 6.563 % staff- / part-level SER identical PASS. **The previous performance kept** (`adopted:
  false`, `decision_carried_by: neither`): the time-scaled bar repair keeps every note of a misread bar but moves every onset
  after the misread one, and it barely reached the piano gaps it was meant for (the misread piano bars are off by more than a
  quarter). It was made opt-in in cc24f0d (`omr/music/sync.py` `SCALE_REPAIRS = False`; `synchronize_parts(scale_repairs=True)`),
  and the rest of the bundle was pre-registered as D36b in the same commit; a repair that corrects the one misread duration is
  the pre-named follow-up D36c. Entry: `docs/ITERATIVE_DESIGN.md` D36.

* **D36b — the D36 bundle without the time-scaled bar repair (adopted).** Rule committed before the run (cc24f0d at 21:45:42,
  `scripts/d36b_verdict.py`): (a) the tempo clauses of D36; (b) continuity not worse than the baseline's — global silences at
  most 10 and at most 26.7 s, part gaps at most 122, piano gaps after the orchestra's entry at most 16, the synchroniser's
  repairs at most 293; (c) `part_tokens` identical; (d) / (e) the E1 and P1 / P2 guards of D36. Measured (`bash
  scripts/run_d36b_eval.sh` with the same reader and flags, 21:45:48 → 21:53:08, `runs/d36b_eval.log`;
  `output/eval_d36b/verdict.json`, `output/eval_d36b/rach2/smoothness_after.json`, 242.5 s): (a) tempo changes 25 → 3, the slow
  share 17.7 → 0.0 % (19 fermata tokens read, 0 holds applied; the tempo words `rit.` at bar 7 and `tempo` at bar 8 of the
  first system) PASS; (b) silences 10 → 10, 26.2 → 26.6 s, part gaps 122 → 116, piano gaps after the entry 16 → 15, repairs
  293 → 293 PASS; (c) identical PASS; (d) E1 48 of 48, onset F1 0.8906 → 0.8906, bar-level pitch F1 0.9538 → 0.9538 PASS; (e)
  P1 / P2 identical PASS. **Adopted.** The defaults since: an ensemble fermata holds the shared tempo map only when at least
  half the sounding parts carry one (`omr/music/timeline.py`); printed tempo words above any staff of a system become tempo
  changes; `omr.inference.full` renders the demo WAV with the natural performance profile (`opts.audio_style = "natural"`
  unless `--style`, `--perform`, `--learn-style` or `--humanize` is given; the MIDI keeps the score's timing) and
  `--reverb 0.25` (`omr/music/studio.py: add_cli_options`; `--reverb 0` is the old dry WAV); `SCALE_REPAIRS = False`. Tests:
  `tests/test_playback_d36.py`, 24 tests (the fermata vote, the scaling bounds, the tempo-word parser and scanner, the reverb,
  the CLI defaults, the edge cases of c68785c), 24 passed. After the adoption pages 1–8 were read once more with the default
  reader (v8) and this performance (`output/rach2/v8_d36b_p1_8/`; `smoothness.json`: 246.1 s, 3 tempo changes, 0.0 % of the
  time slow, 21 fermata tokens read and 0 applied, 274 repairs, 7 bars trimmed); that read put the piano's two staves on the
  trombone's slot (the Trombone part with 393 notes, the piano staves 118 and 18 against 340 and 283 in the v7 read) — a
  staff → instrument alignment defect, D38's subject — adopted; the shareable player shows the v8 + D38 read since. Entry:
  `docs/ITERATIVE_DESIGN.md` D36b.

* **D38 — the condensed score's staff → instrument alignment learns the braces (adopted).** The v8 read of pages 1–8 put the
  piano's two staves on the trombone slots: `align_staves` scored label, clef, key and register alone, v8 reads page 1's resting
  trombone and viola staves with a treble clef, and the one-sided register term let an entry with no register beat one whose
  register matched; the braces (13 of 15 systems) were never consulted. New benchmark **R1-A**
  (`assets/benchmarks/real_score_assignments.json`, `scripts/eval_real_score_assignments.py`): the instrument of every staff of
  pages 2–8, typed from the pages; development 2–4 (53 staves), held-out 5–8 (81). Change (2ed301f): `align_staves(feats, roster,
  staff_pairs, roster_pairs)` — a braced pair on a roster grand staff earns 3.0, split or elsewhere pays 2.0 (soft);
  `roster_grand_staff_pairs` from the group tags; `pair_score`'s register term symmetric; `detect_braces` rebuilt (the band over the
  system's lower-quartile and median staff starts and the pair's own, pieces kept from 0.3 spacings of reach, one continuous thin
  bulge over half the pair reaching both staves — 15 of 15 piano braces and 0 spurious on the eight pages, the D34 rule 11 and 5;
  disclosed: tuned with the piano positions of all eight pages). Ablations on pages 1–4 (`scripts/run_d38_dev.sh`): everything on
  53 of 53, brace terms off 23, register one-sided 52, the D34 detector 53, everything off 22. Rule committed before the run
  (`scripts/d38_verdict.py`): held-out accuracy ≥ 0.95 with the piano pair right in all 8 systems; D36b's tempo clauses; E1 48 of 48,
  assignment ≥ 0.99, onset and bar-pitch F1 within 0.01; P1 / P2 clean and photo staff SER identical and part SER +0.1 pt at most;
  R1 layout exact. Measured (`bash scripts/run_d38_eval.sh`, 22:36:55 → 22:49:11; `output/eval_d38/verdict.json`): (a) held-out
  **34 → 77 of 81** staves (0.420 → 0.951), the piano pair **0 → 8 of 8**, systems entirely right 0 → 5 of 8, development 22 → 53 of 53
  PASS; (b) tempo changes 3 → 3, 0.0 % slow, repairs 274 → 274, silences 11 → 11, piano note tokens 101 / 13 → 483 / 406 (v7 read
  373 / 290) PASS; (c) E1 48 of 48, 1.0, 0.9215, 0.9631 — identical PASS; (d) P1 3.279 / 4.260 % and P2 2.679 / 2.790 % staff SER
  and the part-level rows identical PASS; (e) layouts 8 of 8 PASS. The verdict script's clause (e) misread the layout file's row list
  as the page count and printed KEEP on the first run; fixed with no threshold changed and re-run on the same files
  (`output/eval_d38/verdict_first_run_parser_bug.json` kept; `post_run_note` in the verdict). **Adopted**: the defaults;
  `OMR_D38_BRACES=0` / `OMR_SYMPHONY_ABLATION=pairs_off,median_off` reproduce the earlier state. The four held-out staves still
  wrong are transposing winds (a bassoon on the Trombone III slot, three horn staves on trumpet / trombone) — §6 of the record.
  Tests: `tests/test_symphony_d38.py` (7). The shareable player shows this read. Entry: `docs/ITERATIVE_DESIGN.md` D38.

* **D39 — the transposing winds' labels in the condensed alignment (adopted).** The four held-out staves D38 left wrong: "Fag."
  matched no instrument (the table knew "fagotto" and "fg") and the horns' "Cor." is printed between the two staves of the pair,
  which only the roster page read. Change (afade3d): the engraved abbreviations in the instrument table (Fag., Tr-be, Tr-ni, P-no,
  V-le, V-c., C-b., V-ni; `OMR_D39_ALIASES=0` for the ablation) with a label scored as written and with numerals stripped;
  `group_label_guess` (D34's pass, factored out) run in every condensed system on adjacent staves that read no instrument
  (`pairlabel_off`); `CONTINUITY_BONUS` 0.4 for an entry that played in the previous system (`continuity_off`). R1-A grows by
  pages 9–16 (165 staves): development pages 2–8, held-out 9–16. Development ablations (`scripts/run_d39_dev.sh`): everything on
  134 of 134, abbreviations off 133, pair-label off 134, continuity off 134, everything off 130. Rule committed before the run
  (`scripts/d39_verdict.py`): development ≥ 133 with the piano pairs 14 of 14; held-out accuracy ≥ the base read's and ≥ 0.90 with
  the piano pairs not fewer; E1, P1 / P2 and R1-names guards. Measured (`bash scripts/run_d39_eval.sh`, 23:19:27 → 23:44:55, pages
  1–16 read twice; `output/eval_d39/verdict.json`): (a) 130 → **134 of 134** PASS; (b) held-out **124 → 130 of 131** scored staves
  (0.947 → 0.992), systems exact 11 → 13 of 14, piano pairs 13 → 14 of 14, pages 12 and 14 reported as layout mismatches PASS; (c) E1
  48 of 48, 1.0, 0.9215, 0.9631 identical PASS; (d) P1 / P2 staff and part SER identical PASS; (e) page-1 names 16 → 16 of 17 PASS;
  (f) reported: the 16-page read spends 34.3 % of 665 s below 0.8× the base tempo because a bare "41" on page 13 was read as a
  metronome mark (D40's subject). **Adopted.** One held-out staff still wrong (page 15's first horn on the flute slot). Tests:
  `tests/test_symphony_d39.py` (4). Entry: `docs/ITERATIVE_DESIGN.md` D39.

* **D40 / D40b — no bare figure read as a tempo above a later system (kept twice).** D39's 16-page read played pages 13–16 at
  41 bpm because the tempo band of page 13 read "41" and the parser's last resort took a lone figure for a metronome mark.
  D40 (4552477; `scripts/d40_verdict.py`): slow share 34.25 → 0.84 %, tempo changes 11 → 10, E1 identical, but its guard
  "tokens identical once tempo tokens are set aside" failed on one redundant re-stated key signature in the oboe part (the
  music identical in 17 of 17 parts, checked after the measurement) — kept. D40b (3cc94a1; the guard restated on the music
  after D40's measurement, disclosed; pages 1–24, 17–24 unread): the music and the assignments identical on all 24 pages,
  slow share 45.98 → 0.64 %, but page 21's "Più vivo (𝅗𝅥 = 80)", OCR'd "i Vivods60 = =", was dropped too, which the rule
  forbids for a reading with "=" — kept. The default stays the earlier reading (daff325); `OMR_SYMPHONY_ABLATION=d40_strict_tempo`
  opts in. Entries: `docs/ITERATIVE_DESIGN.md` D40, D40b.

* **D41 / D41b / D41c — the note value of a metronome mark (D41c adopted: the concerto at its printed tempo).** The concerto's heading prints
  "Moderato (𝅗𝅥 = 66)" over cut time, the raster cuts the glyph, and every read played at quarter = 66 — half the printed tempo. New
  benchmark T1 (`assets/benchmarks/rach2_tempo_marks.json`, `scripts/eval_tempo_marks.py`): the printed tempo indications of pages 1–80
  (14 marks, 52 words), typed from contact sheets; held-out pages grown before each attempt. D41 (a3380f9; the metre's beat): heading
  66 → 132, page 38 69 → 138, but the synthetic headings' quarter marks doubled (37 → 29 of 40) — kept. D41b (37abe8b; the printed
  glyph — a stemmed note 2.6–4.0 spacings tall, hollow head = half — with a score-wide convention): every glyph right, but two movements'
  glyphs disagreed and the cut heading stayed 66 — kept. D41c (f7f5afc; the most recent glyph at or before the page, else the first
  after it): heading 66 → **132**, held-out page 66's third-movement "Allegro scherzando (𝅗𝅥 = 116)" 116 → **232**, wrong 1 → 0, the
  synthetic headings unchanged — **adopted** (`output/eval_d41c/verdict.json`). Mid-system marks stay unread (old-style figures below
  the OCR at 200 dpi). Tests: `tests/test_tempo_d41.py` (4), `tests/test_tempo_d41b.py` (3). Entry: `docs/ITERATIVE_DESIGN.md` D41.

* **D42 / D42b — a figure at a later system's start is a tempo only with a mark's evidence (D42b adopted).** Page 13's "41"
  (no mark printed) slowed the last four pages of every 16-page read to 82. `omr/inference/tempo.py later_system_tempo_ok`: the
  mark's glyph, a note letter or "=" / ":" beside the figure, else the reading is dropped (`summary.symphony.tempo_figures_dropped`).
  D42: T1 false readings 6 → 2 / 5 → 3, no mark lost, but the synthetic headings' unseeded photo row moved 37 → 36 — kept.
  D42b (`scripts/check_tempo_ocr.py --photo-seed`; T1 grown to the whole score, pages 101–114 held out): 11 → 5 and 4 → 2, no
  mark lost, the seeded guard identical — **adopted** (`output/eval_d42b/verdict.json`; `OMR_TEMPO_D42=0` restores the earlier
  reading). Tests: `tests/test_tempo_d42.py` (3). Entry: `docs/ITERATIVE_DESIGN.md` D42 / D42b.

* **D37 — reader v9, a chord token (kept: v8 stays the default).** `chord-<pitch>` after a stack's main note (`semantic_v3`, 2,520
  tokens), chord training pages under the crop contract (912 synthetic + 128 corpus pages), C1 (rendered chordal pages) and C2 (the
  concerto's piano staves on pages 1, 5 and 50, typed twice and reconciled, frozen by hash before the scoring step). v9: P1 3.279 →
  3.128 %, P2 2.679 → 2.518 %, C1-real SER 0.466 → 0.249, concerto page 5 bar pitch F1 0.700 → 0.786 — but chord-tone recall 0.375 at
  precision 0.410 on C1-real, almost no chord tones on the concerto, and E1 onset F1 0.9215 → 0.8891 (`output/eval_v9/verdict.json`).
  Entry: `docs/ITERATIVE_DESIGN.md` D37.

* **D43 — v9's chord tones snapped to the printed noteheads (kept: off by default).** `omr/inference/chord_snap.py` places a
  stack's chord tones on the column's ink profile (`OMR_CHORD_SNAP=1`). New held-out sets: C1-synth-b (seed 73) and C2b (the
  concerto's piano staves on pages 41 and 47, typed twice, frozen by hash). C1-synth-b chord-tone error 0.574 → 0.293; page 47
  chord recall 0.19 → 0.52 at precision 0.26 → 0.67; the C2b bar-pitch bounds and v9's own E1 guard not met
  (`output/eval_d43/verdict.json`). Tests: `tests/test_chord_snap.py` (3). Entry: `docs/ITERATIVE_DESIGN.md` D43.

* **D44 / D45 — the piano reader learns the concerto's engraving (D44 adopted, D45 kept).** Agent typists transcribed the piano
  staves of twelve (then twenty-six) pages under protocol T2 (`scripts/piano_t2_skeleton.py`, `piano_t2_check.py`,
  `piano_t2_labels.py`); v9 fine-tuned on the crops the pipeline cuts from them. D44: test pages 20, 55, 74 mean bar pitch F1
  0.572 -> 0.656, adopted as the piano reader (runs/crnn_v10p, epoch 2, chord snap on). D45: test pages 37, 63, 77 0.655 ->
  0.677, short of its bound, kept. Entry: `docs/ITERATIVE_DESIGN.md` D44 / D45.

* **D46 / D46b — per-instrument timelines for a condensed orchestral score (kept, opt-in, twice).** `omr/inference/slots.py`
  (`OMR_SLOTS`): the parts are the desks of an orchestral template in score order, each system's staves placed on them by
  label family, clef, register, desk order, braces and continuity; with `OMR_PAGE_TILT` / `OMR_PAGE_TRUE_LEFT` (D46) and
  `OMR_SKEW_REFINE` / `OMR_PAGE_BODY_LEFT` and the braced gap's group labels (D46b). Benchmarks T5-S (Tchaikovsky 5 pages
  1-16) and T5-S2 (17-24). D46: held-out 9-16 family 0.671, E1 broken by "Trumpet in B♭". D46b: held-out 17-24 family
  0.224 -> 0.951, desk 0.930, layouts 8 of 8, E1 / P1 / P2 unchanged, R1 7 of 8. Entry: `docs/ITERATIVE_DESIGN.md` D46 / D46b.
* **D48 — an accidental holds for the rest of its bar (kept, opt-in).** `omr/inference/accidentals.py`
  (`OMR_ACCIDENTAL_CARRY`): a head of an earlier altered line or space read with the key signature's alteration takes the
  one in force, unless a sign is printed before it. Fourteen unseen concerto pages: carried notes 0.202 -> 0.362 read right,
  bar pitch F1 0.667 -> 0.675 (page 72 -0.015, past the -0.01 bound); P1 / P2 SER 3.28 -> 2.89 % / 2.68 -> 2.38 %, E1 onset
  F1 0.9215 -> 0.9313. Entry: `docs/ITERATIVE_DESIGN.md` D48. D47 (`OMR_TEMPO_GLYPH_DROP`, a metronome glyph read as a
  note) is a bare feature, §7 there.
* **D49 / D50 / D51 — a solo violin part (kept, opt-in, all three).** Protocol T2-V (`scripts/violin_t2_crops.py`,
  `violin_t2_labels.py`, `violin_t2_reconcile.py`) and its scorer (`scripts/violin_eval.py`: per-system sequence alignment;
  strict note F1, values, pitch by ledger lines, keys). D49: reader v12v (`runs/crnn_v12v_B/epoch_4.pt`, vocabulary
  `semantic_v6v` to C8, synthetic violin staves from `scripts/make_violin_synth.py`, `--xsqueeze`, six typed Mendelssohn
  pages) read with `OMR_CROP_TALL=1`: Mendelssohn development F1 0.480 -> 0.782, values 0.710 -> 0.973; Tchaikovsky Op. 35
  test pages 52 / 61 / 70 F1 0.593 -> 0.693, pitch on three or more ledger lines 0.356 -> 0.463, P1 SER 3.28 -> 6.23 %.
  D50: `OMR_PAGE_TRACK_EXTENT` (a staff's ends followed along drifting lines) with `OMR_PAGE_TILT`: test recall 0.937 ->
  0.995, F1 0.750, R1 7 of 8. D51: `OMR_KEY_SMOOTH` (`omr/inference/keys.py`): test keys 0.613 -> 0.839. D49 and D50
  together (reported): F1 0.782. Also `OMR_READ_XSCALE` (a stretch at inference) and `OMR_REPEATS=0` (a part known to
  have no repeats plays its repeat signs as barlines). Entry: `docs/ITERATIVE_DESIGN.md` D49 / D50 / D51.
* **D52 — every bar checked against its time signature, a failing bar repaired (kept, opt-in).**
  `omr/music/bar_check.py` (bar lengths against the metre in force, tuplets at their ratio, pickups / closing bars /
  whole-bar rests exempt; a metre check and an instrument-range check) and `omr/music/bar_repair.py` (`OMR_BAR_REPAIR`:
  time signatures the bars contradict dropped, a missed barline split, unmarked triplets inferred, written values changed
  under the reader's own distribution, `OMR_READ_ALTS`); per part after the markings, the metre carried page to page.
  Unseen Tchaikovsky pages 55 / 59 / 66 / 73: notes in the right bar at the right beat 0.541 -> 0.700 (v8), 0.553 -> 0.720
  (the stack); bars holding their metre 0.33 -> 0.79 / 0.62 -> 0.91; the value step fixed 7 and broke 9 values (8 / 7), E1
  47 of 48 on time. Mendelssohn demo: 86 % of the bars hold their metre (62 %). Entry: `docs/ITERATIVE_DESIGN.md` D52.
* **D52b — the bar repair weighed on one cost, adopted for part sheets.** Triplet groups (1 nat each) and written-value
  changes (the reader's loss) in one DP; a value changed only when every repair without it costs 2 nats more; no split.
  Unseen Tchaikovsky pages 54 / 62 / 65 / 74: onsets right 0.411 -> 0.536 (v8), 0.473 -> 0.629 (the stack); values fixed
  / broken 9 / 2, 9 / 4; F1 up; P1 / P2 SER down. On by default for part sheets (`OMR_BAR_REPAIR=0` off); a score keeps
  it opt-in until `omr/music/sync.py` counts tuplets at their ratio. Entry: `docs/ITERATIVE_DESIGN.md` D52b.

* **A real orchestral score as a demo — the Rachmaninoff read (`output/rach2/final_p1_8`, pages 1–8 after D34).** *What
  worked:* the 17-staff first page read as one system with the roster Flute, Oboe, Clarinet in B♭ (−2), Bassoon, Horn, Horn
  (in F, −7, from the label printed between the two staves), Trumpet (−2), Trombone, Cello, Timpani, Piano upper / lower (one
  grand-staff group), Violin I, Violin II, Viola, Cello, Contrabass (−12); the tempo ♩ = 66 from the metronome mark; 15
  systems over 8 pages; 264.6 s of audio (`score.wav`), the conductor MIDI with 16 stems, MusicXML, the analysis, the review
  queue and the page-follow player (`score_pages.html`, and a shareable copy with 12 kHz mono audio).
  *What the monophonic reader cannot do:* the piano's chords are read as
  single notes or rests — the opening eight solo bars are mostly lost — and divisi strings likewise; the Trombone III / Tuba
  staff plays as a cello (the clef fallback); none of this is a benchmark number — the score has no ground truth beyond R1's
  layouts (8 of 8) and page-1 names (16 of 17). The earlier reads are kept for comparison: `output/rach2/smoke_p1_4` (before
  D33: the first system split into three, a 10-staff roster, a spurious tempo change of 108 from the text "a Moderato46s .")
  and `output/rach2/d33_p1_8` (after D33: 17 staves and the tempo 66, names still 12 of 17).
