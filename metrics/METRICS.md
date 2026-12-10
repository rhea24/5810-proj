# Metrics — current numbers in one place (2026-10-15)

Every number here is backed by a JSON / CSV artifact; the copies are in `metrics/artifacts/` (index in
`metrics/artifacts/INDEX.md`), the machine-readable extract in `metrics/summary.json`, both produced by
`python scripts/collect_metrics.py`. The **version-by-version comparison on one fixed benchmark suite** is
`metrics/SCORECARD.md` (`python scripts/build_scorecard.py`, read from the same artifacts); the design decisions behind
each row are in `docs/ITERATIVE_DESIGN.md`. Narrative, history and the verification audit are in `RESULTS.md`; the
iteration descriptions in `docs/ITERATIONS.md`.

Conventions. **SER** = symbol error rate (edit distance / ground-truth symbols, lower is better); **SeqER** = sequences with
≥ 1 error; **PA / RA / NLA** = pitch / rhythm / note-level accuracy of aligned notes (insertions and deletions penalised).
PRIMUS split: 70,142 train / 8,768 validation / 8,768 test incipits, fixed seed, disjoint; Camera-PrIMuS uses the same ids.
Every synthetic evaluation set comes from a generator seed never used for training (incipits seed 11 / 12, pages seed 11);
`keySignature-CM` is ignored on synthetic ground truth (PRIMUS convention).

## Iteration 0 — heuristic baseline (1,000 PRIMUS incipits)

| system | PA | RA | NLA | SER |
|---|---|---|---|---|
| heuristic pipeline, iteration 0 | 22.9 % | 25.2 % | 8.8 % | 89.3 % |
| heuristic pipeline, iteration 1 (RLE staff detection, duration rules, clef template) | 10.1 % | 25.0 % | 2.9 % | 94.1 % |

## Iteration 1 — pitch & rhythm recognizer (CRNN-CTC)

Three trained models: **v1** (PRIMUS only, 4 epochs, 1,781-token vocabulary), **v2** (v1 + Camera-PrIMuS + seed-0 synthetic
incipits, 2,287 tokens, 6 epochs), **v3** (v2 + continuation-style synthetic incipits, 3 epochs) — **v3 is the final model**
(`runs/crnn_v3/best.pt`).

### Validation split per epoch (8,768 incipits, greedy decoding, EMA weights)

| model | epoch 0 | 1 | 2 | 3 | 4 | 5 | best SER | best PA / RA / NLA |
|---|---|---|---|---|---|---|---|---|
| v1 | 10.12 % | 1.34 % | 0.76 % | **0.695 %** | – | – | 0.695 % | 99.44 / 99.85 / 99.35 % |
| v2 | 0.696 % | 0.628 % | 0.575 % | 0.557 % | 0.540 % | **0.536 %** | 0.536 % | 99.63 / 99.89 / 99.56 % |
| v3 | 0.530 % | 0.519 % | **0.514 %** | – | – | – | 0.514 % | 99.64 / 99.90 / 99.58 % |

### Test split and robustness (all held out)

| evaluation | n | v1 SER | v2 SER | **v3 SER** | v3 SeqER | v3 PA | v3 RA | v3 NLA |
|---|---|---|---|---|---|---|---|---|
| PRIMUS test, clean, greedy | 8,768 | 0.686 % | 0.564 % | **0.543 %** | 8.8 % | 99.61 % | 99.88 % | 99.53 % |
| PRIMUS test, first 1,000, beam 8 + 3-gram LM (0.1 / 0.1) | 1,000 | 1.38 % | 1.01 % | 1.00 % | 16.0 % | 99.41 % | 99.90 % | 99.34 % |
| PRIMUS test, photo augmentation 0.6 + normalisation | 8,768 | 1.39 % | 0.77 % | **0.69 %** | 11.5 % | 99.58 % | 99.84 % | 99.47 % |
| Camera-PrIMuS test, raw photos | 8,768 | 15.5 % | 1.27 % | **1.21 %** | 16.7 % | 98.98 % | 99.44 % | 98.70 % |
| Camera-PrIMuS test, lighting-normalised | 8,768 | 14.5 % | 1.27 % | 1.22 % | 16.7 % | 98.98 % | 99.43 % | 98.69 % |
| synthetic incipits (Verovio 6, markings drawn), seed 11 | 2,941 | 41.1 % † | 6.19 % | **3.49 %** | 52.1 % | 95.62 % | 98.66 % | 94.75 % |
| synthetic incipits, continuation style (measure number, no time signature), seed 12 | 1,000 | 55.0 % † | 10.1 % | **3.78 %** | 54.7 % | 95.44 % | 98.58 % | 94.53 % |

† v1 scored on its in-vocabulary subset (598 / 193 staves). On the continuation set v2 inserted a spurious time signature
in 793 of 1,000 staves, v3 in none.

Per-category error of v3 on the clean test split: notes 0.25 %, barlines 0.95 %, multi-measure rests 0.7 %, time
signatures 0.1 %, key signatures 0.07 %, clefs 0.05 %, rests 0.02 %, grace notes 13.0 %, ties 11.2 % (v2: notes 0.27 %,
barlines 0.99 %, grace notes 12.9 %, ties 10.7 %).

Decoding: on the first 400 validation staves, v1 greedy 0.923 % SER, beam 8 without LM 0.923 %, beam 8 + LM weight 0.1 /
length bonus 0.1 **0.878 %**, weight 0.5 / bonus 0.3 1.101 % — greedy is the default, beam + LM an option.
3-gram LM validation perplexity 19.6 (v2 vocabulary), 19.3 (v1). Reference: the PRIMUS paper reports 0.8 % SER (semantic
encoding) on its own partition of the same corpus.

## Iteration 2 — expressive-marking detector (YOLO11s, 48 classes)

| evaluation | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| validation tiles (3,822 tiles, 33,285 instances; DeepScoresV2 test pages + 10 % of synthetic pages) | 93.4 % | 94.2 % | 95.2 % | 87.8 % |

Weak classes: `tenuto` mAP50 0.72 (thin dash), `ottavaBracket` 0.55 (33 validation instances). Dynamics as words
(`dyn_pp` … `dyn_ff`) ≥ 0.99.

Page level (tiled 1024-px inference + cross-tile NMS, IoU ≥ 0.4, confidence ≥ 0.3), **all pages held out**:

| pages | degradation | precision | recall |
|---|---|---|---|
| 40 synthetic Verovio pages (seed 11) | clean | 98.8 % | 98.2 % |
| same | PhotoAugment 0.4 + normalisation | 98.6 % | 98.2 % |
| same | PhotoAugment 0.8 (blur, motion blur, shadows, texture, JPEG) + normalisation | 99.0 % | 95.2 % |
| 40 real-music pages (Bach / Monteverdi) | clean | 98.6 % | 98.7 % |
| same | PhotoAugment 0.8 + normalisation | 98.7 % | 98.7 % |

Detector v2 (fine-tune on photo-degraded tiles, launched after the augmentation-geometry fix) was stopped
after 5 of 6 epochs: validation mAP50 0.948 → 0.956, mAP50-95 0.856 → 0.879 on the new, harder validation set
(5,578 tiles, half photo-degraded); not evaluated on the held-out pages, so **v1 remains the default detector**.

## Iteration 3 — reading photos (page analysis)

Staff / system / part detection only, 40 synthetic + 40 real-music pages, simulated photos = tilt ±6°, perspective, blur,
lighting, noise, texture, JPEG. "Before" = pipeline of 2026-10-08, "final" = after the binarisation, page-quad plausibility
and short-staff rescue fixes of 2026-10-09.

| pages | staff recall before → final | staff precision | system count acc. before → final | part count acc. before → final | skew error |
|---|---|---|---|---|---|
| synthetic, clean | 100 % → 100 % | 100 % | 100 % → 100 % | 100 % → 100 % | – |
| synthetic, simulated photo | 88.2 % → **96.3 %** | 100 % | 85.0 % → **97.5 %** | 85.0 % → 97.5 % | 0.02° |
| real music, clean | 98.4 % → **100 %** | 100 % | 95.0 % → **100 %** | 100 % | – |
| real music, simulated photo | 86.7 % → **97.6 %** | 100 % | 87.5 % → **100 %** | 95.0 % → 100 % | 0.02° |

With the recognizer in the loop (80 + 80 pages, final pipeline): staff recall 100 % / 98.8 % clean, 96.7 % / 90.7 % photo;
system count 100 % / 98.8 % clean, 97.5 % / 95 % photo (synthetic / real music).

## Full pages — recognition after page analysis (staff level, greedy)

| pages | v1 (2026-10-08 pipeline) | v2 (same) | v2 (current crops, C-major unified) | v3 | **v3, final pipeline** | v3 part level, final |
|---|---|---|---|---|---|---|
| synthetic, clean (669 staves) | 47.5 % | 21.4 % | 16.8 % | 11.9 % | **11.9 %** (PA 94.9 %, RA 88.2 %) | 12.4 % |
| synthetic, simulated photo | 54.8 % | 22.7 % | 17.4 % | 11.6 % | **12.6 %** at 96.7 % staff recall (was 87.3 %) | 15.8 % (was 22.1 %) |
| real music, clean (894–902 staves) | 19.6 % | 16.3 % | 12.2 % | 9.4 % | **9.4 %** (PA 93.2 %, RA 93.2 %) | 10.1 % |
| real music, simulated photo | 27.7 % | 14.3 % | 11.6 % | 9.6 % | **8.3 %** at 90.7 % staff recall (was 81.1 %) | 12.9 % (was 21.4 %) |

(Part level counts the staves page analysis missed, hence larger on photos. v2 → "current crops" isolates the crop offset:
the C-major convention moves the number by < 0.1 points.)

## Iterations 4–5 — single sheet and orchestra → MIDI (final recognizer v3 + detector + LM)

| input | staves → systems → parts | instruments (OCR) | tempo | markings | bar repairs | time |
|---|---|---|---|---|---|---|
| 6-part orchestra, desk photo | 12 → 2 → 6 | Flute, Oboe, Clarinet in Bb (−2), Horn in F (−7), Violin, Cello — all correct | Adagio → 66 | 62 | 0 (v2: 5) | 24 s |
| 6-part orchestra, clean page | 12 → 2 → 6 | all correct | Adagio → 66 | 66 | 1 (v2: 5) | 17 s |
| Bach chorale, desk photo | 8 → 2 → 4 | Soprano, Alto, Tenor (−12), Bass voice | default | 8 (fermatas) | 1 | 18 s |
| Bach chorale, clean page | 8 → 2 → 4 | same | default | 8 | 1 | 20 s |
| flute / clarinet / cello trio, photo | 9 → 3 → 3 | all correct | default | 71 | 5 (v2: 8) | 20 s |
| violin / cello duo, two pages | 24 → 12 → 2 | correct | default | 125 | 0 (padded bars 28 → 2) | 28 s |
| quartet from 4 separate **part sheets** (`assets/examples/quartet_parts/`) | 4 sheets → 4 parts | Alto, Flute, Trombone, Violin — all from the page headers | default | 63 | 0 (10 bars, 2 padded) | 340 s on CPU (GPU busy) |

Every run writes the ensemble MIDI, one MIDI stem per instrument, MusicXML, a SoundFont WAV, the re-engraved score and the
overlay (`output/final_demo_v3/`).

## Iteration 6 — add-ons

| add-on | measurement | result |
|---|---|---|
| tempo from the page (words + metronome marks) | 40 fresh synthetic pages, seed 21 | **36/40** clean (words 18/18, metronome 18/22), 35/40 after photometric degradation 0.6 |
| instrument OCR + transposition | synthetic pages / 6-part desk photo | 6/6 labels; 6/6 instruments with transpositions on the photo |
| part-sheet mode, run with the current code (cancelled at 17 of 20 runs) | 9 pieces / 29 parts clean, 8 pieces / 25 parts photo (seed 31) | clean: mean SER 4.6 %, PA 95.7 %, instruments 97 %, bar counts 9/9; photo (strength 0.8): SER 10.4 %, PA 90.1 %, instruments 88 %, bar counts 7/8 |
| part-sheet mode, last complete run (before header-first OCR and the generator fix) | 10 pieces / 36 parts | clean: SER 3.5 %, PA 97.5 %, instruments 97 %; photo: SER 12.2 %, PA 88.5 %, instruments 78 % |
| measure synchronisation | unit tests + demos above | parts stay aligned bar by bar; 0–5 repairs per demo page |
| grand staff (piano), seed 41, 12 pieces | brace detection / piano identified / SER / bars agree | clean: 100 % / 100 % / 14.2 % / 100 %; photo 0.8: 41.7 % / 41.7 % / 24.4 % / 91.7 % (`output/addons/grand_staff.json`) |
| page analysis, final pipeline (v4: shadow-robust background, binarisation guard), 40 pages each | staff recall / system count | synthetic clean 100 % / 100 %, synthetic photo 96.3 % / 97.5 %, corpus clean 100 % / 100 % (`output/eval_page_analysis_v4/`) |
| beam search + LM, SoundFont audio, re-engraving, humanised performance, MusicXML | see `docs/ITERATIONS.md` | — |

## Iteration 7 — AI musician and symphony mode (`docs/MUSIC_AI.md`)

### Symphony mode — held-out condensed full scores (seed 61, 4 pieces × 16 bars, 12 instruments, 268 staves)

| pipeline | staff → instrument | bar-level pitch F1 | note-onset F1 | parts ending on time |
|---|---|---|---|---|
| previous pipeline (position = part, whole-part sync) | 56.0 % | 0.281 | 0.162 | 0 / 48 |
| + per-system synchronisation | 56.0 % | 0.499 | 0.369 | 36 / 48 |
| + roster alignment (symphony mode) | **99.6 %** | **0.686** | **0.526** | **36 / 48** |

Sources: `output/addons/symphony_vs_previous_pipeline.json`, `output/addons/symphony.json`. The 12 late parts belong to one
piece in 5/4, whose time signature the recogniser reads as a barline.

### Music-theory analysis — Riemenschneider chorale annotations (tuned on 1–10, held out 11–20)

| split | global key | local key | chord root | root + quality | Roman numeral | phrase F1 (no fermata cues) |
|---|---|---|---|---|---|---|
| dev 1–10 | 100 % | 77.1 % | 89.1 % | 88.9 % | 67.8 % | 0.667 |
| **test 11–20, 9 alignable** | **100 %** | **73.6 %** | **85.2 %** | **84.8 %** | **62.0 %** | **0.652** |
| test 11–20, all 10 | 100 % | 67.9 % | 74.1 % | 73.2 % | 53.2 % | 0.571 |

Sources: `output/addons/harmony_dev.json`, `output/addons/harmony_test.json` (chorale 11's annotation is another version: 32 vs. 39 bars).

### AI performer and arranger — held-out chorales 21–40 (`output/addons/music_ai.json`)

| measurement | result |
|---|---|
| style learning, clean (36 runs): aligned notes / tempo R² / dynamics R² | 100 % / 0.988 / 0.969 |
| re-performance with the learned profile vs. the untrained default: onset error, velocity error | **32 ms** vs. 1,193 ms; **0.27** vs. 2.85 |
| same with human-like jitter in the target (8 ms, ±4 velocity) | 41 ms vs. 1,194 ms; 3.16 vs. 4.34 |
| harmonisation (20 chorales): chord root / function agreement with Bach | 45.6 % / 61.4 % |
| harmonisation: parallel fifths/octaves ours vs. Bach; final tonic; dominant before it; voices in SATB range | 0 vs. 4; 100 %; 95 %; 100 % |
| embellishment (5 styles, amount 0.6): per bar; rhythm preserved; added notes in key | 0.36–0.46; 100 %; 100 % |

## Verification (2026-10-09)

All numbers were re-derived from their artifacts; two earlier figures measured on training data (v2 synthetic incipits
3.63 %, detector synthetic pages 98.9 / 98.8) and three without artifacts were withdrawn and replaced by the held-out
measurements above. Details: `RESULTS.md`, section "Verification of the reported numbers".
