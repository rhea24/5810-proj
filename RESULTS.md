# Results log

All numbers on the fixed PRIMUS split (`data/primus_split.json`, seed 1234: 70,142 train / 8,768 val / 8,768 test)
unless stated otherwise.  Metrics: SER = symbol error rate (edit distance / #symbols, lower is better),
SeqER = fraction of sequences with any error, PA / RA / NLA = pitch / rhythm / note-level accuracy of
aligned notes (penalising insertions and deletions).

## Iteration 0 / 1 — heuristic baseline (`src/`, `main.py`)

Projection-profile staff detection, morphological staff removal, connected components, geometric notehead/stem/flag
rules, template-matched clef. Evaluated on the first 1,000 PRIMUS incipits.

| iteration | PA | RA | NLA | SER |
|---|---|---|---|---|
| 0 (baseline) | 22.9 % | 25.2 % | 8.8 % | 89.3 % |
| 1 (RLE staff detection, duration rules, clef template) | 10.1 % | 25.0 % | 2.9 % | 94.1 % |

The heuristic pipeline cannot read key/time signatures, accidentals, rests, beams or dotted rhythms; the
"improved" rules of iteration 1 over-segment beamed groups and hurt pitch accuracy.

## Iteration 2 — CRNN-CTC recognizer v1 (PRIMUS only)

`omr/models/crnn.py`: 4-stage CNN (32-64-128-256), column collapse, 2×BiLSTM(256), CTC over the 1,781-symbol
semantic vocabulary with an auxiliary CTC head on the 758-symbol agnostic vocabulary (weight 0.3).
AdamW 1e-3, cosine schedule, batch 24 width-bucketed, EMA 0.999, mild photo augmentation (strength 0.3).

Validation split (8,768 incipits), greedy CTC decoding, EMA weights:

| epoch | train loss | SER | SeqER | PA | RA | NLA |
|---|---|---|---|---|---|---|
| 0 (after 1 epoch) | 3.33 | 10.12 % | 71.3 % | 87.9 % | 98.1 % | 86.8 % |
| 1 | 0.168 | **1.34 %** | 16.3 % | 98.7 % | 99.6 % | 98.5 % |
| 2 | 0.068 | **0.76 %** | 11.0 % | 99.4 % | 99.8 % | 99.3 % |
| 3 | 0.059 | **0.70 %** | 10.4 % | 99.4 % | 99.9 % | 99.3 % |

_(table grows as `runs/crnn_v1/log.csv` fills; final test-split numbers from `scripts/eval_all.sh`)_

Test split, first 2,000 incipits, epoch-0 checkpoint, greedy decoding: SER 9.67 %, SeqER 69.4 %, PA 88.8 %, RA 98.2 %, NLA 87.7 %
(already 9× fewer symbol errors than the heuristic baseline after one epoch).

**Final v1 (epoch 3) on the test split and beyond** (`scripts/eval_all.sh runs/crnn_v1/best.pt v1`):

| evaluation | n | SER | SeqER | PA | RA | NLA |
|---|---|---|---|---|---|---|
| **PRIMUS test, clean, greedy** | 8,768 | **0.686 %** | 10.2 % | **99.43 %** | **99.85 %** | **99.33 %** |
| PRIMUS test, first 1,000, greedy | 1,000 | 1.14 % | 16.9 % | 99.3 % | 99.9 % | 99.2 % |
| PRIMUS test, first 1,000, beam 8 + 3-gram LM (w 0.5, len 0.3) | 1,000 | 1.38 % | 20.2 % | 99.0 % | 99.7 % | 98.9 % |
| PRIMUS test, photo augmentation 0.6 + normalisation | 8,768 | 1.39 % | 19.8 % | 99.1 % | 99.6 % | 98.8 % |
| Camera-PrIMuS test, raw | 8,768 | 15.5 % | 55.1 % | 84.0 % | 93.2 % | 81.9 % |
| Camera-PrIMuS test, lighting-normalised | 8,768 | 14.5 % | 55.6 % | 84.6 % | 93.9 % | 82.6 % |
| synthetic incipits (Verovio 6, markings drawn), in-vocab, seed-0 set | 2,710 | 31.4 % | 96.4 % | 68.1 % | 77.1 % | 58.3 % |

Beam search / LM effect on the first 400 validation staves (`output/eval_heldout/v1_val400_*.json`): greedy 0.923 % SER;
beam 8 without LM 0.923 %; beam 8 + LM weight 0.1 / length bonus 0.1 **0.878 %**; weight 0.5 / bonus 0.3 1.101 %. The LM gives
a ≈5 % relative gain at a low weight (now the default, 0.1 / 0.1) — the CTC model is already confident, so greedy
decoding remains the fast default and beam+LM is an option. v1 is robust to photometric degradation of PRIMUS-style renders (1.39 % vs 0.69 % clean) but not to the
*geometric* camera distortion of Camera-PrIMuS (14.5 %) nor to the newer engraver with expressive markings (31 %)
it has never seen — exactly the two gaps recognizer v2 trains on.

## Iteration 3 — expressive-marking detector (YOLO11s)

Trained 12 epochs at 1024 px on 16,349 tiles (DeepScoresV2-dense pages + 413 synthetic Verovio pages), validated on 3,822 tiles (dataset at training time; the synthetic tiles were regenerated after the
`PhotoAugment` geometry fix, so `data/yolo_dyn` now holds 16,450 / 3,740 — the detector itself was trained *before* that fix,
when ≈1,100 photo-augmented synthetic training tiles carried shifted boxes; validation tiles are never augmented and were
unaffected). Dynamics letters merged into words (`dyn_mf`, `dyn_pp`, …); flips disabled (hairpin direction, above/below).

Overall (val): precision 93.4 %, recall 94.2 %, mAP50 95.2 %, mAP50-95 87.8 %.

| class | images | instances | P | R | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| all | 3822 | 33285 | 0.934 | 0.941 | 0.952 | 0.878 |
| dyn_p | 438 | 780 | 0.943 | 0.994 | 0.992 | 0.94 |
| dyn_pp | 142 | 218 | 0.973 | 0.998 | 0.995 | 0.968 |
| dyn_ppp | 79 | 169 | 0.97 | 0.959 | 0.989 | 0.98 |
| dyn_pppp | 33 | 42 | 0.819 | 1 | 0.876 | 0.872 |
| dyn_mp | 304 | 471 | 0.995 | 0.933 | 0.992 | 0.962 |
| dyn_mf | 298 | 511 | 0.982 | 0.998 | 0.995 | 0.984 |
| dyn_f | 463 | 1079 | 0.984 | 1 | 0.993 | 0.948 |
| dyn_ff | 215 | 381 | 0.99 | 0.987 | 0.995 | 0.965 |
| dyn_fff | 105 | 163 | 0.97 | 0.995 | 0.983 | 0.963 |
| dyn_ffff | 22 | 40 | 0.849 | 0.9 | 0.95 | 0.928 |
| dyn_sfz | 127 | 241 | 0.975 | 0.996 | 0.994 | 0.99 |
| dyn_sf | 114 | 167 | 0.965 | 1 | 0.995 | 0.977 |
| dyn_fz | 45 | 52 | 0.973 | 1 | 0.995 | 0.993 |
| dyn_fp | 64 | 91 | 0.968 | 0.989 | 0.994 | 0.958 |
| dyn_sfp | 4 | 10 | 0 | 0 | 0.0517 | 0.05 |
| dyn_rfz | 73 | 83 | 0.973 | 1 | 0.995 | 0.994 |
| dyn_sffz | 7 | 13 | 1 | 0.808 | 0.975 | 0.969 |
| dyn_other | 126 | 207 | 0.799 | 0.96 | 0.927 | 0.859 |
| crescendoHairpin | 452 | 853 | 0.982 | 0.971 | 0.993 | 0.942 |
| diminuendoHairpin | 348 | 562 | 0.954 | 0.961 | 0.989 | 0.924 |
| accent | 503 | 2217 | 0.998 | 0.996 | 0.995 | 0.912 |
| staccato | 569 | 4036 | 0.977 | 0.994 | 0.995 | 0.685 |
| tenuto | 291 | 627 | 0.853 | 0.655 | 0.716 | 0.36 |
| marcato | 252 | 802 | 0.978 | 0.999 | 0.983 | 0.889 |
| staccatissimo | 235 | 801 | 0.971 | 0.99 | 0.994 | 0.841 |
| fermata | 404 | 994 | 0.998 | 0.994 | 0.995 | 0.965 |
| trill | 86 | 120 | 0.996 | 1 | 0.995 | 0.942 |
| turn | 48 | 162 | 0.997 | 1 | 0.995 | 0.929 |
| turnInverted | 26 | 35 | 0.983 | 1 | 0.995 | 0.943 |
| mordent | 79 | 228 | 1 | 0.991 | 0.995 | 0.945 |
| arpeggiato | 79 | 145 | 0.917 | 0.986 | 0.99 | 0.799 |
| tremolo | 34 | 108 | 0.998 | 1 | 0.995 | 0.892 |
| repeatDot | 331 | 1892 | 0.988 | 0.993 | 0.994 | 0.717 |
| segno | 101 | 101 | 0.956 | 1 | 0.995 | 0.985 |
| coda | 93 | 93 | 0.992 | 1 | 0.995 | 0.991 |
| tuplet3 | 208 | 790 | 0.969 | 0.996 | 0.993 | 0.984 |
| tuplet6 | 84 | 543 | 0.996 | 0.996 | 0.995 | 0.993 |
| tupletN | 8 | 10 | 0.967 | 1 | 0.995 | 0.946 |
| tupletBracket | 35 | 57 | 0.963 | 0.911 | 0.986 | 0.771 |
| ottavaBracket | 25 | 33 | 0.51 | 0.515 | 0.547 | 0.344 |
| caesura | 66 | 393 | 1 | 0.977 | 0.995 | 0.764 |
| slur | 1134 | 5239 | 0.968 | 0.987 | 0.993 | 0.911 |
| tie | 1868 | 7034 | 0.984 | 0.97 | 0.984 | 0.842 |
| pedalDown | 50 | 154 | 0.947 | 0.922 | 0.985 | 0.952 |
| pedalUp | 74 | 258 | 0.923 | 0.93 | 0.974 | 0.918 |
| upBow | 66 | 151 | 0.99 | 1 | 0.995 | 0.913 |
| downBow | 46 | 129 | 0.995 | 1 | 0.995 | 0.96 |

Weak spots: `tenuto` (mAP50 0.72; thin horizontal dash confused with ledger lines / staff lines) and `ottavaBracket` (0.55; only 33 val instances).

Page-level detection (tiled 1024 px inference + cross-tile NMS, IoU ≥ 0.4, conf ≥ 0.3), exact synthetic ground truth:

| pages (all held out from detector training) | precision | recall |
|---|---|---|
| 40 synthetic Verovio pages, seed 11 (clean) | 98.8 % | 98.2 % |
| 40 real-music corpus pages (Bach / Monteverdi, clean) | 98.6 % | 98.7 % |

(1.1–1.6 s/page on the laptop GPU. An earlier version of this table used 40 seed-0 synthetic pages, 34 of which were
YOLO training pages — withdrawn, see the Verification section.)

Photo robustness (page-level, photometric degradation only so boxes stay valid, after the pipeline's background normalisation):

| degradation (`output/eval_heldout/detector_*.json`) | synthetic pages, seed 11: precision / recall | real-music pages: precision / recall |
|---|---|---|
| PhotoAugment 0.4 (mild blur / noise / lighting / JPEG) | 98.6 % / 98.2 % | — |
| PhotoAugment 0.8 (strong blur / motion blur / shadows / texture / JPEG) | 99.0 % / 95.2 % | 98.7 % / 98.7 % |

Under strong degradation the misses are mostly `tenuto` dashes (24 of 97) and ties (15); precision stays at 99 %.

End-to-end check (`omr.inference.full`) on a synthetic flute / clarinet / cello page and its simulated desk photo:
page corners rectified, 9 staves → 3 systems → 3 parts, 71–74 markings associated, instruments read by OCR
(Violoncello → Cello, Flute, "Clarinet in Bb" → Clarinet transposed −2) on both the clean page and the photo.

## Add-ons measured so far

* Tempo OCR (`omr/inference/tempo.py`, `scripts/check_tempo_ocr.py`, 40 freshly rendered pages, seed 21,
  `output/addons/tempo_ocr_v2.json`): **36/40** correct BPM on clean pages (tempo words 18/18, metronome marks 18/22),
  35/40 after photometric degradation 0.6 (first version, `tempo_ocr.json`: 35/40 and 34/40; the quarter-note glyph
  misread as an eighth no longer halves the tempo, and a digits-only OCR pass backs up the text pass). The remaining
  misses are metronome marks whose digits the renderer overdraws with notes from the staff below — unreadable by eye too.
* Instrument OCR: 6/6 labels (full names and abbreviations) on synthetic pages; transposition correct from a blurred desk photo.
* Part-sheet mode (`scripts/eval_part_sheets.py`, synthetic multi-part pieces rendered as the players' separate sheets, seed 31,
  recognizer v3, CPU): last complete run (10 pieces / 36 parts, before header-first OCR and the generator's multirest fix)
  clean mean SER 3.5 %, PA 97.5 %, instruments 97 %; simulated photos (strength 0.8) SER 12.2 %, PA 88.5 %, instruments 78 %.
  Run with the current code, cancelled at 17 of 20 runs: clean (9 pieces / 29 parts) SER 4.6 %, PA 95.7 %, instruments 97 %,
  bar counts 9/9; photo (8 pieces / 25 parts) SER 10.4 %, PA 90.1 %, instruments 88 %, bar counts 7/8.
* Measure synchronisation: unit-tested on missed/spurious barlines, dropped beats and pick-up bars; each part is first
  fitted to the bar count implied by its total duration so a part with spurious barlines cannot inflate the ensemble.
* Multi-page: a two-page violin/cello duo (`assets/examples/duo_page1/2.png`, 24 staves, 12 systems) is read as one piece
  with 2 parts; stems, ensemble MIDI, MusicXML and re-engraving produced.
* First end-to-end orchestra run (`assets/examples/orchestra6_photo.jpg`, 6 parts photographed on a desk, epoch-1 recognizer;
  superseded by the v2 reruns below): page
  rectified, 12 staves → 2 systems → 6 parts; all six instruments identified by OCR (Flute, Oboe, Clarinet in Bb −2,
  Horn in F −7, Violin, Violoncello) after unifying staff extents per system; tempo word "Adagio" read (66 BPM);
  one ensemble MIDI + 6 instrument stems + SoundFont WAV in 43 s on the
  laptop GPU shared with training; 8 bars synchronised across the parts (7 barline repairs).

## Iteration 4 — recognizer v2: Camera-PrIMuS + synthetic data + extended vocabulary

v1 (epoch 3) fine-tuned on 118,314 staves per epoch (70,142 PRIMUS + 35,071 Camera-PrIMuS + 13,101 synthetic incipits),
2,287-token vocabulary (repeat / double / final barlines, rare pitch–duration combinations), `PhotoAugment(0.6)`,
AdamW 4e-4 cosine over 6 epochs, EMA. PRIMUS validation split (clean) per epoch:

| epoch | train loss | SER | SeqER | PA | RA | NLA |
|---|---|---|---|---|---|---|
| 0 | 0.544 | 0.696 % | 10.8 % | 99.50 % | 99.82 % | 99.37 % |
| 1 | 0.156 | 0.628 % | 9.9 % | 99.56 % | 99.85 % | 99.45 % |
| 2 | 0.117 | 0.575 % | 9.3 % | 99.59 % | 99.87 % | 99.51 % |
| 3 | 0.095 | 0.557 % | 9.1 % | 99.62 % | 99.88 % | 99.54 % |
| 4 | 0.082 | 0.540 % | 8.9 % | 99.63 % | 99.89 % | 99.56 % |
| 5 | 0.075 | **0.536 %** | 8.8 % | 99.63 % | 99.89 % | 99.56 % |

Final v2 = epoch 5 (`runs/crnn_v2/best.pt`). **Test split and robustness, v1 → v2** (`output/eval_v2/`):

| evaluation | n | v1 SER | **v2 SER** | v2 SeqER | v2 PA | v2 RA | v2 NLA |
|---|---|---|---|---|---|---|---|
| PRIMUS test, clean, greedy | 8,768 | 0.686 % | **0.564 %** | 9.0 % | 99.59 % | 99.88 % | 99.51 % |
| PRIMUS test, first 1,000, beam 8 + LM (0.1 / 0.1) | 1,000 | 1.38 % | 1.01 % | 16.5 % | 99.43 % | 99.90 % | 99.35 % |
| PRIMUS test, photo augmentation 0.6 + normalisation | 8,768 | 1.39 % | **0.77 %** | 13.0 % | 99.56 % | 99.84 % | 99.44 % |
| Camera-PrIMuS test, raw | 8,768 | 15.5 % | **1.27 %** | 16.9 % | 98.95 % | 99.41 % | 98.64 % |
| Camera-PrIMuS test, lighting-normalised | 8,768 | 14.5 % | **1.27 %** | 17.1 % | 98.96 % | 99.40 % | 98.64 % |
| synthetic incipits (seed-0 set) | — | 31.4 % | *withdrawn — see note* | | | | |
| synthetic pages, staff level (clean) | 669 | 47.5 % | **21.4 %** | 98.4 % | 85.7 % | 86.2 % | 75.4 % |

v2 is better everywhere: 18 % fewer errors on clean scans, 11× fewer on camera photos. **Note:** the v2 "synthetic incipits
3.63 %" that stood in this row was measured on the first 3,000 entries of `data/synth_incipits/index.json`, i.e. v2's own
training data, and is withdrawn; v1 and v2 are re-measured on held-out synthetic sets (new generator seeds) in the
Verification section at the end of this file. The clean-page staff-level number (21 %) is still far above the
single-staff number on the same engraver, so page crops remain the main gap (see the per-page analysis below).

Per-category errors of v2 on the clean test split (1,180 errors in ≈209 k symbols): notes 0.27 % (351 pitch
substitutions, mostly one step in rare clef / ledger contexts), barlines 0.99 % (104 missed, 218 spurious), grace notes
12.9 % (duration confused with the main note), ties 10.7 % (thin curves), multi-rests 0.72 %, time signatures 0.10 %,
key signatures 0.07 %, clefs 0.05 %, rests 0.02 %. The worst staves are alto/tenor-clef pieces with a mid-staff clef
change where the model keeps reading in the previous clef.

## Iteration 4b — recognizer v3: continuation-style synthetic staves (page-crop gap)

v3 continues v2 for 3 epochs (AdamW 2e-4 cosine, batch 24, EMA, `PhotoAugment(0.6)`) on 100,920 staves per epoch —
70,142 PRIMUS + 17,535 Camera-PrIMuS (25 %, train ids) + 13,243 new synthetic incipits (`data/synth_incipits_v3`,
seed 0: 46 % rendered as continuation systems with a measure number and no time signature, no key token for C major,
crops starting 0.6 staff spaces before the clef). PRIMUS validation split per epoch (greedy, EMA):

| epoch | train loss | SER | SeqER | PA | RA | NLA |
|---|---|---|---|---|---|---|
| 0 | 0.094 | 0.530 % | 8.7 % | 99.64 % | 99.89 % | 99.57 % |
| 1 | 0.078 | 0.519 % | 8.5 % | 99.64 % | 99.90 % | 99.57 % |
| 2 | 0.068 | **0.514 %** | 8.3 % | 99.64 % | 99.90 % | 99.58 % |

Final v3 = epoch 2 (`runs/crnn_v3/best.pt`, vocabulary `semantic_v2`, LM `lm_semantic_v2`). **Test split and
robustness, v1 → v2 → v3** (`output/eval_v3/`; every synthetic set is held out, `keySignature-CM` ignored on synthetic
ground truth):

| evaluation | n | v1 SER | v2 SER | **v3 SER** | v3 SeqER | v3 PA | v3 RA | v3 NLA |
|---|---|---|---|---|---|---|---|---|
| PRIMUS test, clean, greedy | 8,768 | 0.686 % | 0.564 % | **0.543 %** | 8.8 % | 99.61 % | 99.88 % | 99.53 % |
| PRIMUS test, first 1,000, beam 8 + LM (0.1 / 0.1) | 1,000 | 1.38 % | 1.01 % | 1.00 % | 16.0 % | 99.41 % | 99.90 % | 99.34 % |
| PRIMUS test, photo augmentation 0.6 + normalisation | 8,768 | 1.39 % | 0.77 % | **0.69 %** | 11.5 % | 99.58 % | 99.84 % | 99.47 % |
| Camera-PrIMuS test, raw | 8,768 | 15.5 % | 1.27 % | **1.21 %** | 16.7 % | 98.98 % | 99.44 % | 98.70 % |
| Camera-PrIMuS test, lighting-normalised | 8,768 | 14.5 % | 1.27 % | 1.22 % | 16.7 % | 98.98 % | 99.43 % | 98.69 % |
| synthetic incipits, held-out seed 11 | 2,941 | 41.1 % † | 6.19 % | **3.49 %** | 52.1 % | 95.62 % | 98.66 % | 94.75 % |
| synthetic incipits, continuation style, held-out seed 12 | 1,000 | 55.0 % † | 10.1 % | **3.78 %** | 54.7 % | 95.44 % | 98.58 % | 94.53 % |
| synthetic pages, staff level, clean (current page pipeline) | 669 | 43.5 % | 16.8 % | **11.9 %** | — | 94.90 % | 88.24 % | 84.77 % |
| real-music pages, staff level, clean | 894 | 17.2 % | 12.2 % | **9.4 %** | — | 93.17 % | 93.26 % | 89.59 % |

† v1 on its in-vocabulary subset (598 / 193 staves). The continuation-style set shows the fix directly: v2 inserted a
spurious time signature in 793 of 1,000 staves, v3 in none. v3 also edges out v2 everywhere else (clean test 0.564 →
0.543 %, photo 0.77 → 0.69 %, camera 1.27 → 1.21 %) although it saw only a quarter of Camera-PrIMuS per epoch.
Per-category on the clean test: notes 0.25 %, barlines 0.95 %, grace notes 13.0 %, ties 11.2 % — grace notes and ties
remain the weak symbols.

## Full-page pipeline (synthetic pages, real corpus pages, simulated photos)

### Page analysis (staff / system / part detection, independent of the recognizer)

| pages (40 each) | staff recall | staff precision | system-count acc. | part-count acc. | skew error |
|---|---|---|---|---|---|
| synthetic, clean | 100.0 % | 100.0 % | 100.0 % | 100.0 % | – |
| synthetic, simulated photo (tilt ±6°, blur, lighting, noise) | 88.2 % | 100.0 % | 85.0 % | 85.0 % | 0.59° |
| real music (Bach / Monteverdi), clean | 98.4 % | 100.0 % | 95.0 % | 100.0 % | – |
| real music, simulated photo | 86.7 % | 100.0 % | 87.5 % | 95.0 % | 0.19° |

**Page analysis after the three fixes of 2026-10-09** (`output/eval_page_analysis_v2/`, same 40 + 40 pages): global
binarisation threshold clamped below the paper texture (sparse part sheets had turned into noise), page-quad rectification
only for plausible sheet quadrilaterals (a lighting gradient had produced a bogus quad that cut the music off), and a
second staff-line pass at a lower run threshold for short final systems whose blurred lines break up:

| pages | staff recall | staff precision | system count | part count | skew error |
|---|---|---|---|---|---|
| synthetic, clean | 100 % | 100 % | 100 % | 100 % | – |
| synthetic, simulated photo | 88.2 → **96.3 %** | 100 % | 85.0 → **97.5 %** | 85.0 → 97.5 % | 0.02° |
| real music, clean | 98.4 → **100 %** | 100 % | 95.0 → **100 %** | 100 % | – |
| real music, simulated photo | 86.7 → **97.6 %** | 100 % | 87.5 → **100 %** | 95.0 → 100 % | 0.02° |

(The photo simulation is stochastic, so single-run recall moves by ≈ ±3 points; the gains here are far larger. The fixes
were found through the part-sheet mode — two staves on a mostly empty, textured page — and carry over to score pages.)

(final detector code, `output/eval_page_analysis/`; an earlier pass with the same code gave 87.1 % / 89.8 % photo recall and
0.04° skew error with different random degradations). Precision stays at 100 % on photos: the misses are staves whose
lines break into pieces shorter than the run-length criterion under heavy blur, which the recogniser-side evaluation
then counts as missing bars.

### Page recognition, v1 → v2 (staff level, after page analysis, greedy)

| pages (40 each) | v1 SER | **v2 SER** | v2 PA | v2 RA | v2 part-level SER | staves found |
|---|---|---|---|---|---|---|
| synthetic, clean (dynamics / hairpins / articulations drawn) | 47.5 % | **21.4 %** | 85.7 % | 86.2 % | 21.4 % | 100 % |
| synthetic, simulated photo | 54.8 % | **22.7 %** | 84.2 % | 85.3 % | 41.0 % | 80.6 % |
| real music (Bach chorales, Monteverdi), clean | 19.6 % | **16.3 %** | 88.3 % | 92.3 % | 16.1 % | 97.9 % |
| real music, simulated photo | 27.7 % | **14.3 %** | 90.7 % | 93.6 % | 21.6 % | 84.5 % |

(part-level SER on photos also counts the staves that page analysis missed, hence the larger part-level numbers.)

**Re-measured 2026-10-09 with the current page pipeline** (staff crops start 0.6 staff spaces before the clef, the
convention v3 trains on; `keySignature-CM` ignored on both sides; `output/eval_heldout/<model>_<pages>.json`). These rows
are the reference for v3:

| pages | staves | v1 staff SER | v2 staff SER | **v3 staff SER** | v3 PA | v3 RA | v3 part SER | staff recall |
|---|---|---|---|---|---|---|---|---|
| synthetic, clean | 669 | 43.5 % | 16.8 % | **11.9 %** | 94.9 % | 88.2 % | 12.4 % | 100 % |
| synthetic, simulated photo | 570–584 | 50.9 % | 17.4 % | **11.6 %** | 95.7 % | 88.8 % | 22.1 % | 85–87 % |
| real music, clean | 894 | 17.2 % | 12.2 % | **9.4 %** | 93.2 % | 93.3 % | 10.2 % | 97.9 % |
| real music, simulated photo | 740–790 | 22.4 % | 11.6 % | **9.6 %** | 93.5 % | 93.0 % | 21.4 % | 81–87 % |

(v3 numbers from `output/eval_v3/`. The photo simulation is stochastic, so the matched-staff counts and the staff
recall vary a little between runs; the clean rows are deterministic.)

**v3 with the final page pipeline** (binarisation / page-quad / short-staff fixes, `output/eval_v3_pages2/`, 80 + 80 pages):
clean unchanged (11.9 % / 9.4 %, real-music staff recall 97.9 → 98.8 %); simulated photos: synthetic staff recall
87.3 → **96.7 %** and system count 85 → 97.5 %, part-level SER 22.1 → **15.8 %** (staff-level 12.6 % because the harder,
previously missed staves are now scored); real music staff recall 81.1 → **90.7 %**, system count 85 → 95 %, staff-level
SER 9.6 → **8.3 %**, part-level 21.4 → **12.9 %**.
v2 halves the page-level error, yet the staff-level error on pages (14–23 %) is still far above the single-staff error on
the same engraver (6.2 % held out, Verification section). Per-category analysis of v2 on 103 staff crops from 12 synthetic pages (SER 21.5 %):
**60 spurious time signatures** (only 24 staves carry one — continuation systems start with clef + key only, and carry a
measure number above the first bar, which the model has never seen), **26 clef substitutions** (bass clef read as a C
clef, after which every pitch of the staff is wrong: 411 note substitutions), ties 22, grace notes 16, rests 15.
Every training staff (PRIMUS and our synthetic incipits) begins with clef + key + time and no measure number — a pure
training-distribution gap, fixed in recognizer **v3** by rendering continuation-style synthetic staves (measure number,
no time signature) and following the PRIMUS convention of no key token for C major.

### Demo reruns with the final recognizer (v3) + detector + LM (`output/final_demo_v3/`; v2 runs in `output/final_demo/`)

| input | staves → systems → parts | instruments (OCR) | tempo | markings | bar repairs v2 → v3 | time (v3) |
|---|---|---|---|---|---|---|
| 6-part orchestra, desk photo | 12 → 2 → 6 | Flute, Oboe, Clarinet in Bb (−2), Horn in F (−7), Violin, Cello — all correct | Adagio → 66 | 62 | 5 → **0** | 24 s |
| 6-part orchestra, clean page | 12 → 2 → 6 | all correct | Adagio → 66 | 66 | 5 → 1 | 17 s |
| Bach chorale, desk photo | 8 → 2 → 4 | Soprano, Alto, Tenor (−12), Bass voice | default | 8 (fermatas) | 1 → 1 | 18 s |
| Bach chorale, clean page | 8 → 2 → 4 | same | default | 8 | 1 → 1 | 20 s |
| flute / clarinet / cello trio, photo | 9 → 3 → 3 | all correct | default | 71 | 8 → 5 | 20 s |
| violin / cello duo, two pages | 24 → 12 → 2 | correct | default | 125 | 0 → 0 (padded bars 28 → 2) | 28 s |
| quartet from 4 separate part sheets (`assets/examples/quartet_parts/`, v3 only) | 4 sheets → 4 parts | Alto, Flute, Trombone, Violin — all from the page headers | default | 63 | 0 (10 bars, 2 padded) | 340 s on CPU while the GPU trained |

Instruments, tempo and marking counts are identical between v2 and v3; v3 needs fewer barline repairs and far less bar
padding because it no longer hallucinates time signatures at continuation staves.
Each run produced the ensemble MIDI, one MIDI stem per instrument, MusicXML, a SoundFont WAV, the re-engraved score and
the overlay (31 MIDI files in total).

### Earlier: page recognition with the **v1 recognizer (epoch 3, PRIMUS only)**

| pages | staff-level SER | PA | RA | part-level SER |
|---|---|---|---|---|
| synthetic, clean (dynamics / hairpins / articulations drawn) | 47.5 % | 53.9 % | 72.3 % | 48.2 % |
| synthetic, photo | 54.8 % | 42.6 % | 67.9 % | 59.6 % |
| real music (Bach chorales, Monteverdi), clean | 19.6 % | 84.0 % | 91.5 % | 19.6 % |
| real music, photo | 27.7 % | 72.9 % | 87.2 % | 32.0 % |

These are the *before* numbers for recognizer v2 (same engraver as these pages, markings drawn but unlabelled,
Camera-PrIMuS). Earlier preliminary numbers with the epoch-1 checkpoint:

| input | staff recall / precision | staff-level SER | PA | RA |
|---|---|---|---|---|
| 8 real-music pages (Bach chorales, 108 staves, no dynamics) | 100 % / 100 % | 13.9 % | 92.1 % | 92.8 % |
| synthetic flute/clarinet/cello page (3 parts, dynamics drawn) | 9/9 staves | 53 % (part level) | 54 % | 54 % |

The gap to the 1.3 % staff-level SER on PRIMUS is a *domain* gap, not a page-analysis failure (every staff was found):
PRIMUS incipits were engraved with Verovio 2.0 (2017) while these pages use Verovio 6.3, and the recognizer has never
seen dynamics/hairpins/articulations. Recognizer v2 trains on 13 k incipits rendered exactly like these pages (same
engraver, markings drawn but not labelled) and on Camera-PrIMuS; its effect is measured by the same evaluation.
Measure synchronisation keeps the three parts aligned regardless (20 bars, 5 barline repairs on this page).

## Verification of the reported numbers (2026-10-09)

Every number in this file was re-derived from its artifact: `output/eval_v1/*.json`, `output/eval_v2/*.json`
(the SER of each recognizer evaluation recomputes exactly from the stored per-category substitution / deletion /
insertion counts), `runs/crnn_v1/log.csv`, `runs/crnn_v2/log.csv` (per-epoch validation: EMA weights, greedy decoding),
`runs/yolo_dyn_v1/results.csv`, `output/eval_page_analysis/*.json`, `output/quick_v1e0/*.json`, `output/baseline/`,
`output/final_demo/*.json`. Data hygiene checked in code: the PRIMUS split is disjoint (70,142 / 8,768 / 8,768, no id in
two splits, Camera-PrIMuS uses the same ids), `train_recognizer.build_loaders` keeps only *train* ids of the
Camera-PrIMuS extra data, the n-gram LM is built from the train split (+ seed-0 synthetic), the DeepScoresV2 tiles use the
dataset's own page-level train/test partition, and the real-music corpus pages were never used for any training.

Findings and corrections:

1. **v2 "synthetic incipits 3.63 %"** was measured on v2's own training file → withdrawn (v1's 31.4 % on the same
   set is a valid held-out number because v1 never saw synthetic data). Both models are re-measured on
   `data/synth_incipits_test` (seed 11, standard incipits) and `data/synth_incipits_test_cont` (seed 12, continuation
   style: measure number, no time signature) — see the table below.
2. **Detector page-level "98.9 % / 98.8 %" and "97.9 % / 95.9 %" (synthetic pages)**: 34 of the 40 evaluated pages were
   YOLO training pages → withdrawn; the real-music corpus number (98.6 % / 98.7 %) is held out and stands. Re-measured
   on `data/synth_pages_test` (seed 11, 40 new pages): 98.8 % / 98.2 % clean.
3. **Detector photo robustness "99.2 % / 98.4 %" (0.4) and "97.8 % / 97.7 %" (0.8)** had no artifact on disk →
   withdrawn, re-measured on the held-out pages: 98.6 % / 98.2 % (0.4) and 99.0 % / 95.2 % (0.8); real-music pages
   98.7 % / 98.7 % at 0.8.
4. **Tempo OCR "13/16"** was a console check → re-measured with `scripts/check_tempo_ocr.py` (seed 21,
   `output/addons/tempo_ocr.json`): 35/40 clean (words 18/18, metronome marks 17/22), 34/40 photo 0.6.
5. The comparison with the PRIMUS paper in `docs/ITERATIONS.md` was wrong (it claimed ≈ 1.2–1.5 %); the paper reports
   0.8 % SER with the semantic encoding.
6. Detector tile counts: 16,349 / 3,822 at training time; the synthetic tiles were regenerated after the augmentation
   fix (now 16,450 / 3,740). The detector was trained before that fix (caveat noted in iteration 3).
7. Synthetic ground truth and the C-major token: PRIMUS writes no key token for C major (8 of 87,678 incipits carry
   `keySignature-CM`); the seed-0 generator wrote one (1,025 of 13,153), the current generator does not. All synthetic
   evaluations now drop `keySignature-CM` from prediction and ground truth (`--ignore-tokens`), so v1 / v2 / v3 are
   scored under one convention; `scripts/eval_all.sh` was updated accordingly.

Everything else (PRIMUS test / validation, Camera-PrIMuS, photo augmentation, beam + LM, page analysis, page-level
recognition on synthetic and real-music pages, detector validation mAP, demo runs) is confirmed as reported.
The withdrawn artifacts were renamed `output/eval_v*/synth_incipits_TRAININGDATA_withdrawn.json` and
`output/eval_v*/detector_synth*_TRAINPAGES_withdrawn.json` so they cannot be mistaken for test numbers;
`output/eval_summary.md` was regenerated.

### Held-out re-measurements (`output/eval_heldout/`, CPU while the GPU trained v3; v3 column from `output/eval_v3/`)

| evaluation | n | v1 | v2 | **v3** |
|---|---|---|---|---|
| synthetic incipits, held-out seed 11, greedy, SER | 2,941 (v1: 598 in-vocab) | 41.1 % | 6.19 % | **3.49 %** |
| synthetic incipits, continuation style (measure number, no time signature), held-out seed 12, SER | 1,000 (v1: 193) | 55.0 % | 10.1 % (793 spurious time signatures) | **3.78 %** (none) |
| synthetic pages, clean, staff-level SER (current page pipeline, C-major convention unified) | 669 | 43.5 % | 16.8 % | **11.9 %** |
| synthetic pages, simulated photo | 570–647 | 50.9 % | 17.4 % | **11.6 %** (final page pipeline: 12.6 % at 96.7 % staff recall, part level 15.8 %) |
| real-music pages, clean | 894 | 17.2 % | 12.2 % | **9.4 %** |
| real-music pages, simulated photo | 740–828 | 22.4 % | 11.6 % | **9.6 %** (final page pipeline: 8.3 % at 90.7 % staff recall, part level 12.9 %) |
| first 400 validation staves, v1: greedy / beam 8 / beam 8 + LM 0.1 / beam 8 + LM 0.5 | 400 | 0.923 % / 0.923 % / 0.878 % / 1.101 % | — | — |

The page rows replace the 2026-10-08 page tables as the reference for v3: since then the staff crops start 0.6 staff
spaces before the clef (v3 training convention) and `keySignature-CM` is ignored, which together lower every number
(synthetic clean 21.4 → 16.8 % for v2). A/B run (`output/eval_heldout/v2_pages_clean_noign.json`): with the current
crops but `keySignature-CM` still counted, v2 scores 16.75 % — the whole change comes from the crop offset; the
C-major convention moves the number by less than 0.1 points (16.75 → 16.82 %).

The held-out v2 number (6.2 %) replaces the withdrawn 3.6 %: v2 memorised part of its synthetic training set. v1 is
scored only on the incipits whose tokens exist in its 1,781-symbol vocabulary (no repeat barlines etc.), so its subset
is smaller and easier; the seed-11 set also comes from the current generator (tempo marks above the staff, crops
starting 0.6 staff spaces before the clef), which v2 never saw and v3 trains on.

| detector, held-out synthetic pages (seed 11) | precision | recall |
|---|---|---|
| clean | 98.8 % | 98.2 % |
| PhotoAugment 0.4 + normalisation | 98.6 % | 98.2 % |
| PhotoAugment 0.8 + normalisation | 99.0 % | 95.2 % |
| real-music pages, PhotoAugment 0.8 + normalisation | 98.7 % | 98.7 % |


---

## Iteration 7 — AI musician and symphony mode (2026-10-15)

Methods in `docs/MUSIC_AI.md`; the tables are in `metrics/METRICS.md` (section "Iteration 7"). All measured on held-out
material: synthetic condensed full scores from generator seed 61 (never used before), chorales 11–20 of the
Riemenschneider annotations (1–10 were used to set the analyser's parameters), chorales 21–40 for the performer and
arranger (41–60 were used to develop the per-beat harmonic rhythm).

* Symphony mode: staff → instrument 56.0 % → **99.6 %** (268 staves), bar-level pitch F1 0.281 → **0.686**, note-onset F1
  0.162 → 0.526, parts ending on time 0/48 → 36/48. Ablation: per-system synchronisation alone gives 0.499 / 0.369 /
  36 of 48 (timing), roster alignment adds the instrument identity. Artifacts `output/addons/symphony.json`,
  `output/addons/symphony_vs_previous_pipeline.json`.
* Analysis vs. expert Roman-numeral annotations (test, 9 alignable chorales): global key 100 %, local key 73.6 %, chord
  root 85.2 %, root + quality 84.8 %, Roman numeral 62.0 %, phrase F1 0.652 without fermata cues (all 10: 74.1 % root,
  53.2 % Roman numeral; chorale 11's annotation describes a 32-bar version of a 39-bar score). Two test annotations are of
  transposed versions; the evaluation estimates and undoes the transposition from the bass notes.
* Style learning (36 runs per condition): a profile learned from a MIDI performance re-performs it with 32 ms mean onset
  error and 0.27 velocity error (untrained default 1,193 ms / 2.85); with human-like jitter 41 ms / 3.16.
  Two estimation bugs were found by this evaluation and fixed before the final run: fermata holds were estimated before
  the tempo rules (holds absorbed the cadential slowing: 2.08 instead of 1.8, 2.7 s drift per chorale), and an
  unidentifiable dynamic-range weight was reset without correcting the intercept (+6 velocity on every note).
* Harmonisation of 20 chorale melodies: 0 parallel fifths/octaves (Bach's own settings: 4), final tonic 100 %, dominant
  before it 95 % (75 % with the earlier half-bar harmonic rhythm), voices in SATB range 100 %, chord-root / function
  agreement with Bach 45.6 % / 61.4 % (40.4 % / 55.4 % before the per-beat rhythm).
* Embellishment: 0.36–0.46 embellishments per bar at amount 0.6, rhythm and key preserved in 100 % of cases.
* Example outputs (all with performance MIDI, stems, audio, analysis and player): `output/final_demo_ai/`
  (`bash scripts/run_ai_demos.sh`): two-movement symphony (13 and 11 hidden staves found, exactly as rendered), Bach
  desk photo performed from a verbal direction, a PRIMUS staff embellished and harmonised (classical piano, jazz trio),
  the 6-part orchestra with practice tracks, reduction and a clarinet part rewritten for alto saxophone, a Haydn
  quartet from the music21 corpus, and a learned personal style applied to a second chorale.
