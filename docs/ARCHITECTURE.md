# Architecture and data flow

```
                      ┌──────────────────────── omr/inference/full.py : OMRSystem ────────────────────────┐
 image(s) ──▶ page.py: analyze()                                                                          │
              ├─ detect_page_quad / rectify_page      sheet on a desk → rectified page                     │
              ├─ recognize.normalize_background       lighting flattened, contrast restored               │
              ├─ estimate_skew / rotate_image         staff lines horizontal                              │
              ├─ keystone_correct                     converging lines → parallel                         │
              ├─ detect_staff_lines / group_staves    5-line staves from long ink runs                    │
              ├─ group_systems / unify_system_extents staves → systems, one left edge per system          │
              ├─ track_extents                        staff lines followed to their true ends             │
              └─ crop_boxes                           content-aware staff crops (no bracket)              │
          ──▶ page.py: recognize()                                                                        │
              └─ recognize.StaffRecognizer            CRNN-CTC (+ optional n-gram beam) → tokens + x       │
                 postprocess.rescore_ties             tie thresholds chosen on validation                 │
                 clefs.check_page, accidentals        opening-clef check, accidentals carried in the bar  │
          ──▶ dynamics.MarkingDetector.detect         YOLO11 tiles → boxes (dynamics, hairpins, …)        │
              dynamics.associate_markings             boxes → tokens inserted at the right notes          │
              fermata.assign_by_side / fuse           a fermata goes to the staff it stands over          │
          ──▶ page.merge_part_tokens                  staves of a part across systems/pages → one stream  │
          ──▶ instruments.identify_instruments        OCR labels → GM program, transposition              │
              instruments.infer_transpositions_from_keys   fallback from key-signature offsets            │
              tempo.detect_tempo                      "Allegro", "♩ = 96" → BPM                           │
          ──▶ inference/symphony.condensed_streams     systems → roster (DP alignment when condensed),      │
              symphony.sync_system                    bars synchronised system by system, tempo changes   │
          ──▶ music/semantic.parse_sequence           tokens → Event objects                               │
              music/sync.synchronize_parts            bar repair + alignment across parts                 │
          ──▶ music/studio.produce                    the music layer (also for MusicXML / MIDI input):    │
              music/timeline.build_timeline           all parts on one clock: bar map, tempo, fermatas      │
              music/analysis.analyze                  key, Roman numerals, cadences, phrases, melody, tension │
              music/performance.perform               AI performer: styles / words / learned profile          │
              music/arrange.*                         embellish, harmonize, piano_reduction, transpose      │
              music/timeline.write_performance_midi   conductor track + one track per part, stems, minus-one │
              music/player.write_player               HTML: the score follows the audio                    │
              music/musicxml.write_musicxml           MusicXML (music21)                                  │
              music/audio.render_best                 WAV (SoundFont via tinysoundfont, or built-in)      │
              music/render.score_to_png               re-engraving with Verovio                           │
              page.draw_overlay                       staves / systems / detections / confidence ticks    │
              postprocess.review_queue                staves ranked by the chance of an audible error     │
                                                                                                          │
 outputs: x.mid, x_partN_<Instrument>.mid, x.musicxml, x.wav, x_rerender*.png, x_overlay.png, x.json ──────┘
```

## Packages

| module | responsibility | key functions / classes |
|---|---|---|
| `omr/data/primus.py` | dataset indexing, splits, image prep, `StaffDataset`, width-bucketed batching | `build_index`, `make_split`, `BucketBatchSampler`, `collate_staffs` |
| `omr/data/vocab.py` | closed token vocabularies with CTC blank at 0 | `Vocab` |
| `omr/data/augment.py` | photo-realistic augmentation (photometric only when `geometry=False`) | `PhotoAugment` |
| `omr/data/synth.py` | random well-formed music → MEI → Verovio SVG → PNG with exact ground truth | `random_piece`, `render_incipit`, `render_pages` |
| `omr/data/corpus.py` | music21 corpus (Bach chorales, …) → the same renderer | `piece_from_music21`, `corpus_pieces` |
| `omr/data/marking_classes.py` | detector class list, DeepScores mapping, letter→word merging | `CLASS_NAMES`, `merge_dynamic_letters` |
| `omr/models/crnn.py` | CRNN-CTC recognizer, greedy / beam decoding; the output layer is built from note parts by `scripts/model_iters/it11_head.py` and stored multiplied out | `CRNN`, `ctc_greedy_decode_with_conf`, `ctc_beam_search` |
| `omr/models/ngram.py` | Witten-Bell token n-gram LM for shallow fusion | `TokenNGram` |
| `omr/train/train_recognizer.py` | training loop (AMP, EMA, bucketing, resume, head transfer, OOM-safe validation) | `main`, `load_model`, `evaluate` |
| `omr/train/train_detector.py` | YOLO11 training wrapper (flips off) | `main` |
| `omr/inference/recognize.py` | lighting normalisation, staff recognition with confidences and x-positions | `normalize_background`, `StaffRecognizer` |
| `omr/inference/page.py` | page analysis (above), brace detection for grand staves, overlays | `PagePipeline`, `detect_braces`, `draw_overlay` |
| `omr/inference/dynamics.py` | tiled detection + NMS, association to tokens | `MarkingDetector`, `associate_markings` |
| `omr/inference/fermata.py` | fermatas assigned to the staff they stand over and reconciled with the reader's | `assign_by_side`, `fuse` |
| `omr/inference/postprocess.py` | tie rescoring; the review list (chance of an audible error per staff) | `rescore_ties`, `review_queue` |
| `omr/inference/clefs.py`, `accidentals.py` | opening-clef check with a small classifier; accidentals carried through the bar | `check_page`, `carry_accidentals` |
| `omr/inference/instruments.py` | OCR, instrument table, transposition rules | `identify_instruments`, `match_instrument` |
| `omr/inference/tempo.py` | tempo words / metronome marks | `detect_tempo`, `parse_tempo_text` |
| `omr/inference/full.py` | end-to-end orchestration and export; score layout (pages of one score) or part-sheet layout (one sheet set per instrument) | `OMRSystem.transcribe`, `OMRSystem.transcribe_parts`, `OMRSystem.export` |
| `omr/music/semantic.py` | token grammar → events, pitch maths, key scales | `parse_sequence`, `pitch_to_midi`, `diatonic_neighbor` |
| `omr/music/midi.py` | events → timed notes → MIDI; repeats, tuplets, ornaments, dynamics, humanisation, stems | `render_part`, `write_midi`, `write_part_midis` |
| `omr/music/sync.py` | bar splitting/repair and cross-part alignment (barline consensus, empty bars) | `synchronize_parts` |
| `omr/inference/symphony.py` | condensed full scores: roster, DP staff alignment, per-system sync, tempo per system, movements | `condensed_streams`, `align_staves`, `sync_system`, `assemble_movements` |
| `omr/music/timeline.py` | ensemble timeline, tempo map, performance container, channel allocation, conductor-track MIDI | `build_timeline`, `TempoMap`, `write_performance_midi` |
| `omr/music/analysis.py` | key, modulations, chords / Roman numerals, cadences, phrases, melody tracking, tension, motifs, checks | `analyze`, `Analysis.to_markdown` |
| `omr/music/performance.py` | AI performer: rules, styles, plain-language profiles, learning a profile from a MIDI performance | `perform`, `profile_from_text`, `learn_profile` |
| `omr/music/arrange.py` | embellishment, harmonisation + voicing, piano reduction, transposition, key-aware spelling | `embellish`, `harmonize`, `piano_reduction`, `transpose_for_instrument` |
| `omr/music/player.py` | interactive HTML score player (Verovio timemap + performed tempo map) | `write_player` |
| `omr/music/studio.py` | all outputs of the music layer in one call; CLI for digital scores | `produce`, `StudioOptions` |
| `omr/music/convert.py` | music21 / MusicXML / MIDI / corpus → Score | `score_from_file`, `score_from_corpus` |
| `omr/music/musicxml.py` | events → music21 → MusicXML (bars padded with standard rests) | `write_musicxml` |
| `omr/music/audio.py` | WAV rendering (SoundFont / built-in) | `render_best`, `render_midi_soundfont` |
| `omr/music/render.py` | re-engraving and side-by-side images | `score_to_png`, `side_by_side` |
| `omr/eval/metrics.py` | SER, sequence error, aligned pitch/rhythm/note accuracy, per-category errors | `evaluate_sequences`, `per_category_errors` |
| `omr/eval/evaluate_recognizer.py` | staff-level evaluation on any index/split (greedy or beam+LM, photo aug) | CLI |
| `omr/eval/evaluate_pages.py` | page-level evaluation (staff recall, systems, SER per staff/part; `--analysis-only`) | CLI |
| `omr/eval/evaluate_detector.py` | page-level detector precision/recall on exact boxes | CLI |
| `omr/app/demo.py` | Gradio UI | `build_app`, `transcribe_inputs` |
| `src/`, `main.py` | heuristic baseline (iteration 0) | — |
| `scripts/` | dataset download/index, synthetic generation, YOLO dataset prep, LM build, training and evaluation runs, experiments, figures | — |

## Token grammar (interface between recognition and music)

PRIMUS semantic tokens plus: `barline-double|final|repeat-start|repeat-end|repeat-both`,
`dynamic-<word>`, `cresc-start|end`, `dim-start|end`, `artic-<accent|staccato|tenuto|marcato|staccatissimo>`,
`ornament-<trill|mordent|turn|turnInverted>`, `tremolo`, `tuplet-start-N … tuplet-end`,
`ottava-start-8|-8 … ottava-end`, `pedal-down|up`, `slur-start|end`, `tempo-N`; programmatic events: `marker`
(movement names), `extra['chord']` (chord tones written by the arranger), `extra['added']` (embellishments). The recognizer emits the first
group; the detector association inserts the rest; `omr/music/*` consumes all of them.

## Where the numbers come from

`scripts/eval_all.sh <ckpt> <tag>` → `output/eval_<tag>/*.json` → `scripts/summarize_results.py` → tables in
`RESULTS.md`; `runs/<run>/log.csv` holds per-epoch validation; `runs/queue.log` the job history.
