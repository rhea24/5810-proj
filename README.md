# Magic Notes: printed sheet music to playable music

CIS 5810 final project, Group 7 (Omar El Nesr, Rhea Malik, Maxwell Zhang).

Magic Notes reads a scan or a photo of printed sheet music and writes MIDI and MusicXML. It straightens the page, finds
the staves, reads each staff with a neural network (the *reader*), and assembles the staves into timed instrumental
parts.

```
page image -> page clean-up -> staves and systems -> reader (one staff at a time) -> parts and timing -> MIDI / MusicXML
```

## The system

| Stage | What it does | Code |
|---|---|---|
| Page clean-up | corrects rotation, perspective and uneven lighting | `omr/inference/page.py` |
| Staves and systems | finds staff lines, groups them into staves and systems, finds piano braces and instrument names; each staff's lines are followed to their ends, so a staff's strip starts at its true start | `omr/inference/page.py`, `instruments.py` |
| Reading | a CRNN (four convolutional stages, two BiLSTM layers, CTC) turns one staff strip into tokens such as `note-Bb5_quarter`; its output layer builds each note class from the parts of the note (staff position, accidental, pitch, value, dots, fermata), so rare pitch and duration combinations share what the common ones learned | `omr/models/crnn.py`, `omr/inference/recognize.py`; the output layer is trained by `scripts/model_iters/it11_head.py` |
| Checks on the reading | tie rescoring, the opening-clef check, the accidental rules | `omr/inference/postprocess.py`, `clefs.py`, `accidentals.py` |
| Expression marks | a YOLO11 detector finds dynamics, articulation and fermatas; a fermata goes to the staff it stands over and is reconciled with the reader's | `omr/inference/dynamics.py`, `fermata.py` |
| Assembly | tokens to notes, staves to instruments, a piano's two staves joined, bars aligned across parts | `omr/inference/full.py`, `symphony.py`, `omr/music/sync.py` |
| Export | MIDI, MusicXML, an audio preview, a player that follows the score, and a list of the staves to check first | `omr/music/` |

## Results

Results of the system as it is in this repository, on our fixed benchmarks:

| Benchmark | Measure | Result |
|---|---|---|
| Isolated staves (PrIMuS test split, 8,768 staves) | note-level accuracy; symbol error rate | 99.71 %; 0.404 % |
| Synthetic pages, clean / photo-degraded | symbol error rate on matched staves | 1.72 % / 1.80 % |
| Rendered Bach and Monteverdi pages, clean / photo-degraded | symbol error rate on matched staves | 1.50 % / 1.04 % |
| Rendered Bach and Monteverdi pages, clean | staves read without any error | 84.8 % |
| Four orchestral scores, 48 parts | parts ending on time; note-onset F1 | 48 of 48; 0.937 |

Scanned pages of real editions are much harder than rendered pages, and a complete piece still needs manual checking.

## Training

The reader is trained in stages, each continuing from the checkpoint of the stage before:

1. PrIMuS staves.
2. Camera-distorted staves and synthetic excerpts.
3. Staff crops cut from synthetic pages by the page pipeline.
4. The same data with runs of grace notes labelled in the order printed.
5. Staff crops cut from rendered pages of real compositions.
6. The output layer rebuilt from the parts of a note and retrained with the other layers frozen
   (`scripts/model_iters/it11_head.py test`); its checkpoint is the one to place at `runs/reader/best.pt`.

Stages 1 to 5 are the `scripts/run_train_*.sh` and `scripts/run_*_chain.sh` scripts, which also tune the tie thresholds
on validation and evaluate each stage. The expression-mark detector is trained with `scripts/run_train_yolo.sh`. On an
8 GB laptop GPU under Windows: `cudnn.benchmark` off, at most 6 loader workers, checkpoints saved before validation.

## Documentation

* `docs/ARCHITECTURE.md`: module map, data flow, the token grammar.
* `docs/MUSIC_AI.md`: the music layer (analysis, performance, arranging, the player).
* `docs/DEMO_SCRIPT.md`: a five-minute walk-through with the Gradio demo.
* `docs/ITERATIVE_DESIGN.md`, `docs/ITERATIONS.md`: the design log and experiment write-ups. The result files they
  cite are under `metrics/artifacts/`.
* `RESULTS.md`, `metrics/METRICS.md`, `metrics/SCORECARD.md`: dated result logs from earlier stages of the project.

## Data and attribution

* PrIMuS and Camera-PrIMuS: Calvo-Zaragoza and Rizo, Applied Sciences 2018 and ISMIR 2018 (https://grfia.dlsi.ua.es/primus/).
* DeepScoresV2: Tuggener et al., ICPR 2020.
* Synthetic and real-composition pages are rendered with Verovio and rasterised with resvg; the real compositions come
  from the music21 corpus.
* The mark detector is built on Ultralytics YOLO11; OCR uses Tesseract; MusicXML uses music21.
* Audio samples (not in the repository): Salamander Grand Piano V3 (Alexander Holm, CC-BY 3.0); University of Iowa
  Electronic Music Studios, Musical Instrument Samples (violin, horn); VSCO 2 Community Edition (Versilian Studios,
  CC0); the FluidR3 GM SoundFont.

Generative AI assisted with portions of the code and documentation.
