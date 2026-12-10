# Demo-day script (5 minutes)

Goal: in five minutes show that a phone photo of a score becomes a playable, editable, multi-instrument
MIDI, and that every stage is measured.

## Setup (before the session)
```
python -m omr.app.demo
```
Open http://localhost:7860. Have these files ready in `assets/examples/`:
`primus_000114786.png` (one staff), `bach_bwv66_6_desk_photo.jpg` (4 voices, photographed),
`orchestra6_photo.jpg` (6 instruments, transposing, photographed), `orchestra6_page.png` (clean).

## 0:00 — the problem (20 s)
"Printed music is everywhere, but it is a picture. We turn a photo of a score into music you can play, edit and
re-orchestrate." Show the orchestra desk photo on screen.

## 0:20 — one staff, the core model (45 s)
Upload `primus_000114786.png`. Point at the token line: `clef-G2 timeSignature-2/4 note-G4_quarter …`.
"Iteration 1: a convolutional–recurrent network reads a staff left to right into symbols: pitch, duration, dots,
ties, clefs, key and time signatures and their changes, repeats. 0.56 % symbol error rate on 8,768 unseen PRIMUS
staves (recognizer v2); the heuristic baseline we started from had 89 %." Play the audio.

## 1:05 — a photo of a choral score (60 s)
Upload `bach_bwv66_6_desk_photo.jpg`. While it runs: "Iteration 3: we find the sheet on the desk, rectify it,
flatten the lighting, deskew, and find every staff and system." Show the overlay (staves, systems, confidence
ticks). "Iteration 5: Soprano, Alto, Tenor, Bass read by OCR; the tenor sounds an octave lower." Play the
SoundFont audio — four voices.

## 2:05 — the orchestra (75 s)
Upload `orchestra6_photo.jpg`. Show the summary: Flute, Oboe, **Clarinet in B♭ (−2)**, **Horn in F (−7)**, Violin,
Cello; tempo "Adagio" read from the page; 62 expressive markings (dynamics, hairpins, accents) detected by the
YOLO model of iteration 2 and turned into velocities and ramps. "Each staff position is a part; bars are
synchronised across parts so one missed barline cannot derail the ensemble." Play the ensemble; then download
and play one stem (`…_part3_Clarinet.mid`). Show the re-engraved score next to the photo — "what the system read".
If time allows: tick "each file is a separate instrument part" and upload the four sheets of
`assets/examples/quartet_parts/` (alto, flute, trombone, violin — the players' parts, no score exists): the
system reads each sheet as one instrument from its header and assembles the quartet. Or upload
`assets/examples/piano/piano_photo.jpg`: the brace is detected, both staves become one piano (one stem with two
tracks, a grand staff in the MusicXML).

## 3:20 — the AI musician and a symphony (60 s; replaces the numbers slide when time is short)
Pre-rendered in `output/final_demo_ai/` (`bash scripts/run_ai_demos.sh`). Open `symphony_player.html`: two movements of
a 12-instrument condensed full score — "staves of resting instruments disappear from later systems; we align every
system to the instrument roster (99.6 % of staves, 56 % by position) and keep all twelve parts on one clock." Press
play: the score lights up with the cinematic performance, the panel shows bar, key, Roman numeral, phrase and which
instrument has the melody. Then in the web UI: the PRIMUS staff with *"gentle and singing, like Mozart"*, embellishment
0.6 and a piano accompaniment — play the arrangement. One line on learning: "give it a MIDI of *you* playing a piece and
it learns your rubato and dynamics (32 ms onset error when re-performing), then plays any other piece your way."

## 4:20 — what it is worth, with numbers (40 s)
Slide: baseline vs. iteration table from `RESULTS.md` (SER, pitch/rhythm accuracy, detector mAP, photo
robustness of the detector, page analysis recall), and the v2 Camera-PrIMuS numbers.

## 4:10 — how it was built and what we learned (40 s)
Synthetic data with exact ground truth (Verovio), lessons from training on an 8 GB laptop GPU, measure
synchronisation, and the failure modes we can still see in the re-engraving (dense 32nd-note passages,
tenuto dashes, octave brackets).

## 4:50 — close (10 s)
"Photo in, orchestra out, every stage measured — and it runs on a laptop."

### Fallbacks
* If the GPU is busy: run with `--device cpu` for the single-staff example only.
* If OCR mis-labels an instrument: the MusicXML opens in MuseScore where the program can be changed; say so.
* Keep `output/smoke/*.wav` renders as a backup if live audio fails.
