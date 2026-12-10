# Iteration 7: the AI musician and symphony mode

Iterations 1–6 turn a picture of a score into the *notes* (pitch, rhythm, markings, instruments). Iteration 7 adds what
a musician brings on top of the notes, and scales the ensemble side from chamber music to symphonies:

```
score (from the camera, or any MusicXML / MIDI / corpus file)
  │
  ├─ symphony mode ── condensed systems aligned to the instrument roster, per-system bar sync, tempo changes, movements
  │
  ├─ ensemble timeline ── one clock for all parts: bar map, tempo marks, fermatas held by everyone, markers
  │
  ├─ music-theory analysis ── key + modulations, Roman numerals, cadences, phrases, melody tracking, tension, motifs, range checks
  │
  ├─ AI performer ── rule-based expressive rendering · 11 style presets · plain-language direction · learns YOUR style from your MIDI
  │
  ├─ AI arranger ── embellishment · harmonisation (chorale / strings / piano / jazz …) · piano reduction · transposition
  │
  └─ outputs ── conductor-track MIDI + aligned stems + minus-one practice tracks · WAV · MusicXML · analysis report ·
                interactive HTML player (score follows the audio) · arrangement · reduction · profile JSON
```

Modules: `omr/music/timeline.py`, `analysis.py`, `performance.py`, `arrange.py`, `player.py`, `studio.py`, `convert.py`,
`omr/inference/symphony.py` (+ changes in `midi.py`, `sync.py`, `musicxml.py`, `full.py`, `app/demo.py`).
Tests: `tests/test_music_ai.py` (14 tests). Every number below has an artifact under `output/addons/` (copied to
`metrics/artifacts/music_ai/` by `scripts/collect_metrics.py`).

---

## 1. One clock for the whole ensemble (`omr/music/timeline.py`)

**Problem.** Until iteration 6 every part was rendered on its own clock: a fermata stretched only the part in which it
was read (one missed fermata pushed that part a beat behind everyone else from then on), and "humanize" made notes longer
without moving their onsets.

**Method.** Every part is rendered in *score time* (quarter notes, repeats expanded, fermatas not stretched). The shared
structure is collected once: the bar map (bar starts, metres, concert key signatures, pick-up = bar 0), printed tempo
marks, fermatas merged across parts, hairpins, pedal and movement markers. All expressive timing (tempo marks, fermata
holds, rubato, ritardandos) lives in one **tempo map** (score time → seconds) shared by every part, so the ensemble stays
together *by construction*. Per-note micro-timing is limited to milliseconds.

**MIDI.** A type-1 file with a **conductor track** (dense tempo map, time and key signatures, markers for movements, phrases,
cadences and key changes, title/composer) and one track per part with program, CC7 section balance, CC10 orchestral seating
pan (Violin I left … Contrabass right), CC91 reverb, CC64 pedal, CC11 expression swells, CC1 delayed vibrato. **Channels**
are allocated so a symphony with more than 15 instruments still sounds right: the staves of one instrument share a channel,
then instruments with the same program, then the same family (channel 10 = percussion only). The old writer put every
instrument after the 15th on channel 1 with conflicting program changes. **Stems** and **minus-one practice tracks** (everyone
except you, with a click count-in) are cut from the *same* performance, so they line up sample-accurately with the full mix
in a DAW.

Evidence: `test_fermata_holds_the_whole_ensemble`, `test_channel_allocation_for_a_symphony`, `test_stems_line_up_with_the_full_mix`.

## 2. Symphony mode (`omr/inference/symphony.py`)

**Problem.** Printed full scores are *condensed*: the first system shows every instrument with its full name, while later
systems show only the instruments that play, labelled with abbreviations ("Fl.", "Cl.", "Vln. II"). With staff position
= part, the cello line goes to the viola as soon as one staff is hidden.

**Method.**
1. *Roster*: the system with the most staves; full names OCR'd (program, transposition).
2. *Alignment*: every system's visible staves are matched to the roster by a **monotonic dynamic programme** (score order
   is preserved and hidden instruments are skipped). The score for "staff *i* is instrument *r*" combines the OCR'd
   abbreviation (with I/II numbering), the clef, the key signature (transposing instruments differ) and the register of
   the recognised notes.
3. *Per-system synchronisation*: the staves of one system must contain the same bars. They are synchronised **system by
   system**, so a misread barline or duration stays local, and the metre in force is supplied explicitly (continuation
   systems print no time signature; when none was ever read, it is estimated from the bar lengths). Instruments hidden in a
   system get rests of exactly that system's length (bar count, majority metre of the visible instruments).
4. *Tempo changes* are read above every system (an Allegro after an Adagio introduction).
5. *Movements*: `--movement p1 p2 … --movement …` joins movements into one score with markers, each movement's tempo, a
   pause, and rests for instruments that are tacet in a whole movement. Two parts with the same name (Violin I / II) are
   numbered and matched by occurrence.

The same per-system synchronisation now also runs for ordinary (non-condensed) scores; on the six example pages and
photos the result is identical to before (short pieces), and on long scores it is what keeps parts on time (ablation below).

**Measurement** (`scripts/eval_symphony.py`, held-out generator seed 61, 4 pieces × 16 bars, 12 instruments: flute …
double bass, 4–7 pages each, 268 detected staves, instruments resting in random spans, rendered like printed full scores):

| pipeline | staff → instrument | bar-level pitch F1 | note-onset F1 | parts ending on time |
|---|---|---|---|---|
| previous pipeline (position = part, whole-part sync) | 56.0 % | 0.281 | 0.162 | 0 / 48 |
| + per-system synchronisation (position = part) | 56.0 % | 0.499 | 0.369 | 36 / 48 |
| **+ roster alignment = symphony mode** | **99.6 %** | **0.686** | **0.526** | **36 / 48** |

Artifacts: `output/addons/symphony_vs_previous_pipeline.json` (row 1 vs 3), `output/addons/symphony.json` (rows 2–3).
Bar-level F1 = written pitch in the right bar of the right instrument. Onset F1 is strict (onset within a 1/16 note), so
every duration misread by the recogniser shifts the rest of its bar. The 12 parts that still end late all belong to one
piece in 5/4, a time signature the recogniser reads as a barline (a recognition limit, not an alignment one; the other
three pieces score 0.73–0.89 bar-level F1 with every part on time). The two-movement example (`assets/examples/symphony/`,
pieces 3 and 2) has 13 and 11 hidden staves; symphony mode finds exactly 13 and 11 (`output/final_demo_ai/symphony.json`).

## 3. Music-theory analysis (`omr/music/analysis.py`)

| component | method |
|---|---|
| key | duration- and bass-weighted pitch-class profile vs. Albrecht & Shanahan (2013) key profiles, key-signature prior, final-bass evidence |
| modulations | per-bar windowed correlations, HMM over the 24 keys (Viterbi; changes cost more the further apart on the circle of fifths) |
| chords | per-beat template matching (5 triads, 5 seventh chords; bass, attack and metric weighting) + Viterbi (continuity, changes on strong beats, diatonic / applied-chord priors, falling-fifth root motion); monophonic textures do not imply inversions |
| Roman numerals | degree, quality, inversion figures (6, 64, 65, 43, 42), applied chords (V7/V, vii°7/x), borrowed / Neapolitan chords, Picardy thirds, T/S/D function; lead-sheet symbols |
| phrases | Cambouropoulos' local boundary detection model (pitch, inter-onset, rest profiles) + fermatas, rests, cadence arrivals, metre (anacrusis position); DP preferring 2 / 4 / 8-bar phrases |
| cadences | PAC / IAC / HC / deceptive / plagal at phrase ends |
| melody tracking | which part carries the tune beat by beat (Viterbi over parts with a switching cost; bass lines and doublings penalised) |
| tension | harmonic distance from the tonic on the circle of fifths, chord dissonance, applied chords, melodic height, density, notated dynamics |
| motifs, checks | repeated interval/rhythm patterns; notes outside each instrument's range (also catches misread clefs / octaves); parallel fifths/octaves |

**Measurement** against expert annotations: the Riemenschneider Bach-chorale Roman-numeral analyses shipped with music21
(Tymoczko et al.; 20 chorales annotated). Parameters were tuned on chorales 1–10 only; 11–20 are held out. Scored per
quarter-note beat; phrases are scored *without* fermata information against Bach's fermatas (± 1 beat).

| split | global key | local key | chord root | root + quality | Roman numeral | bass (given root) | phrase F1 |
|---|---|---|---|---|---|---|---|
| dev (1–10) | 100 % | 77.1 % | 89.1 % | 88.9 % | 67.8 % | 89.3 % | 0.667 |
| **test (11–20), 9 alignable pieces** | **100 %** | **73.6 %** | **85.2 %** | **84.8 %** | **62.0 %** | **88.6 %** | **0.652** |
| test, all 10 pieces | 100 % | 67.9 % | 74.1 % | 73.2 % | 53.2 % | 86.6 % | 0.571 |

Artifacts: `output/addons/harmony_dev.json`, `output/addons/harmony_test.json` (`scripts/eval_harmony.py`). Two test
annotations describe a transposed version of the chorale (G major vs. the corpus' D major); the transposition is
estimated from the annotated bass notes vs. the score's lowest notes and undone. The annotation of chorale 11 has 32 bars /
112 quarters while the corpus score has 39 bars / 124 quarters (another version), so it cannot be aligned by offsets;
both aggregates are reported. "Roman numeral" requires key, root and quality to match, so tonicisations annotated as
modulations (or the reverse) count as errors; the local-key column is the limiting factor.

## 4. The AI performer (`omr/music/performance.py`)

A score says *what* to play; the performer decides *how*. Rules in the tradition of the KTH Director Musices system
(Friberg, Bresin & Sundberg 2006), Todd's phrase arches and the Friberg & Sundberg (1999) final ritard, driven by the
analysis above:

* **timing** (one shared tempo map): hierarchical phrase rubato towards each phrase's climax, the final ritard, broadening
  into cadences (scaled by cadence strength) with "a tempo" at the next phrase, broadening under harmonic tension,
  ensemble fermata holds;
* **dynamics**: phrase crescendo / diminuendo, tension, metric hierarchy, backbeat, melodic charge (leaning on notes far
  from the chord root), high-loud, duration contrast, **melody lead** (the melody, wherever melody tracking finds it in the
  orchestra, above the accompaniment), bass support;
* **articulation and feel**: legato on steps, detaching before leaps, phrase-end lifts, swing, *notes inégales*, melody
  slightly ahead, rolled piano chords, humanising jitter;
* **controllers**: automatic legato pedalling at harmony changes, hairpins as CC11 swells inside held notes, delayed vibrato.

**Personalisation.** (1) 11 presets: literal, natural, baroque, classical, romantic, impressionist, jazz, march, lullaby,
cinematic, chamber. (2) **Plain-language direction**: style and composer names ("like Chopin" → romantic), about 150
descriptive words with intensifiers ("very", "slightly", "less", "not") and tempo / BPM, each mapped to rule weights with
an explanation (e.g. `"very dreamy and slow, lots of rubato, like Chopin"` → 0.77× tempo, rubato 26 %, automatic pedal,
legato, rolled chords). (3) **Learning a personal style from a MIDI recording of the user playing the piece**: the
performance is aligned to the score (onset clusters, banded Needleman–Wunsch with a pitch-set cost), local tempo
deviations (log tempo relative to the printed tempo) and velocities are regressed onto the same rule features with
non-negative least squares (every rule is linear in its weight), fermata holds are estimated relative to the tempo the
rules predict, and articulation and swing are read off the aligned notes. The learned profile is saved as JSON and
applies to any other piece (`--learn-style my_playing.mid`, `--style my_profile.json`).

**Measurement** (`scripts/eval_music_ai.py`, held-out chorales 21–26, 6 target profiles each — 4 presets + 2 random
"personal" profiles — 36 runs per condition; "human" adds 8 ms timing and ±4 velocity jitter to the target performance):

| condition | notes aligned | tempo fit R² | dynamics fit R² | re-performance onset error: learned / default | re-performance velocity error: learned / default |
|---|---|---|---|---|---|
| clean | 100 % | 0.988 | 0.969 | **32 ms** / 1,193 ms | **0.27** / 2.85 |
| human jitter | 99.8 % | 0.564 | 0.752 | **41 ms** / 1,194 ms | **3.16** / 4.34 |

Mean absolute parameter errors (clean): tempo scale 0.002, phrase rubato 0.003, cadence ritard 0.013, phrase dynamics 0.08,
metric accent 0.07, melody lead 0.28 (velocity units), legato 0.03; the final ritard is the hardest to separate from the
final fermata (0.12). Artifact: `output/addons/music_ai.json`. "Default" = re-performing with the untrained "natural"
profile. With jitter, the R² values drop because the jitter itself is unexplainable noise, and the velocity error
approaches the jitter's own size.

## 5. The AI arranger (`omr/music/arrange.py`)

* **Embellishment** ("make the melody flow"): diatonic passing tones fill thirds, neighbour notes animate repeated notes,
  appoggiaturas and anticipations decorate phrase endings, cadential trills (baroque), turns before rising steps
  (classical / romantic), grace-note slides into big leaps (romantic / folk), chromatic approach notes (jazz). Notes are
  chosen from the local key and placed only where the rhythm splits into standard values; added notes are flagged (shown
  and played slightly lighter).
* **Harmonisation**: chords by Viterbi over the diatonic and applied chords of the local key (melody–chord fit weighted by
  metre, stepwise non-chord tones tolerated, functional transitions T→S→D→T, cadence formulas at phrase ends; per-beat
  harmonic rhythm in the chorale style, changing only where the melody moves). Voicing: a four-part **chorale** by DP over
  voicings with voice-leading costs (parallel / hidden fifths and octaves, leading-tone resolution, spacing, doubling,
  smooth inner voices), a **string-quartet** pad, **piano** patterns (Alberti, waltz, romantic arpeggios, pop block chords) or
  a **jazz trio** (walking bass with chromatic approaches + comping seventh chords on 2 and 4).
* **Piano reduction** of any ensemble: per onset slice, sounding pitches split between the hands, octave doublings removed,
  ≤ 4 notes per hand within an octave, melody and bass kept, dynamics from the loudest part.
* **Transposition** for another instrument: written pitch, key signature, clef, octave fitted to the range (a violin line
  for B♭ clarinet or alto sax).

**Measurement** (held-out chorales 21–40; the per-beat harmonic rhythm was developed on chorales 41–60):

| harmonisation of the soprano (4-part chorale) | result |
|---|---|
| chord roots / harmonic function agreeing with Bach's own harmonisation | 45.6 % / 61.4 % |
| parallel fifths / octaves (ours vs. Bach's settings of the same melodies) | **0 vs. 4** |
| final chord = tonic / chord before it = dominant | 100 % / 95 % |
| voices inside SATB ranges, bar grid preserved | 100 % / 100 % |

| embellishment (amount 0.6) | baroque | classical | romantic | folk | jazz |
|---|---|---|---|---|---|
| embellishments per bar | 0.42 | 0.45 | 0.46 | 0.37 | 0.36 |
| rhythm preserved / added notes in the key | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % | 100 % / 100 % |

Harmonising a chorale melody has many good answers, so agreement with Bach is a conservative measure (Bach himself
harmonised several melodies differently); the hard constraints (voice leading, cadences, ranges, alignment) are all met.
Artifact: `output/addons/music_ai.json`.

## 6. Interactive player (`omr/music/player.py`)

One HTML page per performance: the score engraved by Verovio (repeats written out), the SoundFont audio, and the notes
lighting up as they sound. Verovio's timemap gives each note's position in quarter notes, and the performance's tempo map
(the same one written into the MIDI file) converts it to seconds, so the highlighting follows the rubato exactly. A live
panel shows bar, key, chord (Roman numeral + symbol), phrase and cadence, which instrument has the melody, and a tension
curve with a playhead (click to seek). Clicking a note jumps to it; space toggles play; the page scrolls with the music;
light and dark themes. `test_player_page_links_notes_to_times` checks that every highlighted id exists in the engraving and
that times are monotonic.

## 7. How to use it

```bash
# photos -> everything (symphony mode is automatic for condensed scores)
python -m omr.inference.full --image p1.jpg p2.jpg --out output/x --style romantic --minus-one --reduction
python -m omr.inference.full --image page.jpg --out output/x --perform "dreamy and slow, like Debussy"
python -m omr.inference.full --image staff.png --out output/x --embellish 0.6 --harmonize piano --style classical
python -m omr.inference.full --movement m1_p1.png m1_p2.png --movement m2_p1.png --movement-names "I. Allegro" "II. Adagio" --out output/sym
python -m omr.inference.full --image page.jpg --out output/x --learn-style my_playing.mid      # learn MY style
python -m omr.inference.full --image page.jpg --out output/x --transpose-part 3:"alto saxophone"
# any digital score (MusicXML, MIDI, kern, ABC, music21 corpus)
python -m omr.music.studio corpus:haydn/opus74no1/movement1 --max-measures 40 --style classical --reduction --out output/haydn
python -m omr.app.demo        # web UI: "AI musician" panel
bash scripts/run_ai_demos.sh  # all showcase outputs -> output/final_demo_ai/
```
Flags: `--style`, `--perform "…"`, `--learn-style perf.mid`, `--embellish 0..1`, `--embellish-style`, `--harmonize
{chorale,strings,piano,waltz,arpeggio,pop,jazz,block}`, `--reduction`, `--minus-one`, `--transpose-part N:instrument`,
`--condensed {auto,on,off}`, `--movement …`, `--no-player`, `--no-analysis`.

## 8. Fixes made on the way (they affect every output)

* **MusicXML**: notes were built from MIDI numbers, which gives every white-key note an explicit natural; every exported
  score and every "what the system read" re-engraving showed spurious naturals and enharmonic misspellings (E♭ for D♯).
  Notes are now spelled from the recognised pitch names, chords are exported, a short first bar is a proper pick-up
  (bar 0), and parts get abbreviations on later systems.
* **Bar synchronisation**: barlines are read far more reliably than durations. When most parts agree on the bar count, a
  part with that count keeps its barlines even if misread durations make a bar look twice as long; empty bars
  (spurious barlines, e.g. a misread time signature) are merged; the reference bar count follows the barline consensus.
* **Chromatic spelling** of generated notes is key-aware (E♯ in F♯ minor, B♮ in C minor, F♯ / B♭ in C major).

## 9. Limits

Analysis and performance are only as good as the recognised notes; the recogniser reads monophonic staves, so chords within
a staff are not read (arrangements and reductions can still *write* chords). Synthetic full scores are random music, so
their analysis is musically meaningless; real-music numbers come from the Bach annotations and the corpus examples.
Style learning was measured on performances generated by the same rule family (a realistic but favourable setting); real
human performances contain expressive gestures outside the rule set, which show up as unexplained variance.

## References

Albrecht & Shanahan (2013), *The use of large corpora to train a new type of key-finding algorithm*, Music Perception.
Cambouropoulos (2001), *The Local Boundary Detection Model (LBDM) and its application in the study of expressive timing*, ICMC.
Friberg, Bresin & Sundberg (2006), *Overview of the KTH rule system for musical performance*, Advances in Cognitive Psychology.
Friberg & Sundberg (1999), *Does music performance allude to locomotion? A model of final ritardandi*, JASA.
Todd (1992), *The dynamics of dynamics: a model of musical expression*, JASA.
Tymoczko, Gotham, Cuthbert & Ariza (2019), *The RomanText format*, ISMIR (Riemenschneider chorale analyses in music21).
