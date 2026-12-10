"""Unit tests for the deep OMR system (run: python -m pytest tests/test_omr.py -q)."""
import os
import random
import sys
import tempfile
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.music.semantic import parse_sequence, parse_token, pitch_to_midi, midi_to_pitch  # noqa: E402
from omr.music.midi import render_part, tokens_to_midi, expand_repeats, Part, Score, write_midi  # noqa: E402
from omr.eval.metrics import evaluate_sequences, edit_distance, align  # noqa: E402
from omr.data.vocab import Vocab  # noqa: E402
from omr.data.marking_classes import merge_dynamic_letters  # noqa: E402
from omr.inference.instruments import match_instrument  # noqa: E402
from omr.inference.page import merge_part_tokens  # noqa: E402


def test_pitch_parsing():
    assert pitch_to_midi("C4") == 60
    assert pitch_to_midi("A4") == 69
    assert pitch_to_midi("F#4") == 66
    assert pitch_to_midi("Bb3") == 58
    assert pitch_to_midi("C##5") == 74
    assert midi_to_pitch(61) == "C#4"
    assert midi_to_pitch(61, prefer_flats=True) == "Db4"


def test_token_parsing():
    e = parse_token("note-F#4_eighth.")
    assert e.kind == "note" and e.midi == 66 and e.duration == Fraction(3, 4) and e.dots == 1
    e = parse_token("note-G4_half_fermata")
    assert e.fermata and e.duration == Fraction(2)
    e = parse_token("rest-sixteenth")
    assert e.kind == "rest" and e.duration == Fraction(1, 4)
    e = parse_token("multirest-7")
    assert e.kind == "multirest" and e.count == 7
    e = parse_token("keySignature-EbM")
    assert e.fifths == -3
    e = parse_token("timeSignature-C/")
    assert (e.time_num, e.time_den) == (2, 2)
    e = parse_token("gracenote-C5_sixteenth")
    assert e.kind == "gracenote" and e.midi == 72
    assert parse_token("barline-repeat-end").value == "repeat-end"


def test_render_timing_ties_grace_fermata():
    toks = ["clef-G2", "keySignature-DM", "timeSignature-2/4", "note-D4_quarter", "note-E4_quarter", "barline",
            "note-F#4_half", "tie", "note-F#4_quarter", "gracenote-G4_sixteenth", "note-A4_quarter", "barline",
            "rest-quarter_fermata", "multirest-2"]
    notes, tempos, total = render_part(parse_sequence(toks))
    assert [n.midi for n in notes] == [62, 64, 66, 67, 69]
    assert notes[2].duration == Fraction(3)
    assert notes[3].duration == Fraction(1, 8)  # grace steals 1/8
    assert notes[4].start == Fraction(5) + Fraction(1, 8)
    assert notes[4].duration == Fraction(7, 8)
    # rest with fermata (1 * 1.8) + 2 measures of 2/4 (4 beats)
    assert total == Fraction(6) + Fraction(9, 5) + Fraction(4)


def test_repeats_expand():
    toks = ["note-C4_quarter", "barline-repeat-start", "note-D4_quarter", "barline-repeat-end", "note-E4_quarter", "barline"]
    evs = expand_repeats(parse_sequence(toks))
    pitches = [e.pitch for e in evs if e.kind == "note"]
    assert pitches == ["C4", "D4", "D4", "E4"]
    toks = ["note-C4_quarter", "note-D4_quarter", "barline-repeat-end", "note-E4_quarter", "barline"]
    evs = expand_repeats(parse_sequence(toks))
    assert [e.pitch for e in evs if e.kind == "note"] == ["C4", "D4", "C4", "D4", "E4"]


def test_dynamics_velocity():
    toks = ["dynamic-pp", "note-C4_quarter", "cresc-start", "note-D4_quarter", "note-E4_quarter", "cresc-end",
            "dynamic-ff", "artic-accent", "note-F4_quarter", "artic-staccato", "note-G4_quarter"]
    notes, _, _ = render_part(parse_sequence(toks))
    v = [n.velocity for n in notes]
    assert v[0] == 36 and v[-2] == 122 and v[-1] == 102
    assert v[0] < v[1] < v[2] <= v[3]
    assert notes[-1].staccato and notes[-2].accent


def test_midi_roundtrip(tmp_path=None):
    import pretty_midi
    d = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(d), "t.mid")
    toks = ["clef-G2", "timeSignature-4/4", "note-C4_quarter", "note-E4_eighth", "note-G4_eighth", "rest-half", "barline"]
    tokens_to_midi(toks, path, tempo=120)
    pm = pretty_midi.PrettyMIDI(path)
    notes = pm.instruments[0].notes
    assert [n.pitch for n in notes] == [60, 64, 67]
    assert abs((notes[1].start - notes[0].start) - 0.5) < 0.01


def test_multitrack_midi():
    import pretty_midi
    d = tempfile.mkdtemp()
    path = os.path.join(d, "s.mid")
    p1 = Part(name="Violin", events=parse_sequence(["note-A4_quarter"]), program=40)
    p2 = Part(name="Clarinet", events=parse_sequence(["note-A4_quarter"]), program=71, transpose=-2)
    write_midi(Score(parts=[p1, p2], tempo=100), path)
    pm = pretty_midi.PrettyMIDI(path)
    assert len(pm.instruments) == 2
    assert pm.instruments[0].notes[0].pitch == 69 and pm.instruments[1].notes[0].pitch == 67


def test_metrics():
    gt = [["clef-G2", "note-C4_quarter", "note-D4_quarter", "barline"]]
    pred = [["clef-G2", "note-C4_quarter", "note-D4_eighth", "barline"]]
    m = evaluate_sequences(pred, gt)
    assert abs(m["SER"] - 0.25) < 1e-9 and m["SeqER"] == 1.0
    assert m["PA"] == 1.0 and m["RA"] == 0.5 and m["NLA"] == 0.5
    assert edit_distance("kitten", "sitting") == 3
    assert align([1, 2, 3], [1, 3]) == [(0, 0), (2, 1)]


def test_vocab():
    v = Vocab.build([["a", "b"], ["b", "c"]])
    assert len(v) == 4 and v.encode(["c", "a"]) == [3, 1]
    assert v.decode([0, 1, 0, 2]) == ["a", "b"]


def test_dynamic_letter_merge():
    words = merge_dynamic_letters([("m", [10, 10, 30, 40]), ("f", [32, 8, 50, 42]), ("p", [200, 10, 220, 40])])
    assert sorted(w for w, _ in words) == ["dyn_mf", "dyn_p"]


def test_instrument_matching():
    assert match_instrument("Clarinet in Bb").transpose == -2
    assert match_instrument("Horn in F").program == 60
    assert match_instrument("Vc.").name == "Cello"
    assert match_instrument("zzzz") is None


def test_merge_part_tokens():
    a = ["clef-G2", "keySignature-DM", "timeSignature-3/4", "note-D4_quarter", "barline"]
    b = ["clef-G2", "keySignature-DM", "note-E4_quarter", "barline"]
    c = ["clef-F4", "keySignature-GM", "note-G2_quarter", "barline"]
    merged = merge_part_tokens([a, b, c])
    assert merged == a + ["note-E4_quarter", "barline", "clef-F4", "keySignature-GM", "note-G2_quarter", "barline"]


def test_synth_tokens_valid():
    from omr.data.synth import random_piece
    from omr.music.semantic import parse_sequence as ps
    rng = random.Random(0)
    for _ in range(20):
        piece = random_piece(rng, n_parts=2, n_measures=6)
        for part in piece.parts:
            toks = []
            for m in part.measures:
                toks += m.tokens()
            evs = ps(toks)
            assert all(e.kind != "unknown" for e in evs), [e.token for e in evs if e.kind == "unknown"]
            for m in part.measures:
                if any(ev.kind == "multirest" for ev in m.events):
                    continue
                total = sum(ev.ql() for ev in m.events)
                assert total > 0


def test_tempo_metronome_misread_rules():
    from omr.inference.tempo import parse_tempo_text
    assert parse_tempo_text("e =60") == (60, "metronome")  # quarter glyph misread as "e": 30 BPM is not a tempo
    assert parse_tempo_text("e = 120") == (60, "metronome")
    assert parse_tempo_text("q. = 60") == (90, "metronome")
    assert parse_tempo_text("Sonata No. 40") is None or parse_tempo_text("Sonata No. 40")[1] == "metronome"


def test_part_sheets_render_and_header():
    from omr.data.synth import random_piece, render_part_sheets
    rng = random.Random(3)
    piece = random_piece(rng, n_parts=2, n_measures=6)
    sheets = render_part_sheets(piece, px_per_unit=0.1)
    assert len(sheets) == 2
    for pi, pages in enumerate(sheets):
        toks = [t for m in piece.parts[pi].measures for t in m.tokens()]
        got = [t for pg in pages for s in pg["staves"] for t in s["tokens"]]
        assert all(s["part"] == 0 for pg in pages for s in pg["staves"])
        notes = lambda ts: [t for t in ts if t.startswith(("note-", "rest-", "gracenote-"))]
        assert notes(got) == notes(toks)
        img = pages[0]["image"]; top = int(min(s["lines"][0] for s in pages[0]["staves"]))
        assert (img[: max(1, top - 2)] < 128).sum() > 50


def test_grand_staff_brace_detection():
    from omr.data.synth import random_piece, render_pages
    from omr.inference.page import PagePipeline
    rng = random.Random(11)
    piece = random_piece(rng, n_parts=3, n_measures=6, grand_staff=True)
    assert piece.braces == [(0, 1)] and piece.parts[0].name == "Piano" and piece.parts[1].clef == ("F", 4)
    page = PagePipeline(None).analyze(render_pages(piece, px_per_unit=0.11)[0]["image"], deskew=False)
    assert len(page.parts) == 3
    first_sys = [b for b in page.braces if page.staves[b[0]].system == 0]
    assert first_sys and (page.staves[first_sys[0][0]].index_in_system, page.staves[first_sys[0][1]].index_in_system) == (0, 1)


def test_grand_staff_group_outputs():
    import pretty_midi
    from omr.music.midi import write_part_midis
    from omr.music.musicxml import write_musicxml
    d = tempfile.mkdtemp()
    rh = Part(name="Piano (upper staff)", events=parse_sequence("clef-G2 timeSignature-4/4 note-C5_quarter note-E5_quarter note-G5_half barline".split()),
              program=0, group="Piano", staff_role="upper")
    lh = Part(name="Piano (lower staff)", events=parse_sequence("clef-F4 timeSignature-4/4 note-C3_half note-G2_half barline".split()),
              program=0, group="Piano", staff_role="lower")
    vn = Part(name="Violin", events=parse_sequence("clef-G2 timeSignature-4/4 note-A4_whole barline".split()), program=40)
    score = Score(parts=[rh, lh, vn], tempo=90)
    files = write_part_midis(score, os.path.join(d, "s"))
    assert len(files) == 2 and files[0].endswith("_part1_Piano.mid")
    assert len(pretty_midi.PrettyMIDI(files[0]).instruments) == 2
    xml = open(write_musicxml(score, os.path.join(d, "g.musicxml")), encoding="utf-8").read()
    assert xml.count("<score-part ") == 2 and ("<staves>2</staves>" in xml or "brace" in xml)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))


def test_marking_association():
    from omr.inference.dynamics import Detection, associate_markings
    from omr.inference.page import Staff
    s = Staff(lines=[100, 110, 120, 130, 140], spacing=10.0, x0=50, x1=650, crop_box=(40, 70, 660, 170))
    s.tokens = ["clef-G2", "timeSignature-4/4", "note-C4_quarter", "note-D4_quarter", "note-E4_quarter", "note-F4_quarter", "barline"]
    s.x_positions = [60, 90, 150, 250, 350, 450, 500]
    dets = [
        Detection(cls="dyn_mf", box=(140, 150, 170, 165), conf=0.9),
        Detection(cls="crescendoHairpin", box=(240, 150, 460, 165), conf=0.8),
        Detection(cls="accent", box=(345, 85, 360, 92), conf=0.7),
        Detection(cls="fermata", box=(445, 80, 465, 92), conf=0.7),
        Detection(cls="dyn_pp", box=(140, 150, 170, 165), conf=0.2),
    ]
    out, xs = associate_markings([s], dets, min_conf=0.35)[0]
    assert out == ["clef-G2", "timeSignature-4/4", "dynamic-mf", "note-C4_quarter", "cresc-start", "note-D4_quarter",
                   "artic-accent", "note-E4_quarter", "note-F4_quarter_fermata", "cresc-end", "barline"], out
    assert len(xs) == len(out) and xs[out.index("note-C4_quarter")] == 150 and xs[out.index("note-E4_quarter")] == 350
    assert xs[out.index("cresc-start")] == 240 and xs[out.index("cresc-end")] == 460


def test_tuplets_ornaments_ottava_pedal():
    toks = ("clef-G2 keySignature-GM timeSignature-4/4 tuplet-start-3 note-C4_eighth note-D4_eighth note-E4_eighth tuplet-end "
            "note-F4_quarter ornament-trill note-G4_quarter ornament-mordent note-A4_quarter barline ottava-start-8 note-C5_quarter "
            "ottava-end pedal-down slur-start note-D4_quarter note-E4_quarter slur-end pedal-up tremolo note-F4_half barline").split()
    notes, _, total = render_part(parse_sequence(toks))
    assert total == Fraction(9)
    assert notes[0].duration * 3 == 1 and notes[1].duration * 3 == 1 and notes[3].start == Fraction(1)
    trill = [n for n in notes if Fraction(2) <= n.start < Fraction(3)]
    assert len(trill) == 8 and [n.midi for n in trill[:2]] == [67, 69]
    assert [n for n in notes if n.start == Fraction(4)][0].midi == 84
    assert all(n.legato for n in notes if Fraction(5) <= n.start < Fraction(7))
    assert notes.pedal == [(Fraction(5), 127), (Fraction(7), 0)]
    trem = [n for n in notes if n.start >= Fraction(7)]
    assert len(trem) == 16 and all(n.midi == 65 for n in trem)


def test_page_quad_detection():
    import cv2
    from omr.inference.page import detect_page_quad, rectify_page
    page = np.full((800, 600), 255, np.uint8)
    for y in range(100, 700, 120):
        for k in range(5):
            cv2.line(page, (40, y + 12 * k), (560, y + 12 * k), 0, 2)
    canvas = np.full((1100, 900), 60, np.uint8)
    src = np.float32([[0, 0], [600, 0], [600, 800], [0, 800]])
    dst = np.float32([[150, 120], [820, 160], [780, 1000], [110, 950]])
    M = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(page, M, (900, 1100), borderMode=cv2.BORDER_TRANSPARENT, dst=canvas.copy())
    quad = detect_page_quad(photo)
    assert quad is not None and np.abs(quad - dst).max() < 15, quad
    rect = rectify_page(photo, quad)
    assert rect.shape[0] > 700 and rect.shape[1] > 500
    assert detect_page_quad(page) is None


def test_ngram_and_beam_search():
    import torch
    from omr.models.ngram import TokenNGram
    from omr.models.crnn import ctc_beam_search, ctc_greedy_decode
    lm = TokenNGram(order=3).fit([[1, 2, 3]] * 50 + [[1, 2]] * 5, vocab_size=4)
    assert lm.prob([1, 2], 3) > 0.8
    # frames prefer 1, 2, then 2 slightly over 3
    T, V = 6, 4
    lp = torch.full((T, V), -6.0)
    lp[0, 1] = -0.1; lp[1, 0] = -0.1; lp[2, 2] = -0.1; lp[3, 0] = -0.1
    lp[4, 2] = -0.6; lp[4, 3] = -0.8; lp[5, 0] = -0.1
    lp = lp.log_softmax(-1)
    greedy = ctc_greedy_decode(lp[None], torch.tensor([T]))[0]
    assert greedy == [1, 2, 2]
    assert ctc_beam_search(lp, T, beam=4, lm=None) == [1, 2, 2]
    assert ctc_beam_search(lp, T, beam=4, lm=lm, lm_weight=1.0, len_bonus=0.0) == [1, 2, 3]


def test_photometric_augment_keeps_geometry():
    from omr.data.augment import PhotoAugment
    img = np.full((120, 400), 255, np.uint8)
    img[40:42, :] = 0
    for _ in range(30):
        out = PhotoAugment(1.0, geometry=False)(img)
        assert out.shape == img.shape


def test_page_analyze_runs_with_keystone():
    import cv2
    from omr.inference.page import PagePipeline
    page = np.full((900, 700), 255, np.uint8)
    for y in range(100, 800, 160):
        for k in range(5):
            cv2.line(page, (40, y + 14 * k), (660, y + 14 * k), 0, 2)
    pipe = PagePipeline(None, keystone=True)
    res = pipe.analyze(page, deskew=True)
    assert len(res.staves) == 5 and res.n_systems == 5


def test_instrument_transposition_parsing():
    assert match_instrument("ClarinetinBb").transpose == -2
    assert match_instrument("Clarinet in A").transpose == -3
    assert match_instrument("Clarinet in E").transpose == -2  # implausible key: keep the default
    assert match_instrument("Clarinet in Eb").transpose == 3
    assert match_instrument("Horn in Eb").transpose == -9
    assert match_instrument("Trumpet in C").transpose == 0
    assert match_instrument("Flute in G").transpose == 0  # non-transposing family ignores the key


def test_staff_grouping_tolerates_broken_lines():
    import cv2
    from omr.inference.page import detect_staff_lines, group_staves
    page = np.zeros((600, 1000), np.uint8)
    for k in range(5):
        cv2.line(page, (50, 100 + 20 * k), (950, 100 + 20 * k), 255, 2)
    for k in range(5):
        if k == 2:
            continue
        cv2.line(page, (50, 300 + 20 * k), (400 + 80 * k, 300 + 20 * k), 255, 2)
        cv2.line(page, (430 + 80 * k, 300 + 20 * k), (950, 300 + 20 * k), 255, 2)
    # a row of "noteheads" between lines of the first staff
    for x in range(60, 940, 25):
        cv2.circle(page, (x, 130), 6, 255, -1)
    lines, _ = detect_staff_lines(page)
    staves = group_staves(lines, page.shape[1])
    assert len(staves) == 2, [s.lines for s in staves]
    assert staves[0].lines == [100, 120, 140, 160, 180]
    assert all(abs(a - b) <= 2 for a, b in zip(staves[1].lines, [300, 320, 340, 360, 380])), staves[1].lines


def test_measure_synchronisation():
    from omr.music.sync import synchronize_parts, split_measures, repair_barlines
    from omr.music.midi import render_part
    ok = parse_sequence("clef-G2 timeSignature-4/4 note-C4_half note-D4_half barline note-E4_whole barline note-F4_whole barline".split())
    bad = parse_sequence("clef-F4 timeSignature-4/4 note-C3_half note-D3_half note-E3_whole barline note-F3_half barline note-G3_half barline".split())
    short = parse_sequence("clef-G2 timeSignature-4/4 note-C5_whole barline note-D5_half. barline note-E5_whole".split())
    fixed, report = synchronize_parts([ok, bad, short])
    totals = [render_part(f)[2] for f in fixed]
    assert len(set(totals)) == 1 and totals[0] == Fraction(12), totals
    assert all(sum(1 for e in f if e.kind == "barline") == 3 for f in fixed)
    assert report["padded"] >= 1 and report["split_or_merged"] >= 1
    a = parse_sequence("timeSignature-3/4 note-G4_quarter barline note-C5_half. barline".split())
    b = parse_sequence("timeSignature-3/4 note-E4_quarter barline note-G4_half. barline".split())
    fixed, _ = synchronize_parts([a, b])
    assert [render_part(f)[2] for f in fixed] == [Fraction(4), Fraction(4)]
    straddle = parse_sequence("timeSignature-4/4 note-C4_half note-D4_whole note-E4_half barline".split())
    ms = repair_barlines(split_measures(straddle))
    assert len(ms) == 2 and any(e.kind == "tie" for e in ms[0].events)


def test_tempo_parsing():
    from omr.inference.tempo import parse_tempo_text
    assert parse_tempo_text("Allegro") == (132, "allegro")
    assert parse_tempo_text("Allegro moderato") == (116, "allegro moderato")
    assert parse_tempo_text("q = 96") == (96, "metronome")
    assert parse_tempo_text("♩ = 60") == (60, "metronome")
    assert parse_tempo_text("q. = 60") == (90, "metronome")
    assert parse_tempo_text("Andante (M.M. 72)") == (72, "metronome")
    assert parse_tempo_text("Lento") == (56, "lento")
    assert parse_tempo_text("Violin I") is None


def test_rerender_score(tmp_path=None):
    import cv2
    from omr.music.render import score_to_png
    d = tmp_path or tempfile.mkdtemp()
    toks = "clef-G2 keySignature-GM timeSignature-3/4 note-G4_quarter note-A4_quarter note-B4_quarter barline note-C5_half. barline-final".split()
    files = score_to_png(Score(parts=[Part(name="Flute", events=parse_sequence(toks), program=73)], tempo=100),
                         os.path.join(str(d), "r.png"))
    img = cv2.imread(files[0], cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape[1] > 400 and (img < 128).mean() > 0.002


def test_part_midis_and_humanize():
    import pretty_midi
    from omr.music.midi import write_part_midis
    d = tempfile.mkdtemp()
    p1 = Part(name="Violin I", events=parse_sequence("timeSignature-4/4 note-A4_quarter note-B4_quarter note-C5_half barline".split()), program=40)
    p2 = Part(name="Cello", events=parse_sequence("timeSignature-4/4 note-A2_whole barline".split()), program=42)
    score = Score(parts=[p1, p2], tempo=90)
    files = write_part_midis(score, os.path.join(d, "s"))
    assert len(files) == 2 and files[0].endswith("_part1_Violin_I.mid")
    pm = pretty_midi.PrettyMIDI(files[1]); assert len(pm.instruments) == 1 and pm.instruments[0].program == 42
    write_midi(score, os.path.join(d, "h.mid"), humanize=0.8)
    pm2 = pretty_midi.PrettyMIDI(os.path.join(d, "h.mid"))
    assert sum(len(i.notes) for i in pm2.instruments) == 4


def test_musicxml_with_hairpins_and_markings():
    from omr.music.musicxml import write_musicxml
    d = tempfile.mkdtemp()
    toks = ("clef-G2 keySignature-FM timeSignature-3/4 dynamic-p note-F4_quarter cresc-start note-G4_quarter note-A4_quarter cresc-end "
            "barline dynamic-ff artic-accent note-Bb4_half. barline dim-start note-A4_quarter note-G4_quarter dim-end note-F4_quarter_fermata barline-final").split()
    path = write_musicxml(Score(parts=[Part(name="Oboe", events=parse_sequence(toks), program=68)], tempo=100), os.path.join(d, "h.musicxml"))
    xml = open(path, encoding="utf-8").read()
    assert "<wedge" in xml and "crescendo" in xml and "diminuendo" in xml and "<fermata" in xml and "<accent" in xml


def test_instrument_ocr_misreads():
    assert match_instrument("Violonceilo").name == "Cello"
    assert match_instrument("Vloloncello").name == "Cello"
    assert match_instrument("Violoncello").name == "Cello"
    assert match_instrument("Violin I").name == "Violin"
    assert match_instrument("Violino").name == "Violin"
    assert match_instrument("HorninF le").name == "Horn" and match_instrument("HorninF le").transpose == -7
    assert match_instrument("ClarinetinBb Ia").transpose == -2


def test_transposition_from_key_signatures():
    from omr.inference.instruments import InstrumentGuess, infer_transpositions_from_keys
    gs = [InstrumentGuess("Violin", 40, 0, "clef"), InstrumentGuess("Violin", 40, 0, "clef"), InstrumentGuess("Cello", 42, 0, "clef")]
    toks = [["clef-G2", "keySignature-DM"], ["clef-G2", "keySignature-EM"], ["clef-F4", "keySignature-DM"]]
    notes = infer_transpositions_from_keys(gs, toks)
    assert gs[1].transpose == -2 and gs[1].source == "key-signature" and "B-flat" in gs[1].name and len(notes) == 1
    assert gs[0].transpose == 0 and gs[2].transpose == 0


def test_unify_system_extents():
    from omr.inference.page import Staff, unify_system_extents
    a = Staff(lines=[100, 110, 120, 130, 140], spacing=10, x0=580, x1=2000); a.system = 0
    b = Staff(lines=[300, 310, 320, 330, 340], spacing=10, x0=360, x1=2010); b.system = 0
    c = Staff(lines=[500, 510, 520, 530, 540], spacing=10, x0=350, x1=2005); c.system = 0
    d = Staff(lines=[800, 810, 820, 830, 840], spacing=10, x0=120, x1=1990); d.system = 1
    unify_system_extents([a, b, c, d])
    assert a.x0 == b.x0 == c.x0 == 360 and a.x1 == b.x1 == c.x1 == 2010
    assert d.x0 == 120


def test_sync_spurious_barlines_do_not_inflate_bar_count():
    from omr.music.sync import synchronize_parts
    from omr.music.midi import render_part
    good = parse_sequence(("timeSignature-4/4 " + "note-C4_whole barline " * 4).split())
    bad = parse_sequence("timeSignature-4/4 note-C3_quarter barline note-D3_half. barline note-E3_whole note-F3_whole barline note-G3_half barline note-A3_half barline".split())
    fixed, rep = synchronize_parts([good, bad])
    assert rep["measure_counts"] == [4, 4], rep
    assert [render_part(f)[2] for f in fixed] == [Fraction(16), Fraction(16)]


def test_head_transfer_keeps_new_tokens_improbable():
    import torch
    from omr.models.crnn import CRNN
    from omr.train.train_recognizer import transfer_heads
    old_v = Vocab(["a", "b", "c"]); new_v = Vocab(["a", "b", "c", "x", "y"])
    old = CRNN(n_sem=len(old_v), n_agn=0, height=32, channels=(4, 8, 8, 8), d_model=16, rnn_hidden=8, rnn_layers=1)
    with torch.no_grad():
        old.head_sem.bias.fill_(-5.0); old.head_sem.bias[0] = 1.0
        old.head_sem.weight.normal_(0, 0.5)
    new = CRNN(n_sem=len(new_v), n_agn=0, height=32, channels=(4, 8, 8, 8), d_model=16, rnn_hidden=8, rnn_layers=1)
    sd = transfer_heads(old.state_dict(), new, old_v, new_v, None, None)
    new.load_state_dict(sd, strict=False)
    w, b = new.head_sem.weight, new.head_sem.bias
    assert torch.allclose(w[new_v.stoi["b"]], old.head_sem.weight[old_v.stoi["b"]])
    assert float(b[new_v.stoi["x"]]) <= float(old.head_sem.bias.min()) - 19 and float(w[new_v.stoi["x"]].abs().max()) == 0.0


def test_system_meter_from_evidence():
    from omr.inference.symphony import decide_meter, _conform_meter
    bar = ["note-C4_quarter"] * 5 + ["barline"]
    # the 5/4 glyph read as a barline on 7 staves, missed on 4, read once
    staves = [["clef-G2", "keySignature-AM", "barline"] + bar + bar for _ in range(7)]
    staves += [["clef-G2", "keySignature-AM"] + bar + bar for _ in range(4)]
    staves += [["clef-F4", "keySignature-AM", "timeSignature-5/4"] + bar + bar]
    assert decide_meter(staves, None)[0] == "timeSignature-5/4"
    bar5h = ["note-C4_quarter"] * 5 + ["note-C4_eighth", "barline"]
    tie = [["clef-G2", "keySignature-AM", "timeSignature-3/2"] + bar + bar + bar]
    tie += [["clef-G2", "keySignature-AM"] + bar + bar + bar for _ in range(5)]
    tie += [["clef-G2", "keySignature-AM"] + bar5h + bar5h + bar5h for _ in range(5)]
    tie += [["clef-F4", "keySignature-AM", "timeSignature-5/4"] + bar5h + bar5h + bar5h]
    m, info = decide_meter(tie, None)
    assert info["estimate"] == "timeSignature-5/4" and info["support"] < 0.6
    assert m == "timeSignature-5/4" and "tie" in info["why"]
    later = [["clef-G2"] + bar + bar for _ in range(10)] + [["clef-G2", "timeSignature-2/4"] + bar + bar]
    assert decide_meter(later, "timeSignature-5/4")[0] == "timeSignature-5/4"
    bar3 = ["note-C4_quarter"] * 3 + ["barline"]
    change = [["clef-G2", "timeSignature-3/4"] + bar3 + bar3 for _ in range(8)] + [["clef-G2"] + bar3 + bar3 for _ in range(3)]
    assert decide_meter(change, "timeSignature-5/4")[0] == "timeSignature-3/4"
    first = [["clef-G2", "timeSignature-C"] + bar + bar] + [["clef-G2"] + bar + bar for _ in range(9)]
    m, info = decide_meter(first, None)
    assert m == "timeSignature-5/4" and "overrule" in info["why"]
    bar4 = ["note-C4_quarter"] * 4 + ["barline"]
    same = [["clef-G2", "timeSignature-4/4"] + bar4 + bar4] + [["clef-G2"] + bar4 + bar4 for _ in range(5)]
    assert decide_meter(same, "timeSignature-C")[0] == "timeSignature-C"
    assert _conform_meter(["clef-G2", "timeSignature-C", "note-C4_quarter"], "timeSignature-5/4", [0, 1, 2]) == \
        (["clef-G2", "timeSignature-5/4", "note-C4_quarter"], [0, 1, 2])


def test_detector_stitches_markings_cut_by_tile_borders():
    from omr.inference.dynamics import Detection, _stitch
    whole = [Detection("staccato", (500.0, 40.0, 510.0, 50.0), 0.9)]
    cut = [Detection("crescendoHairpin", (100.0, 60.0, 300.0, 72.0), 0.95),
           Detection("crescendoHairpin", (296.0, 60.0, 420.0, 72.0), 0.90),
           Detection("crescendoHairpin", (900.0, 60.0, 980.0, 72.0), 0.80),
           Detection("crescendoHairpin", (100.0, 200.0, 300.0, 212.0), 0.70)]
    out = _stitch(whole, cut, gap=8.0)
    hair = sorted((d.box for d in out if d.cls == "crescendoHairpin"))
    assert hair == [(100.0, 60.0, 420.0, 72.0), (100.0, 200.0, 300.0, 212.0), (900.0, 60.0, 980.0, 72.0)]
    assert any(d.cls == "staccato" for d in out) and len(out) == 4
    assert max(d.conf for d in out if d.box[2] == 420.0) == 0.95


def test_system_bar_count_from_aligned_barlines():
    from types import SimpleNamespace
    from omr.inference.symphony import system_bar_count

    def staff(tokens, xs):
        return SimpleNamespace(tokens=tokens, x_positions=xs, spacing=20.0)
    note = "note-C4_quarter"
    full = staff(["clef-G2", "barline", note, note, "barline", note, note, "barline"], [10, 60, 100, 200, 300, 400, 500, 600])
    lost = staff(["clef-G2", note, note, note, note, "barline"], [10, 100, 200, 400, 500, 600])
    extra = staff(["clef-G2", note, "barline", note, "barline", note, note, "barline"], [10, 100, 150, 200, 300, 400, 500, 600])
    assert system_bar_count([full, lost, extra]) == 2
    assert system_bar_count([full]) is None
    open_end = [staff(["clef-G2", note, note, "barline", note, note], [10, 100, 200, 300, 400, 500]) for _ in range(3)]
    assert system_bar_count(open_end) == 2


def test_tie_rescoring_rules():
    from omr.inference.postprocess import load_tie_params, rescore_ties
    toks = ["clef-G2", "note-E5_eighth", "barline", "note-E5_eighth", "note-D5_eighth", "tie", "note-C5_eighth"]
    conf = [0.99, 0.9, 0.9, 0.9, 0.9, 0.4, 0.9]
    gaps = [0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0]  # the tie came close in the gap after the first E5
    out, idx = rescore_ties(toks, conf, gaps, t_ins=0.05, t_del=0.7, return_index=True)
    assert out == ["clef-G2", "note-E5_eighth", "tie", "barline", "note-E5_eighth", "note-D5_eighth", "note-C5_eighth"]
    assert idx == [0, 1, -1, 2, 3, 4, 6]
    assert rescore_ties(toks, conf, gaps) == toks
    assert load_tie_params(None) is None and load_tie_params({"params": {"t_ins": 0.05}}) == {"t_ins": 0.05, "t_del": None, "t_del_same": None}


def test_system_bar_count_from_page_image():
    from types import SimpleNamespace
    from omr.inference.symphony import system_bar_count_image
    H, W, sp = 600, 1200, 20
    binary = np.zeros((H, W), np.uint8)
    staves = []
    for k in range(3):
        top = 100 + k * 160
        lines = [top + i * sp for i in range(5)]
        for y in lines:
            binary[y, 60:1140] = 255
        binary[lines[0]:lines[-1] + 1, 60:62] = 255  # systemic barline at the left
        for x in (600, 1138):
            binary[lines[0]:lines[-1] + 1, x:x + 2] = 255
        binary[lines[-1] - int(3.5 * sp):lines[-1] + 1, 300 + 40 * k:302 + 40 * k] = 255  # a stem (3.5 spaces)
        staves.append(SimpleNamespace(lines=lines, crop_box=(60, top - 30, 1140, top + 4 * sp + 30), spacing=float(sp), top=top))
    binary[staves[0].lines[0]:staves[0].lines[-1] + 1, 900:902] = 255  # a line on one staff only (not a bar)
    assert system_bar_count_image(binary, staves) == 2
    assert system_bar_count_image(None, staves) is None


def test_staff_level_summary_separates_audible_errors():
    from omr.eval.metrics import error_kinds, staff_level_summary
    gt = ["clef-G2", "keySignature-DM", "note-D4_quarter", "note-E4_eighth", "tie", "note-E4_eighth", "barline", "rest-quarter"]
    assert error_kinds(gt, gt) == set()
    assert error_kinds(gt[:2] + ["note-F4_quarter"] + gt[3:], gt) == {"pitch"}
    assert error_kinds(gt[:2] + ["note-D4_eighth"] + gt[3:], gt) == {"rhythm"}
    assert error_kinds(gt[:3] + gt[4:], gt) == {"rhythm"}
    assert error_kinds(gt[:1] + gt[2:], gt) == {"pitch"}
    assert error_kinds(gt[:4] + gt[5:], gt) == {"tie"}
    assert error_kinds(gt[:6] + gt[7:], gt) == {"notation"}
    s = staff_level_summary([gt, gt[:6] + gt[7:], gt[:4] + gt[5:], gt[:2] + ["note-F4_quarter"] + gt[3:]], [gt] * 4)
    assert (s["n"], s["exact"], s["wrong"], s["audible"], s["tie_only"], s["notation_only"], s["pitch"], s["rhythm"]) == (4, 1, 3, 1, 1, 1, 1, 0)
    assert abs(s["frac_exact"] - 0.25) < 1e-9 and abs(s["symbols_per_staff"] - 8) < 1e-9


def test_review_queue_orders_and_flags_staves():
    from types import SimpleNamespace
    from omr.inference.postprocess import REVIEW_MIN_CONF, review_queue
    s1 = SimpleNamespace(tokens=["clef-G2", "note-C4_quarter"], confidences=[0.99, 0.95], crop_box=(0, 0, 10, 10), system=0)
    s2 = SimpleNamespace(tokens=["clef-G2", "note-D4_eighth", "barline"], confidences=[0.99, 0.31, 0.9], crop_box=(0, 20, 10, 30), system=1)
    q = review_queue([SimpleNamespace(staves=[s1, s2])], model=None)
    assert [r["staff"] for r in q] == [1, 0]
    assert q[0]["flagged"] and q[0]["least_confident_token"] == "note-D4_eighth" and not q[1]["flagged"]
    assert 0.5 < REVIEW_MIN_CONF < 0.7


def test_review_features_split_audible_from_inaudible_confidence():
    from omr.inference.postprocess import REVIEW_FEATURES, review_features
    toks = ["clef-G2", "note-C#4_quarter", "barline", "tie", "gracenote-D4_eighth"]
    f = dict(zip(REVIEW_FEATURES, review_features(toks, [0.99, 0.95, 0.30, 0.80, 0.60])))
    assert f["min_conf"] == 0.30 and f["audible_min_conf"] == 0.60 and f["inaudible_min_conf"] == 0.30
    assert f["audible_second_min_conf"] == 0.95
    assert f["n_tokens"] == 5 and f["n_grace"] == 1 and f["n_accidentals"] == 1 and f["n_ties"] == 1
    assert f["n_audible_below_0.9"] == 1 and f["n_below_0.9"] == 3
    assert review_features([], []) == [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_review_queue_v2_ranks_by_audible_error_probability():
    from types import SimpleNamespace
    from omr.inference.postprocess import REVIEW_FEATURES, load_review_model, review_queue, review_score
    n = len(REVIEW_FEATURES)
    model = {"method": "logistic", "features": list(REVIEW_FEATURES), "mean": [0.0] * n, "std": [1.0] * n,
             "coef": [0.0, -4.0] + [0.0] * (n - 2), "intercept": 2.0, "threshold": 0.5}
    toks = ["clef-G2", "keySignature-DM", "timeSignature-3/4"] + ["note-D4_quarter", "note-E4_quarter", "note-F#4_quarter", "barline"] * 5 + ["note-G4_half.", "barline"]
    sure = [0.999] * len(toks)
    c_note, c_bar = list(sure), list(sure)
    c_note[3], c_bar[6] = 0.31, 0.31
    note_doubt = SimpleNamespace(tokens=toks, confidences=c_note, crop_box=(0, 0, 10, 10), system=0)
    bar_doubt = SimpleNamespace(tokens=toks, confidences=c_bar, crop_box=(0, 20, 10, 30), system=1)
    q = review_queue([SimpleNamespace(staves=[bar_doubt, note_doubt])], model=model)
    assert [r["staff"] for r in q] == [1, 0] and q[0]["flagged"] and not q[1]["flagged"]
    assert q[0]["signal"] == "logistic" and 0.0 <= q[1]["audible_error_prob"] < q[0]["audible_error_prob"] <= 1.0
    q1 = review_queue([SimpleNamespace(staves=[bar_doubt, note_doubt])], model=None)
    assert q1[0]["flagged"] and q1[1]["flagged"]
    shipped = load_review_model()
    if shipped:
        assert shipped["method"] == "logistic" and 0.0 < shipped["threshold"] < 1.0
        assert review_score(note_doubt.tokens, note_doubt.confidences, shipped) > review_score(bar_doubt.tokens, bar_doubt.confidences, shipped)


def test_final_barline_drawn_reads_the_right_end_of_the_staff():
    from omr.inference.final_barline import apply_final_barline_rule, final_barline_drawn

    def staff(w=400, h=120, top=40, sp=10):
        img = np.full((h, w), 255, np.uint8)
        for k in range(5):
            img[top + k * sp: top + k * sp + 2, 10: w - 10] = 0
        return img, top, sp

    bare, top, sp = staff()
    assert final_barline_drawn(bare) is False
    drawn = bare.copy()
    drawn[top: top + 4 * sp + 2, 386: 389] = 0
    assert final_barline_drawn(drawn) is True
    stem = bare.copy()
    stem[top - 25: top + 4 * sp + 25, 386: 389] = 0
    assert final_barline_drawn(stem) is False
    inner = bare.copy()
    inner[top: top + 4 * sp + 2, 200: 203] = 0
    assert final_barline_drawn(inner) is False
    assert final_barline_drawn(np.full((60, 200), 255, np.uint8)) is None
    assert apply_final_barline_rule(["note-C4_quarter", "barline"], False) == ["note-C4_quarter"]
    assert apply_final_barline_rule(["note-C4_quarter", "barline"], True) == ["note-C4_quarter", "barline"]
    assert apply_final_barline_rule(["note-C4_quarter"], True, add=True) == ["note-C4_quarter", "barline"]
    assert apply_final_barline_rule(["note-C4_quarter", "barline"], None) == ["note-C4_quarter", "barline"]
