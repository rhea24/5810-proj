"""Tests of playback: fermata holds, time-scaled bar repair, printed tempo words, reverb, natural audio."""
import os
import sys
import tempfile
import wave
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.music.midi import Part, Score  # noqa: E402
from omr.music.semantic import parse_sequence  # noqa: E402
from omr.music.timeline import build_timeline  # noqa: E402

FL_FERMATA = "timeSignature-4/4 note-C5_half_fermata note-D5_half barline"
OB_FERMATA = "timeSignature-4/4 note-E4_half_fermata note-F4_half barline"
OB_PLAIN = "timeSignature-4/4 note-E4_half note-F4_half barline"


def _score(parts, tempo=60, **kw):
    return Score(parts=[Part(name=n, events=parse_sequence(t.split(), o), program=73) for n, t, o in parts], tempo=tempo, **kw)


def _read(n):
    return [(0, 0, k) for k in range(n)]


def test_fermata_one_of_two_parts_does_not_hold():
    tl = build_timeline(_score([("Flute", FL_FERMATA, None), ("Oboe", OB_PLAIN, None)]))
    assert tl.fermatas == [] and tl.fermata_report == {"read": 1, "applied": 0, "rejected": 1}
    tm = tl.literal_tempo_map()
    assert tm.points() == [(0.0, 60.0)] and abs(tm.seconds(4.0) - 4.0) < 1e-9


def test_fermata_read_by_both_parts_holds():
    tl = build_timeline(_score([("Flute", FL_FERMATA, None), ("Oboe", OB_FERMATA, None)]))
    assert tl.fermatas and float(tl.fermatas[0][0]) == 0.0 and tl.fermata_report == {"read": 2, "applied": 1, "rejected": 0}
    assert tl.literal_tempo_map().seconds(2.0) > 2.0 * 1.5


def test_fermata_single_part_keeps_it():
    tl = build_timeline(_score([("Flute", FL_FERMATA, None)]))
    assert len(tl.fermatas) == 1 and tl.fermata_report == {"read": 1, "applied": 1, "rejected": 0}


def test_fermata_vote_counts_only_sounding_parts():
    # a multirest without a page origin is a hidden instrument: not sounding
    hidden = "timeSignature-4/4 multirest-1"
    tl = build_timeline(_score([("Flute", FL_FERMATA, _read(4)), ("Oboe", hidden, None), ("Horn", hidden, None)]))
    assert len(tl.fermatas) == 1 and tl.fermata_report["applied"] == 1
    tl = build_timeline(_score([("Flute", FL_FERMATA, _read(4)), ("Oboe", "timeSignature-4/4 rest-whole barline", _read(3)),
                                ("Horn", "timeSignature-4/4 note-C3_whole barline", _read(3))]))
    assert tl.fermatas == [] and tl.fermata_report == {"read": 1, "applied": 0, "rejected": 1}
    tl = build_timeline(_score([("Flute", FL_FERMATA, None), ("Oboe", OB_FERMATA, None), ("Horn", "timeSignature-4/4 note-C3_whole barline", None)]))
    assert len(tl.fermatas) == 1 and tl.fermata_report["applied"] == 1
    near = "timeSignature-4/4 note-E4_thirty_second note-E4_half_fermata note-F4_quarter.. barline"
    tl = build_timeline(_score([("Flute", FL_FERMATA, None), ("Oboe", near, None)]))
    assert len(tl.fermatas) == 1 and tl.fermata_report == {"read": 2, "applied": 1, "rejected": 0}
    far = "timeSignature-4/4 note-E4_quarter note-E4_quarter_fermata note-F4_half barline"
    tl = build_timeline(_score([("Flute", FL_FERMATA, None), ("Oboe", far, None)]))
    assert tl.fermatas == [] and tl.fermata_report == {"read": 2, "applied": 0, "rejected": 2}


def test_transcription_summary_reports_fermatas():
    from omr.inference.full import Transcription
    sc = _score([("Flute", FL_FERMATA, None), ("Oboe", OB_PLAIN, None)])
    tr = Transcription(pages=[], detections=[], instruments=[], part_tokens=[FL_FERMATA.split(), OB_PLAIN.split()], score=sc)
    assert tr.summary()["fermatas"] == {"read": 1, "applied": 0, "rejected": 1}


def test_sync_scales_a_bar_off_by_a_misread_eighth():
    from omr.music.sync import synchronize_parts
    a = parse_sequence("clef-G2 timeSignature-4/4 note-C4_quarter note-D4_quarter note-E4_quarter note-F4_eighth barline note-G4_whole barline".split())
    b = parse_sequence("clef-F4 timeSignature-4/4 note-C3_whole barline note-C3_whole barline".split())
    fixed, rep = synchronize_parts([a, b], scale_repairs=True)
    assert rep["scaled"] == 1 and rep["padded"] == 0 and rep["trimmed"] == 0
    bar1 = [e for e in fixed[0][:fixed[0].index(next(e for e in fixed[0] if e.kind == "barline"))] if e.kind == "note"]
    assert [e.duration for e in bar1] == [Fraction(8, 7), Fraction(8, 7), Fraction(8, 7), Fraction(4, 7)]
    assert sum(e.duration for e in bar1) == 4
    assert [e.token for e in fixed[0]] == [e.token for e in a]
    assert [e.duration for e in fixed[1] if e.kind == "note"] == [Fraction(4), Fraction(4)]


def test_sync_pads_a_bar_too_short_by_half():
    from omr.music.sync import synchronize_parts
    c = parse_sequence("clef-G2 timeSignature-4/4 note-C4_quarter note-D4_quarter barline note-G4_whole barline".split())
    b = parse_sequence("clef-F4 timeSignature-4/4 note-C3_whole barline note-C3_whole barline".split())
    fixed, rep = synchronize_parts([c, b], scale_repairs=True)
    assert rep["padded"] == 1 and rep["scaled"] == 0
    assert [e.token for e in fixed[0]][:6] == ["clef-G2", "timeSignature-4/4", "note-C4_quarter", "note-D4_quarter", "rest-half", "barline"]
    # one timed event is never scaled
    d = parse_sequence("clef-G2 timeSignature-4/4 note-C4_half. barline note-G4_whole barline".split())
    fixed, rep = synchronize_parts([d, b], scale_repairs=True)
    assert rep["padded"] == 1 and rep["scaled"] == 0
    e = parse_sequence("clef-G2 timeSignature-4/4 note-C4_quarter note-D4_quarter note-E4_half note-F4_quarter barline note-G4_whole barline".split())
    fixed, rep = synchronize_parts([e, b], scale_repairs=True)
    assert rep["scaled"] == 1 and rep["trimmed"] == 0 and sum(x.duration for x in fixed[0] if x.kind == "note") == 8
    fixed, rep = synchronize_parts([e, b])
    assert rep["scaled"] == 0 and rep["trimmed"] == 1


def test_per_system_sync_reports_the_breakdown():
    from omr.inference.instruments import InstrumentGuess
    from omr.inference.page import PageResult, Staff
    from omr.inference.symphony import RosterEntry, condensed_streams
    fl = "clef-G2 timeSignature-4/4 note-C5_quarter note-D5_quarter note-E5_quarter note-F5_eighth barline note-G5_whole barline".split()
    vc = "clef-F4 timeSignature-4/4 note-C3_whole barline note-C3_whole barline".split()

    def staff(top, toks, idx):
        xs = [60 + 70 * k for k in range(len(toks))]
        return Staff(lines=[top + 10 * k for k in range(5)], spacing=10.0, x0=40, x1=700, crop_box=(40, top - 25, 700, top + 65),
                     system=0, index_in_system=idx, tokens=list(toks), confidences=[1.0] * len(toks), x_positions=xs)
    img = np.full((420, 760), 255, np.uint8)
    page = PageResult(angle=0.0, image=img, binary=np.zeros_like(img), staves=[staff(100, fl, 0), staff(250, vc, 1)], n_systems=1, parts=[[0], [1]])
    roster = [RosterEntry(guess=InstrumentGuess("Flute", 73, 0, "ocr"), label="Flute", clef="G2", fifths=0, median_pitch=74),
              RosterEntry(guess=InstrumentGuess("Violoncello", 42, 0, "ocr"), label="Violoncello", clef="F4", fifths=0, median_pitch=50)]
    import omr.music.sync as sync_mod
    old = sync_mod.SCALE_REPAIRS
    sync_mod.SCALE_REPAIRS = True
    try:
        res = condensed_streams([page], roster, detect_tempi=False, ocr_labels=False, align="position")
    finally:
        sync_mod.SCALE_REPAIRS = old
    rep = res.report
    assert rep["system_repair_breakdown"] == {"split_or_merged": 0, "padded": 0, "trimmed": 0, "scaled": 1}
    assert rep["system_repairs"] == 1 and rep["tempo_words"] == []
    assert res.part_tokens[0] == fl


def test_tempo_word_parsing():
    from omr.inference.tempo import parse_tempo_text, parse_tempo_word
    rit = parse_tempo_word("poco rit.")
    assert rit.kind == "rit" and rit.factor == 0.75 and rit.word == "rit."
    assert parse_tempo_word("ritard.").kind == "rit" and parse_tempo_word("rall.").kind == "rit"
    assert parse_tempo_word("a tempo").kind == "a_tempo" and parse_tempo_word("Tempo I").kind == "a_tempo"
    # 'tempo' on its own is an 'a tempo', as is the t/l misread of thin italics
    assert parse_tempo_word("tempo").kind == "a_tempo" and parse_tempo_word("LEMPO").kind == "a_tempo"
    assert parse_tempo_word("eLEMPO").kind == "a_tempo" and parse_tempo_word("LemMmpo") is None
    assert (parse_tempo_word("piu mosso").kind, parse_tempo_word("piu mosso").factor) == ("relative", 1.15)
    assert (parse_tempo_word("meno mosso").kind, parse_tempo_word("meno mosso").factor) == ("relative", 0.87)
    assert (parse_tempo_word("Allegro").kind, parse_tempo_word("Allegro").bpm) == ("absolute", 132)
    assert parse_tempo_word("Allegro", absolute=False) is None
    for other in ("sul G", "pizz.", "div.", "spirito", "ritenuto", "arco", "cresc.", "dolce"):
        assert parse_tempo_word(other) is None, other
    assert parse_tempo_text("Allegro") == (132, "allegro") and parse_tempo_text("q = 96") == (96, "metronome")
    assert parse_tempo_text("rit.") is None


def test_tempo_word_scanner_places_words_on_bars(monkeypatch):
    import cv2
    from omr.inference import tempo as tempo_mod
    from omr.inference.page import Staff
    img = np.full((500, 800), 255, np.uint8)
    toks = "clef-G2 timeSignature-4/4 note-C4_quarter note-D4_half note-E4_quarter barline note-F4_whole barline note-G4_whole barline".split()
    xs = [60, 90, 150, 250, 350, 420, 500, 600, 700, 740]

    def staff(top, idx):
        for k in range(5):
            cv2.line(img, (40, top + 10 * k), (760, top + 10 * k), 0, 1)
        return Staff(lines=[top + 10 * k for k in range(5)], spacing=10.0, x0=40, x1=760, crop_box=(40, top - 25, 760, top + 65),
                     system=0, index_in_system=idx, tokens=list(toks), confidences=[1.0] * len(toks), x_positions=list(xs))
    staves = [staff(150, 0), staff(300, 1)]
    cv2.rectangle(img, (410, 262), (440, 272), 0, -1)
    cv2.rectangle(img, (160, 112), (190, 122), 0, -1)
    seen = []

    def fake_ocr(crop, psm=7, whitelist=None):
        seen.append(crop.shape)
        return "rit."
    monkeypatch.setattr(tempo_mod, "ocr_text", fake_ocr)
    hits = tempo_mod.scan_tempo_words(img, staves)
    assert len(seen) == 2 and [(h["staff_in_system"], h["kind"], h["bar_in_system"]) for h in hits] == [(0, "rit", 0), (1, "rit", 1)]
    assert abs(hits[1]["x"] - 410) <= 6
    monkeypatch.setattr(tempo_mod, "ocr_text", lambda crop, psm=7, whitelist=None: "Allegro")
    hits = tempo_mod.scan_tempo_words(img, staves)
    assert [(h["staff_in_system"], h["kind"], h["bpm"]) for h in hits] == [(1, "absolute", 132)]
    monkeypatch.setattr(tempo_mod, "ocr_text", lambda crop, psm=7, whitelist=None: "r i t .")
    assert tempo_mod.scan_tempo_words(img, staves) == []


def test_tempo_word_scanner_takes_a_second_look_as_one_word(monkeypatch):
    # the line reader (psm 7) misreads a thin italic 'tempo'; the single-word pass (psm 8) at 96 px reads it
    import cv2
    from omr.inference import tempo as tempo_mod
    from omr.inference.page import Staff
    img = np.full((500, 800), 255, np.uint8)
    toks = "clef-G2 timeSignature-4/4 note-C4_whole barline note-F4_whole barline note-G4_whole barline".split()
    xs = [60, 90, 150, 420, 450, 600, 650, 750]
    for k in range(5):
        cv2.line(img, (40, 150 + 10 * k), (760, 150 + 10 * k), 0, 1)
    staff = Staff(lines=[150 + 10 * k for k in range(5)], spacing=10.0, x0=40, x1=760, crop_box=(40, 125, 760, 215),
                  system=0, index_in_system=0, tokens=list(toks), confidences=[1.0] * len(toks), x_positions=list(xs))
    cv2.rectangle(img, (430, 112), (470, 122), 0, -1)
    calls = []

    def fake_ocr(crop, psm=7, whitelist=None):
        calls.append((psm, crop.shape[0]))
        return "tempo" if psm == 8 else "LemMmpo"
    monkeypatch.setattr(tempo_mod, "ocr_text", fake_ocr)
    hits = tempo_mod.scan_tempo_words(img, [staff])
    assert [(h["staff_in_system"], h["kind"], h["bar_in_system"], h["ocr"]) for h in hits] == [(0, "a_tempo", 1, "tempo")]
    assert [p for p, _ in calls] == [7, 8] and calls[1][1] >= 96
    monkeypatch.setattr(tempo_mod, "ocr_text", lambda crop, psm=7, whitelist=None: "cresc.")
    assert tempo_mod.scan_tempo_words(img, [staff]) == []


def test_rit_returns_to_tempo_when_nothing_follows():
    toks = ("clef-G2 timeSignature-4/4 " + "note-C4_whole barline " * 6).split()
    part = Part(name="Fl", events=parse_sequence(toks))
    # a rit. alone: 0.85 x in its bar, 0.75 x in the next, then back in tempo
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[{"bar": 1, "kind": "rit", "word": "rit."}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 60.0)]
    assert tl.tempo_words[0]["until"] == 12.0
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[{"bar": 1, "kind": "rit", "word": "rit."},
                                                                    {"bar": 2, "kind": "a_tempo", "word": "tempo"}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 60.0)]
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[{"bar": 2, "kind": "a_tempo", "word": "a tempo"}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0)] and tl.tempo_words == []
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[{"bar": 5, "kind": "rit", "word": "rall."}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (20.0, 51.0)] and "until" not in tl.tempo_words[0]


def test_tempo_words_shape_the_tempo_map():
    toks = ("clef-G2 timeSignature-4/4 " + "note-C4_whole barline " * 6).split()
    words = [{"bar": 1, "kind": "rit", "word": "rit.", "factor": 0.75}, {"bar": 1, "kind": "rit", "word": "rit."},
             {"bar": 3, "kind": "a_tempo", "word": "a tempo"}, {"bar": 4, "kind": "relative", "word": "piu mosso", "factor": 1.15},
             {"bar": 0, "kind": "absolute", "word": "allegro", "bpm": 132}]
    tl = build_timeline(Score(parts=[Part(name="Fl", events=parse_sequence(toks))], tempo=60, tempo_words=words))
    tm = tl.literal_tempo_map()
    assert tm.points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 60.0), (16.0, 69.0)]
    assert [w["word"] for w in tl.tempo_words] == ["rit.", "a tempo", "piu mosso"]
    toks2 = ("clef-G2 timeSignature-4/4 note-C4_whole barline note-C4_whole barline tempo-90 note-C4_whole barline note-C4_whole barline").split()
    tl = build_timeline(Score(parts=[Part(name="Fl", events=parse_sequence(toks2))], tempo=60,
                              tempo_words=[{"bar": 1, "kind": "rit", "word": "rit."}, {"bar": 2, "kind": "absolute", "word": "lento", "bpm": 56}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 90.0)]
    assert [(float(t), b) for t, b in tl.tempo_marks] == [(4.0, 51.0), (8.0, 90)]


def test_hall_reverb_tail_and_levels():
    from omr.music.audio import hall_reverb
    sr = 22050
    x = np.zeros((sr, 2), np.float32)
    x[0] = 1.0
    y = hall_reverb(x, sr, wet=0.25)
    assert y.ndim == 2 and y.shape[1] == 2 and y.dtype == np.float32 and y.shape[0] > sr + int(1.5 * sr)
    assert float((y[sr // 2:] ** 2).sum()) > 0.0
    assert float(np.abs(y).max()) <= 1.0 and abs(float(np.abs(y).max()) - 10 ** (-1 / 20)) < 1e-3
    assert not np.allclose(y[sr // 2:sr, 0], y[sr // 2:sr, 1])
    assert hall_reverb(x, sr, wet=0.0) is x
    mono = hall_reverb(np.zeros(sr, np.float32), sr, wet=0.25)
    assert mono.shape[1] == 2 and float(np.abs(mono).max()) == 0.0


def test_studio_natural_audio_over_literal_midi():
    import pretty_midi
    from omr.music.studio import StudioOptions, produce
    sop = "clef-G2 timeSignature-4/4 " + " ".join("note-E5_quarter note-F5_quarter note-G5_half barline" for _ in range(6))
    bas = "clef-F4 timeSignature-4/4 " + " ".join("note-C3_half note-G2_half barline" for _ in range(6))
    sc = Score(parts=[Part(name="Flute", events=parse_sequence(sop.split()), program=73),
                      Part(name="Cello", events=parse_sequence(bas.split()), program=42)], tempo=72, title="d36")
    prefix = os.path.join(tempfile.mkdtemp(), "x")
    files, rep = produce(sc, prefix, StudioOptions(audio_style="natural", stems=False, player=False, musicxml=False))
    assert not [k for k in files if k.endswith("_error")], files
    assert rep["performance"]["profile"] == "natural" and rep["midi_performance"] == {"profile": "literal"}
    assert rep["audio"]["reverb"] == 0.25 and rep["audio"]["profile"] == "natural"
    assert len(pretty_midi.PrettyMIDI(files["midi"]).get_tempo_changes()[0]) == 1
    assert len(pretty_midi.PrettyMIDI(files["audio_midi"]).get_tempo_changes()[0]) > 1
    with wave.open(files["wav"], "rb") as w:
        assert w.getnchannels() == 2 and w.getnframes() > 0
    files, rep = produce(sc, prefix + "2", StudioOptions(stems=False, player=False, musicxml=False, analysis=False, audio=False))
    assert "audio_midi" not in files and rep["performance"]["profile"] == "literal" and "midi_performance" not in rep


def test_full_cli_options_default_to_natural_audio_and_reverb():
    import argparse
    from omr.music.studio import add_cli_options, options_from_args
    ap = argparse.ArgumentParser()
    ap.add_argument("--humanize", type=float, default=0.0)
    add_cli_options(ap)
    args = ap.parse_args([])
    opts = options_from_args(args, args.humanize, "")
    assert opts.style is None and opts.reverb == 0.25 and opts.audio_style is None
    assert ap.parse_args(["--reverb", "0"]).reverb == 0.0 and ap.parse_args(["--style", "romantic"]).style == "romantic"
    import inspect
    from omr.inference import full
    src = inspect.getsource(full.main)
    assert '"--tie-rescoring"' in src and 'opts.audio_style = "natural"' in src


def test_fermata_on_a_rest_counts_like_one_on_a_note_and_the_final_bar_holds():
    rest_f = "timeSignature-4/4 rest-half_fermata note-D5_half barline"
    tl = build_timeline(_score([("Flute", rest_f, None), ("Oboe", OB_FERMATA, None)]))
    assert tl.fermatas == [(Fraction(0), Fraction(2))] and tl.fermata_report == {"read": 2, "applied": 1, "rejected": 0}
    tl = build_timeline(_score([("Flute", rest_f, None), ("Oboe", OB_PLAIN, None)]))
    assert tl.fermatas == [] and tl.fermata_report["rejected"] == 1
    # a fermata on the last note holds the end: the piece runs 2 qn + 2 qn x 9/5 at 60 bpm
    tl = build_timeline(_score([("Flute", "timeSignature-4/4 note-C5_half note-D5_half_fermata barline", None),
                                ("Oboe", "timeSignature-4/4 note-E4_half note-F4_half_fermata barline", None)]))
    assert tl.fermatas == [(Fraction(2), Fraction(2))] and tl.fermata_report["applied"] == 1
    assert abs(tl.duration_seconds() - (2.0 + 2.0 * 1.8)) < 1e-9 and abs(tl.literal_tempo_map(1.0).seconds(4.0) - 4.0) < 1e-9
    tl = build_timeline(_score([("Flute", FL_FERMATA, _read(4)), ("Oboe", "timeSignature-4/4 rest-whole barline", None),
                                ("Horn", "timeSignature-4/4 note-E4_half note-F4_half barline", _read(4))]))
    assert tl.fermatas == [] and tl.fermata_report == {"read": 1, "applied": 0, "rejected": 1}


def test_scaling_bounds_and_the_events_it_leaves_alone():
    from omr.music.midi import render_part
    from omr.music.sync import synchronize_parts
    bass = "clef-F4 timeSignature-4/4 note-C3_whole barline note-C3_whole barline note-C3_whole barline"

    def run(upper):
        fixed, rep = synchronize_parts([parse_sequence(upper.split()), parse_sequence(bass.split())], scale_repairs=True)
        nl, _, total = render_part(fixed[0], expand=False, fermata_mult=Fraction(1))
        return (rep["scaled"], rep["padded"], rep["trimmed"]), total, [(n.start, n.duration) for n in nl]
    tail = " barline note-G4_whole barline note-G4_whole barline"
    rep, total, notes = run("clef-G2 timeSignature-4/4 note-C4_half note-D4_quarter" + tail)
    assert (rep, total) == ((1, 0, 0), 12) and notes[0][1] == Fraction(8, 3)
    rep, total, notes = run("clef-G2 timeSignature-4/4 note-C4_whole note-D4_quarter" + tail)
    assert (rep, total) == ((1, 0, 0), 12) and notes[0][1] == Fraction(16, 5)
    assert run("clef-G2 timeSignature-4/4 note-C4_half note-D4_eighth" + tail)[:2] == ((0, 1, 0), 12)
    assert run("clef-G2 timeSignature-4/4 note-C4_whole note-D4_quarter note-E4_eighth" + tail)[:2] == ((0, 0, 1), 12)
    rep, total, notes = run("clef-G2 timeSignature-4/4 note-C4_half note-D4_quarter note-E4_eighth tie barline "
                            "note-E4_quarter note-G4_half. barline note-G4_whole barline")
    assert rep == (1, 0, 0) and total == 12 and notes[2] == (Fraction(24, 7), Fraction(4, 7) + 1) and notes[3][0] == 5
    rep, total, notes = run("clef-G2 timeSignature-4/4 gracenote-B3_sixteenth note-C4_half note-D4_quarter note-E4_eighth" + tail)
    assert rep == (1, 0, 0) and total == 12 and notes[0][1] == Fraction(1, 8) and notes[0][1] + notes[1][1] == Fraction(16, 7)
    assert run("clef-G2 timeSignature-4/4 multirest-2 note-G4_whole barline") == ((0, 0, 0), 12, [(Fraction(8), Fraction(4))])


def test_rit_runs_out_at_its_own_bar_before_a_word_printed_there():
    toks = ("clef-G2 timeSignature-4/4 " + "note-C4_whole barline " * 6).split()
    part = Part(name="Fl", events=parse_sequence(toks))
    rit = {"bar": 1, "kind": "rit", "word": "rit."}
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[rit, {"bar": 3, "kind": "relative", "word": "piu mosso", "factor": 1.15}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 69.0)]
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[rit, {"bar": 3, "kind": "rit", "word": "rall."}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 51.0), (16.0, 45.0), (20.0, 60.0)]
    assert [(float(t), b) for t, b in tl.tempo_marks] == [(4.0, 51.0), (8.0, 45.0), (12.0, 51.0), (16.0, 45.0), (20.0, 60.0)]
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[rit, {"bar": 3, "kind": "a_tempo", "word": "a tempo"}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 60.0)]
    assert [(w["word"], w["time"], w["bpm_after"]) for w in tl.tempo_words] == [("rit.", 4.0, 45.0), ("a tempo", 12.0, 60.0)]
    tl = build_timeline(Score(parts=[part], tempo=60, tempo_words=[rit, {"bar": 1, "kind": "rit", "word": "rit"}]))
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (4.0, 51.0), (8.0, 45.0), (12.0, 60.0)] and len(tl.tempo_words) == 1


def test_tempo_word_text_edge_cases():
    from omr.inference.tempo import parse_tempo_word
    assert parse_tempo_word("rit").kind == "rit"
    assert (parse_tempo_word("molto rit. e dim.").word, parse_tempo_word("a tempo, dolce").kind) == ("rit.", "a_tempo")
    assert parse_tempo_word("Tempo di valse").kind == "a_tempo"  # harmless: it only restores the printed tempo
    assert parse_tempo_word("ritard") is not None and parse_tempo_word("contempo") is None


def test_movement_words_land_on_the_joined_bars():
    from omr.inference.symphony import assemble_movements
    bars = "clef-G2 timeSignature-4/4 " + "note-C5_whole barline " * 4
    first = _score([("Flute", bars, None)])
    second = _score([("Flute", bars.replace("C5", "D5"), None)], tempo_words=[{"bar": 1, "kind": "rit", "word": "rit."}])
    joined, _ = assemble_movements([first, second], ["I", "II"], pause_bars=1)
    tl = build_timeline(joined)
    # the pause is a multirest without a barline, so II's bar 1 is the joined score's bar 5, starting at 24 qn
    d5 = min(n.start for n in tl.notes if n.pitch == 74)
    bar1 = next(m for m in tl.measures if m.start == d5 + 4)
    assert (float(d5), float(bar1.start), bar1.index) == (20.0, 24.0, 5)
    assert [w["bar"] for w in joined.tempo_words] == [5] and tl.tempo_words[0]["time"] == 24.0
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (20.0, 60.0), (24.0, 51.0), (28.0, 45.0), (32.0, 60.0)]


def test_tempo_word_in_the_last_bar_of_a_system_falls_on_the_next_system(monkeypatch):
    from omr.inference import tempo as tempo_mod
    from omr.inference.instruments import InstrumentGuess
    from omr.inference.page import PageResult, Staff
    from omr.inference.symphony import RosterEntry, condensed_streams
    fl = "clef-G2 timeSignature-4/4 note-C5_whole barline note-D5_whole barline".split()
    vc = "clef-F4 timeSignature-4/4 note-C3_whole barline note-C3_whole barline".split()

    def staff(top, toks, sysno, idx):
        xs = [60 + 70 * k for k in range(len(toks))]
        return Staff(lines=[top + 10 * k for k in range(5)], spacing=10.0, x0=40, x1=700, crop_box=(40, top - 25, 700, top + 65),
                     system=sysno, index_in_system=idx, tokens=list(toks), confidences=[1.0] * len(toks), x_positions=xs)
    img = np.full((800, 760), 255, np.uint8)
    page = PageResult(angle=0.0, image=img, binary=np.zeros_like(img), n_systems=2, parts=[[0, 2], [1, 3]],
                      staves=[staff(100, fl, 0, 0), staff(250, vc, 0, 1), staff(450, fl, 1, 0), staff(600, vc, 1, 1)])
    roster = [RosterEntry(guess=InstrumentGuess("Flute", 73, 0, "ocr"), label="Flute", clef="G2", fifths=0, median_pitch=74),
              RosterEntry(guess=InstrumentGuess("Violoncello", 42, 0, "ocr"), label="Violoncello", clef="F4", fifths=0, median_pitch=50)]
    calls = []

    def fake_scan(image, staves, **kw):
        calls.append(len(staves))
        if len(calls) == 1:
            return [{"staff_in_system": 1, "word": "rit.", "kind": "rit", "factor": 0.75, "bpm": None, "x": 400, "bar_in_system": 2, "ocr": "rit."}]
        return [{"staff_in_system": 0, "word": "a tempo", "kind": "a_tempo", "factor": None, "bpm": None, "x": 500, "bar_in_system": 1, "ocr": "a tempo"},
                {"staff_in_system": 1, "word": "tempo", "kind": "a_tempo", "factor": None, "bpm": None, "x": 500, "bar_in_system": 1, "ocr": "tempo"}]
    monkeypatch.setattr(tempo_mod, "scan_tempo_words", fake_scan)
    res = condensed_streams([page], roster, detect_tempi=True, ocr_labels=False, align="position")
    rep = res.report
    assert calls == [2, 2]
    assert [(w["bar"], w["kind"], w["system"], w["staff"]) for w in rep["tempo_words"]] == [(2, "rit", 0, 1), (3, "a_tempo", 1, 2)]
    assert rep["system_repairs"] == sum(rep["system_repair_breakdown"].values())
    sc = Score(parts=[Part(name=r.label, events=ev, program=r.guess.program) for r, ev in zip(roster, res.part_events)], tempo=60,
               tempo_words=rep["tempo_words"])
    tl = build_timeline(sc)
    assert [float(m.start) for m in tl.measures] == [0.0, 4.0, 8.0, 12.0]
    assert tl.literal_tempo_map().points() == [(0.0, 60.0), (8.0, 51.0), (12.0, 60.0)]


def test_dry_render_is_the_old_wav_and_short_input_survives_the_room(monkeypatch):
    from omr.music import audio as audio_mod
    sr = 22050
    y = audio_mod.hall_reverb(np.ones(10, np.float32), sr, wet=0.25)  # shorter than the 20 ms pre-delay
    assert y.shape == (10 + len(audio_mod.hall_impulse_response(sr)) - 1, 2) and abs(float(np.abs(y).max()) - 10 ** (-1 / 20)) < 1e-3
    assert audio_mod.hall_reverb(np.zeros((0, 2), np.float32), sr, wet=0.25).shape[1] == 2
    sc = _score([("Flute", "clef-G2 timeSignature-4/4 note-C5_quarter note-D5_quarter note-E5_half barline", None)], tempo=90)
    d = tempfile.mkdtemp()
    audio_mod.score_to_wav(sc, os.path.join(d, "before.wav"))

    def no_soundfont(*a, **k):
        raise RuntimeError("no SoundFont")
    monkeypatch.setattr(audio_mod, "render_midi_soundfont", no_soundfont)
    wav, engine = audio_mod.render_best(sc, os.path.join(d, "x.mid"), os.path.join(d, "dry.wav"), "", reverb=0.0)
    with open(wav, "rb") as a, open(os.path.join(d, "before.wav"), "rb") as b:
        assert engine == "builtin" and a.read() == b.read()
    wav, _ = audio_mod.render_best(sc, os.path.join(d, "x.mid"), os.path.join(d, "wet.wav"), "", reverb=0.25)
    with wave.open(wav, "rb") as w, wave.open(os.path.join(d, "before.wav"), "rb") as before:
        assert w.getnchannels() == 2 and w.getnframes() > before.getnframes()


def test_players_follow_the_audio_performance():
    from omr.music.studio import StudioOptions, produce
    sop = "clef-G2 timeSignature-4/4 " + " ".join("note-E5_quarter note-F5_quarter note-G5_half barline" for _ in range(6))
    bas = "clef-F4 timeSignature-4/4 " + " ".join("note-C3_half note-G2_half barline" for _ in range(6))
    sc = _score([("Flute", sop, None), ("Cello", bas, None)], tempo=72)
    rendered = {}
    files, rep = produce(sc, os.path.join(tempfile.mkdtemp(), "p"), rendered=rendered,
                         opts=StudioOptions(audio_style="natural", stems=False, player=False, musicxml=False, audio=False))
    assert not [k for k in files if k.endswith("_error")], files
    assert rendered["performance"].profile_name == "natural" and rep["midi_performance"] == {"profile": "literal"}
    assert rendered["timeline"].fermata_report == {"read": 0, "applied": 0, "rejected": 0}
