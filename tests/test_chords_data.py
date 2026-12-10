"""Tests of the chord data path: MEI writer, engraved heads, register bound, corpus converter, crop cutter."""
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from omr.data.synth import (CHORD_CAPS, CHORD_RANGE_SP, CLEF_BOTTOM, STEPS, VOCAB_RANGE, MeasureEv, NoteEv, PartSpec,  # noqa: E402
                            Piece, _event_xml, _IdGen, chord_page_piece, key_alterations, layer2_bar, piece_to_mei,
                            random_piece, render_pages)
from make_page_crops import chord_table, heads_outside, stacks_of  # noqa: E402

PITCHED = ("note-", "gracenote-", "chord-")


def _diatonic(step, octv):
    return octv * 7 + STEPS.index(step)


def test_mei_writer_emits_chords_and_the_layer2_bar():
    ev = NoteEv(kind="note", step="F", octv=4, dur=1, xml_id="n1", chord=[("C", 4, 0, None), ("A", 3, -1, "f"), ("F", 3, 0, None)])
    xml = _event_xml(ev)
    assert xml.startswith('<chord xml:id="n1ch" dur="1">') and xml.endswith("</chord>") and xml.count("<note ") == 4
    assert re.findall(r'pname="(\w)" oct="(\d)"', xml) == [("f", "4"), ("c", "4"), ("a", "3"), ("f", "3")]
    assert 'xml:id="n1" pname="f" oct="4"' in xml and 'xml:id="n1c2" pname="a" oct="3" accid="f"' in xml
    assert ev.chord_tokens() == ["chord-C4", "chord-Ab3", "chord-F3"]
    meas = MeasureEv(events=[ev])
    assert meas.tokens() == ["note-F4_whole", "chord-C4", "chord-Ab3", "chord-F3", "barline"]
    ev.tie, ev.artic, ev.fermata = "i", "stacc", True
    assert meas.tokens()[-2] == "tie"
    assert ' tie="i"' in _event_xml(ev) and ' artic="stacc"' in _event_xml(ev) and ' fermata="above"' in _event_xml(ev)
    assert _event_xml(NoteEv(kind="note", step="G", octv=4, dur=8, xml_id="n2")).startswith("<note ")
    # labelled as two tied half stacks, engraved as a whole chord over a rest and a bass note
    rng = random.Random(0)
    meas2 = MeasureEv()
    last = layer2_bar(rng, meas2, _IdGen(), lo=12, hi=32, key_alt=key_alterations(-3), total=Fraction(4), caps=CHORD_CAPS)
    toks = meas2.tokens()
    first, second = meas2.events
    assert last is second and (first.dur, first.tie, second.dur, second.tie) == (2, "i", 2, "t")
    assert toks.count("tie") == 1 and toks[0] == f"note-{first.token()[5:]}" and toks[0].endswith("_half")
    assert second.chord[:-1] == first.chord and len(second.chord) == len(first.chord) + 1
    assert _diatonic(second.chord[-1][0], second.chord[-1][1]) < min(_diatonic(s, o) for s, o, _, _ in first.chord)
    assert sum(ev.ql() for ev in meas2.events) == Fraction(4)
    (held,), (rest, bass) = meas2.drawn
    assert (held.dur, held.chord, rest.kind, rest.dur, bass.kind, bass.dur) == (1, first.chord, "rest", 2, "note", 2)
    piece = Piece(parts=[PartSpec("Piano", "Pno.", ("F", 4), measures=[meas2])], fifths=-3, meter=(4, 4, None), n_measures=1)
    mei = piece_to_mei(piece)
    assert mei.count("<chord ") == 1 and 'dur="1"' in mei.split("<chord ")[1].split(">")[0]
    assert '<layer n="2">' in mei and mei.split('<layer n="2">')[1].lstrip().startswith("<rest ")
    pg = render_pages(piece, px_per_unit=0.11)[0]
    s = pg["staves"][0]
    assert len(s["heads"]) == len(first.chord) + 2 and len(s["rests"]) == 1 and s["rests"][0]["layer"] == 2
    assert sorted(h["pitch"] for h in s["heads"] if h["layer"] == 1) == sorted([held.token()[5:].split("_")[0]] + [f"{a}{'#' * c if c > 0 else 'b' * -c}{b}" for a, b, c, _ in held.chord])
    assert [h["pitch"] for h in s["heads"] if h["layer"] == 2] == [f"{bass.step}{'b' if bass.alter < 0 else ''}{bass.octv}"]
    assert s["tokens"] == ["clef-F4", "keySignature-EbM", "timeSignature-4/4"] + toks[:-1] + ["barline"]


def test_engraved_heads_match_the_label_tokens():
    rng = random.Random(3)
    n_staves = n_chords = 0
    for _ in range(3):
        piece = chord_page_piece(rng, p_layer2=0.0, range_sp=3.0)
        for pg in render_pages(piece, px_per_unit=0.1):
            for s in pg["staves"]:
                labelled = sorted(t.split("-", 1)[1].split("_")[0] for t in s["tokens"] if t.startswith(PITCHED))
                assert sorted(h["pitch"] for h in s["heads"]) == labelled
                assert all(h["box"][2] > h["box"][0] and h["box"][3] > h["box"][1] for h in s["heads"])
                assert sum(not h["main"] for h in s["heads"]) == sum(t.startswith("chord-") for t in s["tokens"])
                assert sum(h["grace"] for h in s["heads"]) == sum(t.startswith("gracenote-") for t in s["tokens"])
                n_staves += 1
                n_chords += sum(t.startswith("chord-") for t in s["tokens"])
    assert n_staves >= 6 and n_chords >= 50


def test_register_bound_and_caps():
    def check(piece, reach):
        n_tones = 0
        for part in piece.parts:
            clef = part.clef
            for m in part.measures:
                for layer in ([m.events] + (m.drawn or [])):
                    for i, ev in enumerate(layer):
                        if layer is m.events and m.clef_change is not None and m.clef_change[0] == i:
                            clef = (m.clef_change[1], m.clef_change[2])
                        if ev.kind not in ("note", "grace"):
                            continue
                        bottom = CLEF_BOTTOM[clef]
                        for step, octv in [(ev.step, ev.octv)] + [(s, o) for s, o, _, _ in ev.chord]:
                            d = _diatonic(step, octv)
                            assert bottom - reach <= d <= bottom + 8 + reach, (clef, step, octv, reach)
                            assert VOCAB_RANGE[0] <= d <= VOCAB_RANGE[1]
                        if ev.chord:
                            n_tones += len(ev.chord)
                            dens = "16th" if ev.dur >= 16 else ("8th" if ev.dur == 8 else "quarter")
                            assert 1 + len(ev.chord) <= CHORD_CAPS[dens] + (1 if m.drawn else 0)
                            assert [s for s, _, _, _ in ev.chord] and len({(s, o) for s, o, _, _ in ev.chord}) == len(ev.chord)
        return n_tones
    total = 0
    for seed in range(10):
        rng = random.Random(seed)
        piece = random_piece(rng, n_parts=2, n_measures=10, p_chord=0.5, range_sp=3.0, grand_staff=seed % 2 == 0,
                             p_layer2=0.3, p_clef_change=0.3)
        total += check(piece, 6)
    assert total > 300
    rng = random.Random(0)
    check(random_piece(rng, n_parts=2, n_measures=8), 3)  # the monophonic default: 1.5 spacings
    assert not any(ev.chord for part in random_piece(random.Random(1), n_parts=2, n_measures=6).parts
                   for m in part.measures for ev in m.events)
    pre = os.path.join(REPO, "output", "d37", "precheck.json")
    if os.path.exists(pre):
        final = json.load(open(pre))["final"]
        assert final["clean"] and final["chord_caps"] == CHORD_CAPS and final["range_sp"] == CHORD_RANGE_SP


def test_corpus_keeps_chords_chordifies_homorhythmic_voices_and_windows():
    from music21 import chord as m21chord, clef as m21clef, key as m21key, meter as m21meter, note as m21note, stream
    import omr.data.corpus as C
    from omr.data.corpus import piece_from_music21, pieces_from_music21_windows, qualified_key

    def voices(*lines):
        m = stream.Measure()
        for line in lines:
            v = stream.Voice()
            for p, ql in line:
                v.append(m21note.Note(p, quarterLength=ql) if p else m21note.Rest(quarterLength=ql))
            m.insert(0, v)
        return m

    def score(part_cls=stream.Part):
        s = stream.Score()
        p = part_cls()
        p.partName = "Piano"
        m1 = stream.Measure(number=1)
        m1.append([m21clef.TrebleClef(), m21key.KeySignature(-3), m21meter.TimeSignature("4/4")])
        m1.append(m21chord.Chord(["C4", "Eb4", "G4"], quarterLength=2.0))
        m1.append(m21note.Note("D4", quarterLength=1.0))
        m1.append(m21note.Rest(quarterLength=1.0))
        m2 = voices([("G4", 2.0), ("F4", 2.0)], [("Eb4", 2.0), ("D4", 2.0)])
        m3 = voices([("G4", 4.0)], [("Eb4", 2.0), ("D4", 2.0)])
        m4, m5, m6, m7 = (stream.Measure(number=k) for k in (4, 5, 6, 7))
        m4.append(m21chord.Chord(["Ab3", "C4", "Eb4", "Ab4"], quarterLength=4.0))
        m5.append([m21note.Note("Bb4", quarterLength=2.0), m21chord.Chord(["G4", "Bb4"], quarterLength=2.0)])
        m6.append([m21note.Note("B0", quarterLength=4.0)])
        m7.append([m21chord.Chord(["Eb4", "G4"], quarterLength=4.0)])
        for k, m in enumerate((m1, m2, m3, m4, m5, m6, m7), 1):
            m.number = k
            p.append(m)
        s.insert(0, p)
        return s

    s = score()
    assert piece_from_music21(s, chords=True) is None and "homorhythmic" in C.LAST_REASON
    mono = piece_from_music21(s, chords=False)
    assert mono is not None and mono.braces == [] and mono.parts[0].measures[0].tokens() == ["note-G4_half", "note-D4_quarter", "rest-quarter", "barline"]
    wins = pieces_from_music21_windows(s, max_measures=40, min_measures=2, chords=True)
    assert [span for _, span in wins] == [(1, 2), (4, 5)]  # bar 3 (voices) and bar 6 (B0) break the windows
    a, b = wins[0][0], wins[1][0]
    assert (a.fifths, a.meter, a.n_measures) == (-3, (4, 4, None), 2)
    assert a.parts[0].measures[0].tokens() == ["note-G4_half", "chord-Eb4", "chord-C4", "note-D4_quarter", "rest-quarter", "barline"]
    assert a.parts[0].measures[1].tokens() == ["note-G4_half", "chord-Eb4", "note-F4_half", "chord-D4", "barline-final"]
    assert b.parts[0].measures[0].tokens() == ["note-Ab4_whole", "chord-Eb4", "chord-C4", "chord-Ab3", "barline"]
    assert b.parts[0].measures[1].tokens() == ["note-Bb4_half", "note-Bb4_half", "chord-G4", "barline-final"]
    assert a.parts[0].measures[0].events[0].chord == [("E", 4, -1, "f"), ("C", 4, 0, None)]
    s2 = stream.Score()
    for clef_cls, pitches in ((m21clef.TrebleClef, ["C5", "E5"]), (m21clef.BassClef, ["C3", "G3"])):
        p = stream.PartStaff()
        p.partName = "Piano"
        for k in range(1, 5):
            m = stream.Measure(number=k)
            if k == 1:
                m.append([clef_cls(), m21meter.TimeSignature("3/4")])
            m.append(m21chord.Chord(pitches, quarterLength=3.0))
            p.append(m)
        s2.insert(0, p)
    wins2 = pieces_from_music21_windows(s2, chords=True)
    assert len(wins2) == 1 and wins2[0][0].braces == [(0, 1)] and [p.program for p in wins2[0][0].parts] == [0, 0]
    assert [p.clef for p in wins2[0][0].parts] == [("G", 2), ("F", 4)]
    assert wins2[0][0].parts[1].measures[0].tokens() == ["note-G3_half.", "chord-C3", "barline"]
    assert piece_from_music21(s2, chords=False).braces == []
    assert qualified_key(r"C:\py\music21\corpus\schoenberg\opus19\movement2.mxl") == "schoenberg/opus19/movement2"
    assert qualified_key("bwv846.mxl") == "bwv846"


def test_crop_cutter_drops_staves_with_heads_outside_and_reports_the_chord_table():
    g = {"heads": [{"box": [10.0, 20.0, 30.0, 40.0]}, {"box": [100.0, 5.0, 120.0, 25.0]}]}
    assert heads_outside(g, (0, 10, 500, 60)) == 1 and heads_outside(g, (0, 4, 500, 60)) == 0
    assert heads_outside(g, (0, 4, 500, 39)) == 0 and heads_outside(g, (0, 4, 500, 37)) == 1  # inclusive rows + 1 px slack
    assert heads_outside(g, (0, 8, 1000, 120), scale=2.0) == 0 and heads_outside({}, (0, 0, 1, 1)) == 0
    toks = "clef-G2 note-C5_half chord-A4 chord-F4 note-D5_sixteenth chord-C5 note-E5_eighth chord-C5 chord-A4 chord-G4 note-F5_quarter barline".split()
    assert stacks_of(toks) == [("C5", "half", ["A4", "F4"]), ("D5", "sixteenth", ["C5"]), ("E5", "eighth", ["C5", "A4", "G4"]), ("F5", "quarter", [])]
    t = chord_table([{"semantic": toks}])
    assert (t["notes"], t["stacks"], t["chord_tones"]) == (4, 3, 6)
    assert t["tones_by_size_density"] == {"2x16th": 1, "3xquarter": 2, "4x8th": 3}
    assert abs(t["share_with_second"] - 2 / 3) < 1e-3 and abs(t["share_hollow"] - 1 / 3) < 1e-3
    if "vocab" in t:
        assert t["vocab"]["oov_tokens"] == 0
    rng = random.Random(7)
    piece = chord_page_piece(rng, range_sp=3.0, p_layer2=0.3)
    pg = render_pages(piece, px_per_unit=0.1)[0]
    tmp = tempfile.mkdtemp()
    import cv2
    cv2.imwrite(os.path.join(tmp, "page.png"), pg["image"])
    json.dump([{"file": "page.png", "staves": pg["staves"], "boxes": [], "labels": [], "parts": []}], open(os.path.join(tmp, "meta.json"), "w"))
    out = os.path.join(tmp, "crops")
    subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_page_crops.py"), "--meta", os.path.join(tmp, "meta.json"),
                    "--start", "0", "--out-dir", out], check=True, capture_output=True)
    report = json.load(open(os.path.join(out, "report.json")))
    index = json.load(open(os.path.join(out, "index.json")))
    assert report["staves_dropped_outside_crop_y"] == 0 and report["heads_outside_crop_y"] == 0
    assert report["staves_kept"] + report["staves_unmatched"] + report["staves_dropped_outside_crop"] == len(pg["staves"])
    assert len(index) == report["staves_kept"] > 0
    assert all(os.path.exists(os.path.join(REPO, "data", e["image"])) or os.path.exists(os.path.join(out, os.path.basename(e["image"]))) for e in index)
    assert report["chords"]["chord_tones"] > 0 and all(5 <= s["crop_h"] / s["spacing"] <= 12.5 for s in report["staves"])
