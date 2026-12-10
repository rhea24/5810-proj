"""Tests for the music side: ensemble timeline, analysis, AI performer, arranger, symphony mode, player."""
import os
import sys
import tempfile
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.music.midi import Part, Score, render_part  # noqa: E402
from omr.music.semantic import parse_sequence  # noqa: E402


def _cadence_score():
    sop = "clef-G2 timeSignature-4/4 note-E5_whole barline note-F5_whole barline note-D5_whole barline note-C5_whole_fermata barline-final"
    alt = "clef-G2 timeSignature-4/4 note-C5_whole barline note-C5_whole barline note-B4_whole barline note-G4_whole barline-final"
    ten = "clef-F4 timeSignature-4/4 note-G3_whole barline note-A3_whole barline note-G3_whole barline note-E3_whole barline-final"
    bas = "clef-F4 timeSignature-4/4 note-C3_whole barline note-F2_whole barline note-G2_whole barline note-C2_whole barline-final"
    return Score(parts=[Part(name=n, events=parse_sequence(t.split()), program=52)
                        for n, t in (("Soprano", sop), ("Alto", alt), ("Tenor", ten), ("Bass", bas))], tempo=60, title="cadence")


def test_fermata_holds_the_whole_ensemble():
    import pretty_midi
    from omr.music.timeline import build_timeline, literal_performance, write_performance_midi

    def second_onsets(fl_tokens, ob_tokens):
        fl, ob = parse_sequence(fl_tokens.split()), parse_sequence(ob_tokens.split())
        tl = build_timeline(Score(parts=[Part(name="Flute", events=fl, program=73), Part(name="Oboe", events=ob, program=68)], tempo=60))
        path = os.path.join(tempfile.mkdtemp(), "f.mid")
        write_performance_midi(tl, literal_performance(tl), path)
        pm = pretty_midi.PrettyMIDI(path)
        return tl, sorted(n.start for inst in pm.instruments for n in inst.notes)[2:]

    tl, second = second_onsets("timeSignature-4/4 note-C5_half_fermata note-D5_half barline",
                               "timeSignature-4/4 note-E4_half_fermata note-F4_half barline")
    assert tl.fermatas and float(tl.fermatas[0][0]) == 0.0
    assert abs(second[0] - second[1]) < 1e-3
    assert second[0] > 2.0 * 1.5
    tl, second = second_onsets("timeSignature-4/4 note-C5_half_fermata note-D5_half barline",
                               "timeSignature-4/4 note-E4_half note-F4_half barline")
    assert not tl.fermatas and tl.fermata_report == {"read": 1, "applied": 0, "rejected": 1}
    assert abs(second[0] - second[1]) < 1e-3 and abs(second[0] - 2.0) < 1e-3


def test_channel_allocation_for_a_symphony():
    from omr.music.timeline import PartInfo, allocate_channels, program_family
    progs = [73, 73, 68, 68, 71, 71, 70, 70, 60, 60, 56, 56, 57, 58, 47, 40, 40, 41, 42, 43, 46, 0]
    parts = [PartInfo(name=f"p{i}", program=p, family=program_family(p)) for i, p in enumerate(progs)]
    parts.append(PartInfo(name="Percussion", program=0, is_percussion=True, family="percussion"))
    ch = allocate_channels(parts)
    assert ch[-1] == 9 and all(c != 9 for c in ch[:-1]) and all(0 <= c < 16 for c in ch)
    by_prog = {}
    for c, p in zip(ch[:-1], progs):
        by_prog.setdefault(c, set()).add(p)
    assert all(len(v) == 1 for v in by_prog.values())


def test_stems_line_up_with_the_full_mix():
    import pretty_midi
    from omr.music.midi import write_midi, write_part_midis
    sc = _cadence_score()
    d = tempfile.mkdtemp()
    full = pretty_midi.PrettyMIDI(write_midi(sc, os.path.join(d, "full.mid"), profile="romantic"))
    stems = write_part_midis(sc, os.path.join(d, "s"), profile="romantic")
    assert len(stems) == 4
    bass_full = sorted(n.start for n in full.instruments[3].notes)
    bass_stem = sorted(n.start for n in pretty_midi.PrettyMIDI(stems[3]).instruments[0].notes)
    assert max(abs(a - b) for a, b in zip(bass_full, bass_stem)) < 1e-3


def test_analysis_key_romans_cadence():
    from omr.music.analysis import analyze_score
    an = analyze_score(_cadence_score())
    assert an.key.name == "C major"
    romans = [c.roman for c in an.chords]
    assert romans == ["I", "IV", "V", "I"], romans
    assert any(c.kind == "PAC" for c in an.cadences)
    assert an.melody_share()[0][0] == "Soprano"
    assert len(an.tension) == 16


def test_roman_numeral_spelling():
    from omr.music.analysis import Key, roman_numeral
    c = Key(0, "major")
    assert roman_numeral(7, "dom7", 11, c)[0] == "V65"
    assert roman_numeral(2, "dom7", 2, c, next_root=7)[0] == "V7/V"
    assert roman_numeral(11, "dim", 2, c)[0] == "vii°6"
    a = Key(9, "minor")
    assert roman_numeral(4, "maj", 4, a)[0] == "V" and roman_numeral(9, "maj", 9, a)[0] == "I"   # Picardy third


def test_performance_rules_and_text_profiles():
    from omr.music.performance import perform, profile_from_text
    from omr.music.timeline import build_timeline, literal_performance
    tl = build_timeline(_cadence_score())
    lit = literal_performance(tl)
    assert len(set(lit.tempo_map.bpm)) <= 2  # constant tempo (+ the fermata hold)
    rom = perform(tl, "romantic")
    assert rom.tempo_map.bpm_at(15.5) < rom.tempo_map.bpm_at(4.0)
    assert max(rom.velocity) - min(rom.velocity) > 10
    p, notes = profile_from_text("very slow and sad")
    assert p.tempo_scale < 0.8 and notes
    assert profile_from_text("swing it, jazzy")[0].swing > 0.5
    assert profile_from_text("play it like Bach")[0].base_style == "baroque"
    assert profile_from_text("at 72 bpm")[0].tempo_scale == -72.0


def test_learn_profile_recovers_a_style():
    from dataclasses import replace
    from omr.music.convert import score_from_corpus
    from omr.music.performance import STYLES, learn_profile, perform
    from omr.music.timeline import build_timeline, write_performance_midi
    tl = build_timeline(score_from_corpus("bach/bwv66.6"))
    true = replace(STYLES["romantic"], timing_jitter_ms=0, velocity_jitter=0, melody_lead_ms=0, chord_spread_ms=0)
    path = os.path.join(tempfile.mkdtemp(), "perf.mid")
    write_performance_midi(tl, perform(tl, true), path)
    learned, rep = learn_profile(tl, path)
    assert rep["matched_notes"] >= 0.95 * len(tl.notes) and rep["tempo_r2"] > 0.9
    assert abs(learned.phrase_rubato - true.phrase_rubato) < 0.03
    assert abs(learned.final_ritard - true.final_ritard) < 0.12
    assert abs(learned.melody_lead - true.melody_lead) < 3


def test_harmonize_and_embellish_keep_the_bar_grid():
    from omr.music.analysis import analyze_score
    from omr.music.arrange import embellish, harmonize
    from omr.music.convert import score_from_corpus
    sc = score_from_corpus("bach/bwv66.6")
    mel = Score(parts=[sc.parts[0]], tempo=80)
    total = render_part(mel.parts[0].events, fermata_mult=Fraction(1))[2]
    for style in ("chorale", "piano", "jazz"):
        h, rep = harmonize(mel, 0, style)
        assert len(h.parts) > 1 and rep["progression"]
        assert all(render_part(p.events, fermata_mult=Fraction(1))[2] == total for p in h.parts), style
    h, _ = harmonize(mel, 0, "chorale")
    assert len(analyze_score(h).parallels) == 0
    e, applied = embellish(mel, 0, "baroque", 1.0)
    assert applied and render_part(e.parts[0].events, fermata_mult=Fraction(1))[2] == total
    assert any(ev.extra.get("added") for ev in e.parts[0].events)


def test_reduction_and_transposition():
    from omr.music.arrange import piano_reduction, spell, transpose_for_instrument
    sc = _cadence_score()
    red = piano_reduction(sc)
    assert [p.group for p in red.parts] == ["Piano", "Piano"]
    assert all(render_part(p.events, fermata_mult=Fraction(1))[2] == Fraction(16) for p in red.parts)
    first = next(e for e in red.parts[0].events if e.kind == "note")
    assert sorted([first.midi] + first.extra["chord"]) == [72, 76]
    low = next(e for e in red.parts[1].events if e.kind == "note")
    assert sorted([low.midi] + low.extra.get("chord", [])) == [48, 55]
    cl, info = transpose_for_instrument(sc, 0, "Clarinet")
    assert info["transposition"] == -2
    notes = [e for e in cl.parts[0].events if e.kind == "note"]
    assert notes[0].midi + cl.parts[0].transpose == 76
    assert notes[0].pitch == "F#5" or notes[0].pitch.startswith("F#")
    assert spell(65, 3) == "E#4" and spell(70, 0) == "Bb4" and spell(66, 0) == "F#4"


def test_musicxml_chords_pickup_and_no_spurious_naturals():
    from omr.music.arrange import note_event
    from omr.music.musicxml import write_musicxml
    evs = parse_sequence("clef-G2 keySignature-DM timeSignature-4/4 note-A4_quarter barline".split())
    evs[-2] = note_event(69, Fraction(1), 2, chord=[62, 66])
    evs += parse_sequence("note-D5_whole barline".split())
    path = os.path.join(tempfile.mkdtemp(), "c.musicxml")
    xml = open(write_musicxml(Score(parts=[Part(name="Piano", events=evs)]), path), encoding="utf-8").read()
    assert "<chord" in xml
    assert 'number="0"' in xml  # the one-beat first bar is a pick-up
    assert "<accidental>natural</accidental>" not in xml


def test_symphony_alignment_with_hidden_staves():
    from omr.inference.instruments import InstrumentGuess
    from omr.inference.symphony import RosterEntry, StaffFeatures, align_staves, label_number, match_instrument
    names = [("Flute", "G2", 79), ("Oboe", "G2", 74), ("Bassoon", "F4", 50), ("Violin", "G2", 76), ("Violoncello", "F4", 48)]
    roster = [RosterEntry(guess=InstrumentGuess(name=match_instrument(n).name, program=0, transpose=0, source="ocr", text=n),
                          label=n, clef=c, fifths=0, median_pitch=m) for n, c, m in names]
    feats = [StaffFeatures(clef="G2", fifths=0, median_pitch=73, label="Ob.", guess=match_instrument("Ob.")),
             StaffFeatures(clef="G2", fifths=0, median_pitch=77, label="Vln.", guess=match_instrument("Vln.")),
             StaffFeatures(clef="F4", fifths=0, median_pitch=47, label="", guess=None)]
    assert align_staves(feats, roster) == [1, 3, 4]
    feats2 = [StaffFeatures(clef="G2", fifths=0, median_pitch=78), StaffFeatures(clef="F4", fifths=0, median_pitch=47)]
    assert align_staves(feats2, roster)[1] == 4
    assert label_number("Vln. II") == 2 and label_number("Horn 1") == 1 and label_number("Flute") is None


def test_per_system_sync_and_movements():
    from omr.inference.symphony import assemble_movements, estimate_meter, sync_system
    a = "clef-G2 note-C5_quarter note-D5_quarter barline note-E5_half barline".split()
    b = "clef-G2 note-C4_quarter note-D4_quarter note-E4_quarter barline note-F4_half barline".split()
    c = "clef-F4 note-C3_half barline note-F3_half barline".split()
    evs, n_bars, _ = sync_system([a, b, c], "timeSignature-2/4")
    assert n_bars == 2 and all(render_part(e, fermata_mult=Fraction(1))[2] == Fraction(4) for e in evs)
    assert estimate_meter([("clef-G2 " + " barline ".join(["note-C5_quarter note-D5_quarter note-E5_quarter"] * 4)).split()]) == "timeSignature-3/4"
    m1 = Score(parts=[Part(name="Violin", events=parse_sequence("timeSignature-2/4 note-A4_half barline".split()), program=40)], tempo=120)
    m2 = Score(parts=[Part(name="Violin", events=parse_sequence("timeSignature-3/4 note-B4_half. barline".split()), program=40),
                      Part(name="Trombone", events=parse_sequence("timeSignature-3/4 note-B2_half. barline".split()), program=57)], tempo=60)
    sym, rep = assemble_movements([m1, m2], ["I", "II"])
    lens = [render_part(p.events, fermata_mult=Fraction(1))[2] for p in sym.parts]
    assert [p.name for p in sym.parts] == ["Violin", "Trombone"] and len(set(lens)) == 1
    assert [r["bars"] for r in rep] == [1, 1]
    vv = Score(parts=[Part(name="Violin", events=parse_sequence("timeSignature-2/4 note-A5_half barline".split()), program=40),
                      Part(name="Violin", events=parse_sequence("timeSignature-2/4 note-A4_half barline".split()), program=40)])
    sym2, _ = assemble_movements([vv, vv], ["I", "II"])
    assert len(sym2.parts) == 2
    assert [e.midi for e in sym2.parts[1].events if e.kind == "note"] == [69, 69]


def test_player_page_links_notes_to_times():
    import json
    import re
    from omr.music.player import write_player
    out = os.path.join(tempfile.mkdtemp(), "p.html")
    write_player(_cadence_score(), out)
    html = open(out, encoding="utf-8").read()
    data = json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))
    ids = set(re.findall(r'class="note" id="([^"]+)"', html)) | set(re.findall(r'id="([^"]+)" class="note"', html))
    on = {i for e in data["events"] for i in e["on"]}
    assert on and on <= ids
    ts = [e["t"] for e in data["events"]]
    assert ts == sorted(ts) and data["chords"][0]["rn"] == "I"


def test_studio_produces_everything():
    from omr.music.studio import StudioOptions, produce
    prefix = os.path.join(tempfile.mkdtemp(), "x")
    files, rep = produce(_cadence_score(), prefix, StudioOptions(style="romantic", minus_one=True, reduction=True,
                                                                 embellish=0.5, audio=False, transpose=[(0, "Clarinet")]))
    for k in ("midi", "part_midis", "minus_one", "analysis", "player", "reduction_midi", "transposed", "profile"):
        assert k in files, (k, files)
    assert not [k for k in files if k.endswith("_error")], files
    assert rep["analysis"]["key"] == "C major"
