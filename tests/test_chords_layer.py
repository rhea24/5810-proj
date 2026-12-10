"""Tests of the shared chord layer: chord token, parser, synchroniser, MIDI renderer, key guard, evaluator."""
import inspect
import json
import os
import sys
import tempfile
import time
from fractions import Fraction

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.data.vocab import Vocab, chord_tokens  # noqa: E402
from omr.eval.metrics import (align_bars, bar_pitch_sets, error_kinds, evaluate_sequences, per_category_errors,  # noqa: E402
                              sort_stacks, staff_level_summary, token_bar_pitch_f1)
from omr.music.midi import Part, Score, render_part  # noqa: E402
from omr.music.semantic import drop_midbar_key_changes, fold_chords, parse_sequence, parse_token, summarize  # noqa: E402
from omr.music.sync import _split_at, _trim, repair_barlines, split_measures, synchronize_parts  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2 = os.path.join(REPO, "data", "vocab", "semantic_v2.json")
V3 = os.path.join(REPO, "data", "vocab", "semantic_v3.json")


def _need_vocab_files():
    if not (os.path.exists(V2) and os.path.exists(V3)):
        pytest.skip("the vocabulary files live in the untracked data/ folder (scripts/build_semantic_v3.py writes v3)")


def test_chord_token_round_trip_and_vocabulary():
    e = parse_token("chord-Ab3")
    assert (e.kind, e.pitch, e.midi, e.duration) == ("chord", "Ab3", 56, None)
    assert parse_token("chord-C#5_quarter").midi == 73
    small = ["barline", "clef-G2", "note-C4_quarter", "note-C4_half", "note-Bb3_eighth.", "gracenote-D5_sixteenth", "rest-quarter"]
    assert chord_tokens(small) == ["chord-Bb3", "chord-C4"]
    _need_vocab_files()
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    from build_semantic_v3 import dump, training_extension, v3_tokens
    v2 = json.load(open(V2, encoding="utf-8"))
    v3 = json.load(open(V3, encoding="utf-8"))
    base = v2 + chord_tokens(v2)
    assert v3 == v3_tokens() and v3[:len(base)] == base
    assert len(v2) == 2286 and len(base) == 2382 and sum(t.startswith("chord-") for t in base) == 96
    ext = v3[len(base):]
    assert ext == sorted(ext) and not set(ext) & set(base) and ext == training_extension(base)
    assert dump(v3) == open(V3, "rb").read() and dump(v2) == open(V2, "rb").read()
    note_pitches = {t[len("note-"):].split("_", 1)[0] for t in v2 if t.startswith("note-")}
    assert {t[len("chord-"):] for t in base if t.startswith("chord-")} == note_pitches
    voc = Vocab.load(V3)
    toks = "clef-F4 keySignature-EbM timeSignature-C/ note-F3_whole chord-C3 chord-Ab2 barline".split()
    assert voc.decode(voc.encode(toks)) == toks and voc.stoi["chord-Ab2"] > voc.stoi["timeSignature-C/"]


def test_fold_writes_the_tones_into_the_preceding_note():
    toks = ("clef-G2 timeSignature-4/4 note-F4_whole chord-C4 chord-Ab3 chord-F3 barline "
            "chord-G3 note-C4_quarter chord-C4 chord-E4 chord-E4 rest-quarter chord-E4 gracenote-B3_sixteenth chord-D4 "
            "note-D4_half barline").split()
    evs = parse_sequence(toks)
    assert len(evs) == len(toks) and [e.token for e in evs] == toks
    assert evs[2].extra["chord"] == [60, 56, 53]
    assert evs[8].extra["chord"] == [64]
    assert [e.token for e in evs if e.extra.get("orphan")] == ["chord-G3", "chord-E4", "chord-D4"]
    assert "chord" not in evs[16].extra
    assert fold_chords(evs) == 0 and evs[2].extra["chord"] == [60, 56, 53]
    s = summarize(evs)
    assert (s["n_notes"], s["n_chord_tones"], s["n_chord_orphans"]) == (4, 9, 3)
    hand = parse_sequence("note-C5_quarter chord-E4".split())
    assert hand[0].extra["chord"] == [64] and hand[1].extra.get("folded") is True


def test_chord_tones_are_untimed_in_the_synchroniser():
    chords = ("clef-G2 timeSignature-4/4 note-C5_quarter chord-G4 chord-E4 note-D5_quarter chord-B4 chord-G4 "
              "note-E5_quarter chord-C5 chord-G4 note-F5_quarter chord-D5 chord-A4 barline").split()
    plain = "clef-F4 timeSignature-4/4 note-C3_whole barline".split()
    ms = split_measures(parse_sequence(chords))
    assert len(ms) == 1 and ms[0].duration() == Fraction(4)
    fixed, report = synchronize_parts([parse_sequence(chords), parse_sequence(plain)])
    assert report["padded"] == report["trimmed"] == report["split_or_merged"] == 0
    assert [e.token for e in fixed[0]] == chords
    assert render_part(fixed[0])[2] == render_part(fixed[1])[2] == Fraction(4)
    assert len(render_part(fixed[0])[0]) == 12
    missed = parse_sequence("timeSignature-4/4 note-C4_whole chord-E4 note-D4_whole chord-F4 barline".split())
    ms = repair_barlines(split_measures(missed))
    assert [[e.token for e in m.events] for m in ms] == [["timeSignature-4/4", "note-C4_whole", "chord-E4"],
                                                          ["note-D4_whole", "chord-F4"]]
    straddle = parse_sequence("timeSignature-4/4 note-C4_half note-D4_whole chord-F4 note-E4_half barline".split())
    a, b = _split_at(split_measures(straddle)[0], Fraction(4))
    assert [e.token for e in a.events] == ["timeSignature-4/4", "note-C4_half", "note-D4_whole~", "chord-F4", "tie"]
    assert [e.token for e in b.events] == ["note-D4_whole~", "chord-F4", "note-E4_half"]
    notes, _, total = render_part(a.events + [a.barline] + b.events + [b.barline])
    assert total == Fraction(8)
    assert sorted((n.midi, n.start, n.duration) for n in notes) == [(60, 0, 2), (62, 2, 4), (64, 6, 2), (65, 2, 4)]
    full = split_measures(parse_sequence("note-C4_half chord-E4 note-D4_half chord-F4 note-E4_quarter chord-G4".split()))[0]
    assert [e.token for e in _trim(full, Fraction(4)).events] == ["note-C4_half", "chord-E4", "note-D4_half", "chord-F4"]
    cut = _trim(full, Fraction(3)).events
    assert [e.token for e in cut] == ["note-C4_half", "chord-E4", "note-D4_half", "chord-F4"] and cut[2].duration == Fraction(1)
    assert [e.token for e in _trim(full, Fraction(1)).events] == ["note-C4_half", "chord-E4"]


def test_midi_renders_the_tones_with_the_main_note():
    toks = "clef-G2 timeSignature-4/4 dynamic-ff artic-staccato note-C5_half chord-E4 chord-G4 rest-half barline".split()
    notes, _, total = render_part(parse_sequence(toks))
    assert total == Fraction(4) and [n.midi for n in notes] == [72, 64, 67]
    assert all(n.start == 0 and n.duration == Fraction(2) and n.velocity == 102 and n.staccato for n in notes)
    assert [n.chord for n in notes] == [False, True, True] and {n.source_idx for n in notes} == {4}
    toks = "note-C5_half chord-E4 chord-G4 tie note-C5_half chord-E4 chord-A4 barline".split()
    notes, _, _ = render_part(parse_sequence(toks))
    assert sorted((n.midi, n.start, n.duration) for n in notes) == [(64, 0, 4), (67, 0, 2), (69, 2, 2), (72, 0, 4)]


def test_tie_lookback_covers_two_six_tone_chords_and_grace_notes():
    s1 = "note-C5_quarter chord-A4 chord-F4 chord-C4 chord-A3 chord-F3"
    s2 = "note-C5_quarter chord-G4 chord-E4 chord-B3 chord-G3 chord-E3"
    s3 = "note-C5_quarter chord-Ab4 chord-F4 chord-D4 chord-B3 chord-G3"
    toks = f"gracenote-D5_sixteenth gracenote-E5_sixteenth {s1} tie {s2} tie {s3} tie {s1} barline".split()
    notes, _, total = render_part(parse_sequence(toks))
    assert total == Fraction(4) and len(notes) == 20  # 2 grace + 6 + 5 new + 3 new + 4 new
    top = [n for n in notes if n.midi == 72 and not n.grace]
    assert len(top) == 1 and top[0].duration == Fraction(4) - Fraction(1, 4)  # the grace notes steal 1/4
    held_main = notes.index(top[0])
    assert len(notes) - held_main - 1 >= 15 > 12
    assert sorted((n.start, n.duration) for n in notes if n.midi == 65) == [(Fraction(1, 4), Fraction(3, 4)), (2, 2)]
    assert [(n.start, n.duration) for n in notes if n.midi == 59] == [(1, 2)]
    assert all(n.duration > 0 for n in notes)


def test_performer_rolls_a_chord_upward():
    from omr.music.performance import perform
    from omr.music.timeline import build_timeline
    toks = "clef-G2 timeSignature-4/4 note-G5_whole chord-C5 chord-E4 chord-G3 barline note-C5_whole chord-E4 chord-G4 barline".split()
    score = Score(parts=[Part(name="Piano", events=parse_sequence(toks), program=0)], tempo=60)
    tl = build_timeline(score)
    perf = perform(tl, "romantic")  # chord_spread_ms 18 in the romantic style
    first = [i for i, n in enumerate(tl.notes) if n.start == 0]
    onsets = {tl.notes[i].pitch: perf.note_times(tl, i)[0] for i in first}
    assert len(onsets) == 4 and sorted(onsets, key=onsets.get) == sorted(onsets)
    assert abs((onsets[79] - onsets[55]) - 3 * 0.018) < 1e-6


def test_guard_drops_only_mid_bar_key_signatures():
    toks = ("clef-G2 keySignature-EbM timeSignature-4/4 note-C5_quarter keySignature-GM note-D5_half chord-B4 keySignature-FM "
            "rest-quarter barline keySignature-FM clef-F4 note-C3_whole barline multirest-2 keySignature-DM barline "
            "timeSignature-3/4 keySignature-AM note-A3_half. barline").split()
    kept, dropped = drop_midbar_key_changes(parse_sequence(toks))
    expect = [t for i, t in enumerate(toks) if i not in (4, 7)]
    assert dropped == 2 and [e.token for e in kept] == expect
    assert [e.token for e in parse_sequence(toks, guard_keys=True)] == expect
    assert len(parse_sequence(toks)) == len(toks)


def test_guard_keys_is_wired_into_the_export_path_and_off_by_default():
    from omr.inference.full import OMRSystem, main as full_main
    from omr.inference.instruments import InstrumentGuess
    assert '"--guard-keys"' in inspect.getsource(full_main)
    assert inspect.signature(OMRSystem.__init__).parameters["guard_keys"].default is False
    tokens = [["clef-G2", "timeSignature-4/4", "note-C5_half", "keySignature-GM", "note-D5_half", "barline"],
              ["clef-F4", "timeSignature-4/4", "note-C3_whole", "barline"]]
    guesses = [InstrumentGuess("Flute", 73, 0, "test"), InstrumentGuess("Cello", 42, 0, "test")]
    for flag in (False, True):
        system = OMRSystem.__new__(OMRSystem)
        system.sync_parts, system.soundfont, system.guard_keys = True, "", flag
        tr = system._finish([], [], [list(t) for t in tokens], list(guesses), 100, False, {"instruments": 0.0}, time.time(), "score")
        keys = [e.token for e in tr.score.parts[0].events if e.kind == "key"]
        if flag:
            assert keys == [] and tr.guard_report == {"dropped_key_signatures": [1, 0]}
            assert tr.summary()["guard_keys"] == tr.guard_report and any("guard-keys" in n for n in tr.notes)
        else:
            assert keys == ["keySignature-GM"] and tr.guard_report is None and tr.summary()["guard_keys"] is None
        assert render_part(tr.score.parts[0].events)[2] == render_part(tr.score.parts[1].events)[2] == Fraction(4)


def test_chord_rows_of_the_evaluator():
    gt = "clef-G2 timeSignature-4/4 note-F4_whole chord-C4 chord-Ab3 chord-F3 barline note-G4_half chord-D4 note-G4_half barline".split()
    exact = evaluate_sequences([gt], [gt])
    assert exact["SER"] == 0 and exact["chord_recall"] == exact["chord_precision"] == 1.0 and exact["bar_pitch_f1"] == 1.0
    assert (exact["n_chord_gt"], exact["n_chord_pred"], exact["chord_order_errors"], exact["bars_realigned"]) == (4, 4, 0, 0)
    swapped = gt[:3] + ["chord-F3", "chord-Ab3", "chord-C4"] + gt[6:]
    m = evaluate_sequences([swapped], [gt])
    assert abs(m["SER"] - 2 / 11) < 1e-9 and m["SER_orderfree"] == 0
    assert (m["chord_errors"], m["chord_errors_orderfree"], m["chord_order_errors"]) == (2, 0, 2)
    assert m["chord_recall"] == m["chord_precision"] == 1.0 and m["bar_pitch_f1"] == 1.0 and sort_stacks(swapped) == gt
    wrong = gt[:3] + ["chord-C4", "chord-A3"] + gt[6:8] + gt[9:]
    m = evaluate_sequences([wrong], [gt])
    assert (m["n_chord_gt"], m["n_chord_pred"], m["chord_tp_recall"], m["chord_tp_precision"]) == (4, 2, 1, 1)
    assert m["chord_recall"] == 0.25 and m["chord_precision"] == 0.5
    cats = per_category_errors([wrong], [gt])["chord"]
    assert (cats["total"], cats["sub"], cats["del"], cats["ins"]) == (4, 1, 2, 0)
    assert error_kinds(wrong, gt) == {"pitch"} and staff_level_summary([wrong], [gt])["audible"] == 1
    mono = [t for t in gt if not t.startswith("chord-")]
    m = evaluate_sequences([mono], [gt])
    assert m["chord_recall"] == 0.0 and m["chord_precision"] is None and abs(m["SER"] - 4 / 11) < 1e-9
    assert abs(m["bar_pitch_f1"] - 0.6) < 1e-9  # bar 1: F4 of {F4 C4 Ab3 F3}; bar 2: G4 G4 of {G4 G4 D4}
    ins, mono_gt = ["note-C4_quarter", "chord-E4", "barline"], ["note-C4_quarter", "barline"]
    m = evaluate_sequences([ins], [mono_gt])
    assert m["SER"] == 0.5 and m["chord_precision"] == 0.0 and m["chord_recall"] is None and m["n_chord_pred"] == 1
    assert error_kinds(ins, mono_gt) == {"pitch"} and staff_level_summary([ins], [mono_gt])["audible"] == 1
    bars = bar_pitch_sets("note-C4_half chord-E4 tie note-C4_half chord-E4 chord-G4 gracenote-D4_sixteenth barline "
                          "multirest-2 barline note-F4_whole barline".split())
    assert [dict(b) for b in bars] == [{60: 1, 64: 1, 67: 1}, {}, {}, {65: 1}]
    merged = [t for i, t in enumerate(gt) if i != 6]  # the first barline missed
    assert align_bars(bar_pitch_sets(merged), bar_pitch_sets(gt)) == [(0, 0)]
    f1, realigned = token_bar_pitch_f1(merged, gt)
    assert realigned and abs(f1 - 4 / 7) < 1e-9
    assert evaluate_sequences([merged], [gt])["bars_realigned"] == 1
    m = evaluate_sequences([gt[:7] + ["chord-B3"] + gt[7:]], [gt])
    assert (m["n_chord_pred"], m["chord_tp_precision"], m["chord_precision"]) == (5, 4, 0.8)


def test_review_features_ignore_chord_tokens():
    from omr.inference.postprocess import review_features
    toks = "clef-G2 note-C5_quarter chord-E4 chord-G4 note-D5_quarter barline".split()
    conf = [0.99, 0.95, 0.2, 0.3, 0.9, 0.97]
    plain = [t for t in toks if not t.startswith("chord-")]
    pconf = [c for t, c in zip(toks, conf) if not t.startswith("chord-")]
    assert review_features(toks, conf) == review_features(plain, pconf)


def test_musicxml_and_page_player_take_chord_tokens():
    import numpy as np
    from omr.inference.page import PageResult, Staff
    from omr.music.musicxml import write_musicxml
    from omr.music.page_player import note_anchors
    from omr.music.timeline import build_timeline, literal_performance
    toks = "clef-G2 timeSignature-4/4 note-C5_half chord-E4 chord-G4 note-D5_half barline".split()
    evs = parse_sequence(toks, [(0, 0, k) for k in range(len(toks))])
    score = Score(parts=[Part(name="Piano", events=evs)])
    xml = open(write_musicxml(score, os.path.join(tempfile.mkdtemp(), "chords.musicxml")), encoding="utf-8").read()
    assert xml.count("<chord") == 2
    tl = build_timeline(score)
    assert sorted((n.written, n.chord) for n in tl.notes) == [(64, True), (67, True), (72, False), (74, False)]
    xs = [40 + 60 * k for k in range(len(toks))]
    staff = Staff(lines=[100 + 10 * k for k in range(5)], spacing=10.0, x0=20, x1=600, crop_box=(20, 75, 600, 165), system=0,
                  index_in_system=0, tokens=list(toks), confidences=[1.0] * len(toks), x_positions=xs)
    page = PageResult(angle=0.0, image=np.full((300, 640), 255, np.uint8), binary=np.zeros((300, 640), np.uint8),
                      staves=[staff], n_systems=1, parts=[[0]])
    anchors = note_anchors(score, [page], tl, literal_performance(tl), [1.0])
    assert [a["x"] for a in anchors] == [xs[2], xs[5]]


def test_v3_head_initialised_from_a_v2_state_dict():
    import torch
    from omr.models.crnn import CRNN
    from omr.train.train_recognizer import transfer_heads
    _need_vocab_files()
    old_v, new_v = Vocab.load(V2), Vocab.load(V3)
    assert len(new_v) >= len(old_v) + 96
    kw = dict(n_agn=0, height=32, channels=(4, 8, 8, 8), d_model=16, rnn_hidden=8, rnn_layers=1)
    old = CRNN(n_sem=len(old_v), **kw)
    with torch.no_grad():
        old.head_sem.weight.normal_(0, 0.5)
        old.head_sem.bias.uniform_(-9.0, -3.0)
        old.head_sem.bias[0] = 2.0
    new = CRNN(n_sem=len(new_v), **kw)
    sd = transfer_heads(old.state_dict(), new, old_v, new_v, None, None)
    missing, unexpected = new.load_state_dict(sd, strict=False)
    assert missing == [] and unexpected == []
    assert torch.equal(sd["proj.0.weight"], old.state_dict()["proj.0.weight"])
    w, b = new.head_sem.weight.detach(), new.head_sem.bias.detach()
    ow, ob = old.head_sem.weight.detach(), old.head_sem.bias.detach()
    for tok, j in old_v.stoi.items():
        i = new_v.stoi[tok]
        assert torch.equal(w[i], ow[j]) and float(b[i]) == float(ob[j])
    chord_rows = [i for i, t in enumerate(new_v.itos) if t not in old_v.stoi]
    assert len(chord_rows) == len(new_v) - len(old_v)
    assert all(float(w[i].abs().max()) == 0.0 and abs(float(b[i]) - (float(ob.min()) - 20.0)) < 1e-6 for i in chord_rows)
    assert max(float(b[i]) for i in chord_rows) < float(ob.min())
