"""Tests of the page-follow player: token origins, note anchors and the CLI, on pages built by hand."""
import json
import os
import re
import sys
import tempfile
import wave

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.inference.full import Transcription  # noqa: E402
from omr.inference.instruments import InstrumentGuess  # noqa: E402
from omr.inference.page import PageResult, Staff, merge_part_origins, merge_part_tokens  # noqa: E402
from omr.music.midi import Part, Score  # noqa: E402
from omr.music.page_player import main as page_player_main, note_anchors, write_page_player  # noqa: E402
from omr.music.semantic import parse_sequence, parse_token  # noqa: E402
from omr.music.sync import synchronize_parts  # noqa: E402
from omr.music.timeline import build_timeline, literal_performance  # noqa: E402

X0, X1 = 40, 660


def _xs(tokens):
    n = len(tokens)
    return [int(X0 + 20 + (X1 - X0 - 40) * k / max(1, n - 1)) for k in range(n)]


def _staff(top, tokens, system, index_in_system, xs=None):
    return Staff(lines=[top + 10 * k for k in range(5)], spacing=10.0, x0=X0, x1=X1, crop_box=(X0, top - 25, X1, top + 65),
                 system=system, index_in_system=index_in_system, tokens=list(tokens), confidences=[1.0] * len(tokens),
                 x_positions=list(xs if xs is not None else _xs(tokens)))


def _page(staves, parts, w=700, h=420):
    img = np.full((h, w), 255, np.uint8)
    for s in staves:
        for y in s.lines:
            cv2.line(img, (s.x0, y), (s.x1, y), 0, 1)
    return PageResult(angle=0.0, image=img, binary=np.zeros_like(img), staves=staves,
                      n_systems=len({s.system for s in staves}), parts=parts)


def _player_data(html):
    return json.loads(re.search(r"const D = (\{.*?\});\n", html, re.S).group(1))


def test_origins_survive_merge():
    a = ["clef-G2", "keySignature-DM", "timeSignature-2/4", "note-D4_quarter", "note-E4_quarter", "barline"]
    b = ["clef-G2", "keySignature-DM", "note-F#4_half", "barline"]
    c = ["clef-F4", "note-D3_half", "barline"]
    staves = {(0, 0): a, (0, 1): b, (1, 0): c}
    origins = [[(p, s, k) for k in range(len(toks))] for (p, s), toks in staves.items()]
    toks, orig = merge_part_tokens([a, b, c]), merge_part_origins([a, b, c], origins)
    assert toks == a + b[2:] + c and len(orig) == len(toks)
    assert orig[len(a):] == [(0, 1, 2), (0, 1, 3), (1, 0, 0), (1, 0, 1), (1, 0, 2)]
    assert all(staves[(p, s)][k] == t for t, (p, s, k) in zip(toks, orig))
    assert [e.extra["origin"] for e in parse_sequence(toks, orig)] == orig


def test_two_page_two_part_player():
    s00 = _staff(100, "clef-G2 timeSignature-2/4 note-C5_quarter note-D5_quarter barline note-E5_half barline".split(), 0, 0)
    s01 = _staff(250, "clef-F4 timeSignature-2/4 note-C3_half barline note-G3_quarter note-G3_quarter barline".split(), 0, 1)
    s10 = _staff(100, "clef-G2 note-F5_quarter note-G5_quarter barline note-C5_half barline".split(), 0, 0)
    s11 = _staff(250, "clef-F4 note-C3_half barline note-C3_half barline".split(), 0, 1)
    pages = [_page([s00, s01], [[0], [1]]), _page([s10, s11], [[0], [1]])]
    part_tokens, part_origins = [], []
    for pi in range(2):
        lists = [pg.staves[pi].tokens for pg in pages]
        part_tokens.append(merge_part_tokens(lists))
        part_origins.append(merge_part_origins(lists, [[(p, pi, k) for k in range(len(l))] for p, l in enumerate(lists)]))
    events = [parse_sequence(t, o) for t, o in zip(part_tokens, part_origins)]
    events, _ = synchronize_parts(events)
    score = Score(parts=[Part(name="Flute", events=events[0], program=73), Part(name="Cello", events=events[1], program=42)],
                  tempo=120)
    tl = build_timeline(score)
    perf = literal_performance(tl)
    tr = Transcription(pages=pages, detections=[[], []], part_tokens=part_tokens, score=score, part_origins=part_origins,
                       instruments=[InstrumentGuess("Flute", 73, 0, "test"), InstrumentGuess("Cello", 42, 0, "test")])
    out = os.path.join(tempfile.mkdtemp(), "two_pages.html")
    write_page_player(tr, out, None, tl, perf)
    html = open(out, encoding="utf-8").read()
    assert html.count("data:image/jpeg;base64,") == 2
    data = _player_data(html)
    anchors = data["anchors"]
    assert json.dumps(anchors) in html and data["parts"] == ["Flute", "Cello"]
    assert len(anchors) == sum(t.startswith("note-") for toks in part_tokens for t in toks) == 11
    ts = [a["t"] for a in anchors]
    assert ts == sorted(ts) and ts[0] == 0.0 and ts[-1] > 0
    assert [a["p"] for a in anchors] == sorted(a["p"] for a in anchors) and {a["p"] for a in anchors} == {0, 1}
    for a in anchors:
        x0, y0, x1, y1 = pages[a["p"]].staves[a["s"]].crop_box
        assert x0 <= a["x"] <= x1 and (a["y0"], a["y1"]) == (y0, y1)
        assert a["s"] == a["part"]
    assert [a["bar"] for a in anchors][:3] == [1, 1, 1] and anchors[-1]["bar"] == 4


def test_repeat_keeps_printed_event_index():
    toks = ["clef-G2", "timeSignature-2/4", "barline-repeat-start", "note-C4_quarter", "gracenote-D4_sixteenth",
            "note-E4_quarter", "barline-repeat-end", "note-G4_half", "barline"]
    origins = [(0, 0, k) for k in range(len(toks))]
    score = Score(parts=[Part(name="P", events=parse_sequence(toks, origins))])
    tl = build_timeline(score)
    assert [n.source_idx for n in tl.notes] == [3, 4, 5, 3, 4, 5, 7]
    assert all(parse_token(toks[n.source_idx]).midi == n.written for n in tl.notes)
    staff = _staff(100, toks, 0, 0)
    anchors = note_anchors(score, [_page([staff], [[0]])], tl, literal_performance(tl), [1.0])
    assert [a["x"] for a in anchors] == [staff.x_positions[k] for k in (3, 4, 5, 3, 4, 5, 7)]
    assert [a["t"] for a in anchors] == sorted(a["t"] for a in anchors)


def test_cli_rebuilds_from_exported_json():
    d = tempfile.mkdtemp()
    toks = ["clef-G2", "keySignature-CM", "timeSignature-4/4", "note-C4_quarter", "note-D4_quarter", "note-E4_quarter",
            "note-F4_quarter", "barline", "note-G4_whole", "barline"]
    staff = _staff(100, toks, 0, 0)
    page = _page([staff], [[0]])
    cv2.imwrite(os.path.join(d, "x_page1.jpg"), page.image)
    # the fields of OMRSystem.export's JSON that the player needs
    doc = {"summary": {"instruments": [{"name": "Oboe", "program": 68, "transpose": 0}],
                       "tempo": {"bpm": 90, "source": "default", "ocr": ""}},
           "part_tokens": [toks], "part_origins": [[[0, 0, k] for k in range(len(toks))]],
           "pages": [{**page.to_json(), "image": "x_page1.jpg"}]}
    with open(os.path.join(d, "x.json"), "w", encoding="utf-8") as f:
        json.dump(doc, f)
    wav = os.path.join(d, "x.wav")
    with wave.open(wav, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(8000); w.writeframes(b"\0" * 1600)
    out = os.path.join(d, "x_pages.html")
    page_player_main(["--json", os.path.join(d, "x.json"), "--audio", wav, "--out", out])
    html = open(out, encoding="utf-8").read()
    data = _player_data(html)
    assert data["parts"] == ["Oboe"] and len(data["anchors"]) == 5
    ts = [a["t"] for a in data["anchors"]]
    assert ts == sorted(ts) and len(set(ts)) == 5
    assert all(X0 <= a["x"] <= X1 and a["p"] == 0 for a in data["anchors"])
    assert html.count("data:image/jpeg;base64,") == 1 and "data:audio/wav;base64," in html and 'src="x.wav"' in html


def test_condensed_path_marks_synthesised_rests():
    from omr.inference.symphony import RosterEntry, condensed_streams
    fl1 = "clef-G2 timeSignature-2/4 note-C5_quarter note-D5_quarter barline note-E5_half barline".split()
    vc1 = "clef-F4 timeSignature-2/4 note-C3_half barline note-G3_half barline".split()
    fl2 = "clef-G2 note-F5_half barline note-G5_half barline".split()
    # barlines at the same x on both staves: the bar count is read off their alignment
    s0 = _staff(100, fl1, 0, 0, xs=[60, 90, 150, 250, 350, 450, 550])
    s1 = _staff(250, vc1, 0, 1, xs=[60, 90, 200, 350, 450, 550])
    s2 = _staff(400, fl2, 1, 0, xs=[60, 150, 350, 450, 550])
    page = _page([s0, s1, s2], [[0, 2], [1]], h=600)
    roster = [RosterEntry(guess=InstrumentGuess("Flute", 73, 0, "ocr", text="Flute"), label="Flute", clef="G2", fifths=0,
                          median_pitch=74),
              RosterEntry(guess=InstrumentGuess("Violoncello", 42, 0, "ocr", text="Violoncello"), label="Violoncello",
                          clef="F4", fifths=0, median_pitch=50)]
    res = condensed_streams([page], roster, detect_tempi=False, ocr_labels=False, align="position")
    assert [len(o) for o in res.part_origins] == [len(t) for t in res.part_tokens]
    cello = list(zip(res.part_tokens[1], res.part_origins[1]))
    assert [(t, o) for t, o in cello if t.startswith("multirest-")] == [("multirest-2", None)]
    assert all(o is not None and o[1] == 1 and page.staves[1].tokens[o[2]] == t for t, o in cello if not t.startswith("multirest-"))
    flute = list(zip(res.part_tokens[0], res.part_origins[0]))
    assert all(o is not None and page.staves[o[1]].tokens[o[2]] == t for t, o in flute)
    assert [o[1] for _, o in flute] == [0] * len(fl1) + [2] * (len(fl2) - 1)
    assert [e.extra.get("origin") for e in res.part_events[0] if e.kind == "note"] == [o for t, o in flute if t.startswith("note-")]
    assert [e.extra.get("origin") for e in res.part_events[1] if e.kind == "multirest"] == [None]


def test_finish_keeps_origins_with_and_without_sync():
    from types import SimpleNamespace
    from omr.inference.full import OMRSystem
    a = "clef-G2 timeSignature-2/4 note-C5_quarter note-D5_quarter barline note-E5_half barline".split()
    b = "clef-F4 timeSignature-2/4 note-C3_eighth barline note-G3_half barline".split()
    page = _page([_staff(100, a, 0, 0), _staff(250, b, 0, 1)], [[0], [1]])
    origins = [[(0, 0, k) for k in range(len(a))], [(0, 1, k) for k in range(len(b))]]
    insts = [InstrumentGuess("Flute", 73, 0, "test"), InstrumentGuess("Cello", 42, 0, "test")]

    def finish(sync, part_origins):
        return OMRSystem._finish(SimpleNamespace(sync_parts=sync), [page], [[]], [list(a), list(b)], list(insts), 100, False,
                                 {"instruments": 0.0}, 0.0, "score", part_origins=part_origins)

    tr = finish(False, [list(o) for o in origins])
    assert tr.part_origins == origins and tr.sync_report is None
    assert [[e.extra.get("origin") for e in p.events] for p in tr.score.parts] == origins
    tr = finish(True, [list(o) for o in origins])
    assert tr.part_origins == origins and tr.sync_report["padded"] >= 1
    for part in tr.score.parts:
        for e in part.events:
            o = e.extra.get("origin")
            if e.kind in ("note", "gracenote"):
                assert o is not None
            if o is not None:
                assert page.staves[o[1]].tokens[o[2]] == e.token.rstrip("~")
        if part.name == "Cello":
            assert any(e.kind == "rest" and e.extra.get("origin") is None for e in part.events)
    tr = finish(True, None)
    assert tr.part_origins == [[None] * len(a), [None] * len(b)]
    assert not any("origin" in e.extra for p in tr.score.parts for e in p.events)


def test_symphony_origins_shift_by_movement_pages():
    from dataclasses import replace
    from omr.inference.full import _shift_origins
    from omr.inference.symphony import assemble_movements
    up1 = "clef-G2 timeSignature-2/4 note-C5_quarter note-D5_quarter barline".split()
    lo1 = "clef-F4 timeSignature-2/4 note-C3_half barline".split()
    up2, lo2 = "clef-G2 note-E5_half barline".split(), "clef-F4 note-G3_half barline".split()
    m1_pages = [_page([_staff(100, up1, 0, 0), _staff(250, lo1, 0, 1)], [[0], [1]]),
                _page([_staff(100, up2, 0, 0), _staff(250, lo2, 0, 1)], [[0], [1]])]

    def part(name, lists, staff, role):
        toks = merge_part_tokens(lists)
        orig = merge_part_origins(lists, [[(p, staff, k) for k in range(len(l))] for p, l in enumerate(lists)])
        return Part(name=name, events=parse_sequence(toks, orig), program=0, group="Piano", staff_role=role)

    m1 = Score(parts=[part("Piano (upper staff)", [up1, up2], 0, "upper"), part("Piano (lower staff)", [lo1, lo2], 1, "lower")],
               tempo=120)
    up3 = "clef-G2 timeSignature-2/4 note-A4_half barline".split()
    m2_page = _page([_staff(100, up3, 0, 0)], [[0]])
    evs = parse_sequence(up3, [(0, 0, k) for k in range(len(up3))])
    half_a = replace(evs[2], duration=evs[2].duration / 2, token=evs[2].token + "~")      # what sync._split_at does
    half_b = replace(evs[2], duration=evs[2].duration / 2, token=evs[2].token + "~")
    assert half_a.extra is half_b.extra
    m2 = Score(parts=[Part(name="Piano (upper staff)", events=[evs[0], evs[1], half_a, parse_token("tie"), half_b, evs[3]],
                           program=0, group="Piano", staff_role="upper")], tempo=120)
    _shift_origins(m1, 0)
    _shift_origins(m2, len(m1_pages))
    assert [e.extra.get("origin") for e in m1.parts[0].events][:3] == [(0, 0, 0), (0, 0, 1), (0, 0, 2)]
    assert half_a.extra["origin"] == half_b.extra["origin"] == (2, 0, 2) and evs[0].extra["origin"] == (2, 0, 0)
    score, _ = assemble_movements([m1, m2], ["I", "II"])
    pages = m1_pages + [m2_page]
    for p in score.parts:
        for e in p.events:
            o = e.extra.get("origin")
            if o is not None:
                assert pages[o[0]].staves[o[1]].tokens[o[2]] == e.token.rstrip("~")
    tl = build_timeline(score)
    anchors = note_anchors(score, pages, tl, literal_performance(tl), [1.0] * 3)
    assert all(a["s"] == a["part"] for a in anchors)
    first, second = [a for a in anchors if a["p"] < 2], [a for a in anchors if a["p"] == 2]
    assert len(first) == 5 and sorted(a["p"] for a in first) == [0, 0, 0, 1, 1]
    assert [(a["part"], a["x"]) for a in second] == [(0, m2_page.staves[0].x_positions[2])]
    assert second[0]["t"] > max(a["t"] for a in first)


def test_condensed_hidden_instrument_reappears_on_a_later_system():
    from omr.inference.symphony import RosterEntry, condensed_streams
    fl1 = "clef-G2 timeSignature-2/4 note-C5_quarter note-D5_quarter barline note-E5_half barline".split()
    vc1 = "clef-F4 timeSignature-2/4 note-C3_half barline note-G3_half barline".split()
    fl2 = "clef-G2 note-F5_half barline note-G5_half barline".split()
    fl3 = "clef-G2 note-A5_half barline note-B5_half barline".split()
    vc3 = "clef-F4 note-E3_half barline note-F3_half barline".split()
    s0 = _staff(100, fl1, 0, 0, xs=[60, 90, 150, 250, 350, 450, 550])
    s1 = _staff(250, vc1, 0, 1, xs=[60, 90, 200, 350, 450, 550])
    s2 = _staff(400, fl2, 1, 0, xs=[60, 150, 350, 450, 550])
    s3 = _staff(550, fl3, 2, 0, xs=[60, 150, 350, 450, 550])
    s4 = _staff(700, vc3, 2, 1, xs=[60, 150, 350, 450, 550])
    page = _page([s0, s1, s2, s3, s4], [[0, 2, 3], [1, 4]], h=900)
    roster = [RosterEntry(guess=InstrumentGuess("Flute", 73, 0, "ocr", text="Flute"), label="Flute", clef="G2", fifths=0,
                          median_pitch=74),
              RosterEntry(guess=InstrumentGuess("Violoncello", 42, 0, "ocr", text="Violoncello"), label="Violoncello",
                          clef="F4", fifths=0, median_pitch=50)]
    res = condensed_streams([page], roster, detect_tempi=False, ocr_labels=False, align="position")
    score = Score(parts=[Part(name="Flute", events=res.part_events[0], program=73),
                         Part(name="Violoncello", events=res.part_events[1], program=42)], tempo=120)
    tl = build_timeline(score)
    anchors = note_anchors(score, [page], tl, literal_performance(tl), [1.0])
    cello = [a for a in anchors if a["part"] == 1]
    assert [(a["s"], a["x"]) for a in cello] == [(1, 200), (1, 450), (4, 150), (4, 450)]
    flute_sys2 = [a["t"] for a in anchors if a["s"] == 2]
    assert cello[1]["t"] < min(flute_sys2) and max(flute_sys2) < cello[2]["t"]
    assert cello[2]["t"] == min(a["t"] for a in anchors if a["s"] == 3)


def test_anchors_skip_what_has_no_place_on_the_page():
    toks = ["clef-G2", "timeSignature-4/4", "note-C4_quarter", "note-D4_quarter", "tie", "note-D4_quarter", "note-E4_quarter",
            "barline", "note-F4_whole", "barline"]
    short = _staff(100, toks, 0, 0, xs=_xs(toks)[:7])
    toks2 = ["clef-F4", "timeSignature-4/4", "note-C3_whole", "barline", "note-D3_whole", "barline"]
    long = _staff(250, toks2, 0, 1, xs=_xs(toks2) + [900, 901])
    empty_page, page = _page([], []), _page([short, long], [[0], [1]])
    ev1 = parse_sequence(toks, [(1, 0, k) for k in range(len(toks))])
    ev1[2].extra["chord"] = [67, 72]
    ev2 = parse_sequence(toks2, [(1, 1, k) for k in range(len(toks2))])
    score = Score(parts=[Part(name="Upper", events=ev1), Part(name="Lower", events=ev2)])
    tl = build_timeline(score)
    assert len(tl.notes) == 8  # C4 + 2 chord tones, D4 once, E4, F4; C3, D3
    tr = Transcription(pages=[empty_page, page], detections=[[], []], part_tokens=[toks, toks2], score=score,
                       part_origins=[[(1, 0, k) for k in range(len(toks))], [(1, 1, k) for k in range(len(toks2))]],
                       instruments=[InstrumentGuess("Upper", 0, 0, "test"), InstrumentGuess("Lower", 0, 0, "test")])
    out = os.path.join(tempfile.mkdtemp(), "edge.html")
    write_page_player(tr, out, None, tl, literal_performance(tl))
    data = _player_data(open(out, encoding="utf-8").read())
    assert len(data["pages"]) == 2 and data["pages"][0]["staves"] == [] and len(data["pages"][1]["staves"]) == 2
    upper = [(a["s"], a["x"]) for a in data["anchors"] if a["part"] == 0]
    assert upper == [(0, short.x_positions[k]) for k in (2, 3, 6)]
    assert [(a["s"], a["x"]) for a in data["anchors"] if a["part"] == 1] == [(1, long.x_positions[2]), (1, long.x_positions[4])]
    assert all(a["p"] == 1 for a in data["anchors"])
    empty = Score(parts=[])
    tl0 = build_timeline(empty)
    out0 = os.path.join(tempfile.mkdtemp(), "empty.html")
    write_page_player(Transcription(pages=[empty_page], detections=[[]], part_tokens=[], score=empty, instruments=[]),
                      out0, None, tl0, literal_performance(tl0))
    d0 = _player_data(open(out0, encoding="utf-8").read())
    assert d0["anchors"] == [] and d0["parts"] == [] and d0["duration"] >= 1.0
