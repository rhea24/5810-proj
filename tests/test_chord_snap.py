"""Chord tones snapped to the printed heads of their column (omr/inference/chord_snap.py)."""
import numpy as np

from omr.inference.chord_snap import Column, snap_staff

SP = 10
LINES = [100, 110, 120, 130, 140]        # treble staff: bottom line E4 at y = 140


def page_with_heads(steps_x, w=400, h=260):
    b = np.zeros((h, w), dtype=np.uint8)
    for y in LINES:
        b[y, 20:w - 20] = 255
    for step, x in steps_x:
        yc = 140 - (step - (4 * 7 + 2)) * SP / 2
        yy, xx = np.ogrid[:h, :w]
        b[((xx - x) / 6.0) ** 2 + ((yy - yc) / 4.5) ** 2 <= 1.0] = 255
    return b


def st(p):
    return int(p[-1]) * 7 + "CDEFGAB".index(p[0])


def test_two_heads_a_third_apart_beat_one_head_on_the_line_between():
    from omr.inference.chord_snap import settings
    b = page_with_heads([(st("A4"), 200), (st("F4"), 200)])
    col = Column(b, LINES, SP, 4 * 7 + 2, 200, st("D4"), st("C5"), False, settings())
    assert col.score([st("A4"), st("F4")]) > col.score([st("G4"), st("F4")]) > 0
    assert col.score([st("A4"), st("F4"), st("B4")]) < col.score([st("A4"), st("F4")])


def test_tones_one_step_off_snap_back_and_a_ghost_is_dropped():
    b = page_with_heads([(st("C5"), 200), (st("A4"), 200), (st("F4"), 200)])
    toks = ["clef-G2", "keySignature-CM", "note-C5_quarter", "chord-G4", "chord-E4", "barline"]
    xs = [30, 40, 200, 201, 202, 300]
    rep = {}
    out = snap_staff(toks, xs, b, LINES, SP, report=rep)
    assert out == ["clef-G2", "keySignature-CM", "note-C5_quarter", "chord-A4", "chord-F4", "barline"], out
    assert rep["moved"] == 2
    out = snap_staff(["clef-G2", "note-C5_quarter", "chord-C4"], [30, 200, 201], page_with_heads([(st("C5"), 200)]), LINES, SP)
    assert out == ["clef-G2", "note-C5_quarter"], out


def test_key_signature_spells_a_moved_tone():
    b = page_with_heads([(st("G4"), 200), (st("E4"), 200)])
    out = snap_staff(["clef-G2", "keySignature-EbM", "note-G4_half", "chord-F4"], [30, 40, 200, 201], b, LINES, SP)
    assert out[-1] == "chord-Eb4", out
