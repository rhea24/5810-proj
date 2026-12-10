"""Tests of the clef check (omr/inference/clefs.py)."""
import numpy as np

from omr.inference.clefs import apply, decide, head_ink, note_votes, shift_note

CFG = {"tau": 0.9, "tau_heads": 0.0, "min_heads": 3, "ratio": 3.0, "shift_notes": True}


def test_shift_note_keeps_key_and_printed_signs():
    # D major: a head named F#3 moved down a line is D3, no sharp
    assert shift_note("note-F#3_quarter", -2, 2) == "note-D3_quarter"
    assert shift_note("note-C#4_half", -2, 2) == "note-A3_half"
    assert shift_note("note-Bb4_quarter", 2, 0) == "note-Db5_quarter"
    assert shift_note("note-E4_eighth", -12, 0) == "note-G2_eighth"
    assert shift_note("rest-quarter", 3, 0) == "rest-quarter"


def test_decide_confident_and_heads():
    base = {"read": "F4", "best": "F5", "n_read": 1, "n_best": 0}
    assert decide(dict(base, p=0.95), CFG) == "confident"
    assert decide(dict(base, p=0.5), CFG) is None
    heads = {"read": "G1", "best": "G2", "p": 0.4, "n_read": 0, "n_best": 9}
    assert decide(heads, CFG) == "heads"
    assert decide(dict(heads, n_read=4), CFG) is None
    assert decide({"read": "G2", "best": "G2", "p": 1.0}, CFG) is None
    assert decide({"read": None, "best": "G2", "p": 1.0}, CFG) is None


def test_apply_moves_only_notes_voted_wrong():
    toks = ["clef-F4", "keySignature-DM", "note-F#3_quarter", "note-A3_eighth", "barline", "note-C#4_half", "clef-G2",
            "note-E4_quarter"]
    rec = {"read": "F4", "best": "F5", "note_votes": [[2, 1], [3, 0], [5, -1]]}
    out = apply(toks, rec, shift_notes=True)
    assert out[0] == "clef-F5"
    assert out[2] == "note-D3_quarter"
    assert out[3] == "note-A3_eighth"
    assert out[5] == "note-C#4_half"
    assert out[6:] == toks[6:]
    assert apply(toks, rec, shift_notes=False)[2] == "note-F#3_quarter"


def test_head_ink_finds_a_drawn_head():
    sp = 20.0
    lines = [100 + k * sp for k in range(5)]
    img = np.zeros((300, 400), np.uint8)
    for y in lines:
        img[int(y), :] = 255
    yy, xx = np.ogrid[:300, :400]
    img[((xx - 200) / 11.0) ** 2 + ((yy - 160) / 8.0) ** 2 <= 1.0] = 255
    assert head_ink(img, lines, sp, 200, 160) > 0.5
    assert head_ink(img, lines, sp, 200, 140) < 0.2
    # the reader named it G4 (treble), the classifier says bass
    toks = ["clef-G2", "note-G4_quarter"]
    votes = note_votes(img, lines, sp, toks, [200 - 0.2 * sp, 200 - 0.2 * sp], "G2", "F4", 1, 2)
    assert votes == [[1, 1]]
