"""Tests of the note value of a metronome mark read from its printed glyph."""
import cv2
import numpy as np
import pytest

import omr.inference.tempo as tempo_mod
from omr.inference.tempo import metronome_glyphs, metronome_value


@pytest.fixture(autouse=True)
def d41b_on():
    old = tempo_mod.TEMPO_D41B
    tempo_mod.TEMPO_D41B = True
    yield
    tempo_mod.TEMPO_D41B = old


def test_value_rule():
    assert metronome_value(66, "metronome", "JA . WeUUTAALYV19=66", glyph=None, convention=2.0) == 132
    assert metronome_value(52, "metronome", "= 52", glyph=1.0, convention=2.0) == 52
    assert metronome_value(69, "metronome", "=069", glyph=2.0, convention=None) == 138
    assert metronome_value(112, "metronome", "q = 112", glyph=None, convention=None) == 112
    assert metronome_value(66, "metronome", "= 66", glyph=None, convention=None) == 66
    assert metronome_value(132, "allegro", "Allegro", glyph=2.0, convention=2.0) == 132
    tempo_mod.TEMPO_D41B = False
    old_c = tempo_mod.TEMPO_D41C
    tempo_mod.TEMPO_D41C = False
    try:
        assert metronome_value(66, "metronome", "= 66", glyph=2.0, convention=2.0) == 66
    finally:
        tempo_mod.TEMPO_D41C = old_c


class _Staff:
    def __init__(self, top, spacing, x0, x1):
        self.top, self.spacing, self.x0, self.x1 = top, spacing, x0, x1


def _page_with(glyph: str, sp: int = 10):
    img = np.full((300, 600), 255, np.uint8)
    top = 200
    for k in range(5):
        img[top + k * sp, 50:550] = 0
    cx, cy = 200, top - 30
    if glyph in ("half", "quarter"):
        cv2.ellipse(img, (cx, cy), (6, 4), -25, 0, 360, 0, -1 if glyph == "quarter" else 2)
        cv2.line(img, (cx + 5, cy - 1), (cx + 5, cy - 28), 0, 2)
    elif glyph == "letter":
        cv2.ellipse(img, (cx, cy), (6, 4), 0, 0, 360, 0, 2)
        cv2.line(img, (cx + 5, cy), (cx + 5, cy - 14), 0, 2)  # an ascender of 2 spacings: a 'd', not a note
    return img, _Staff(top, sp, 50, 550)


def test_glyphs():
    img, st = _page_with("half")
    assert [v for v, _ in metronome_glyphs(img, st)] == [2.0]
    img, st = _page_with("quarter")
    assert [v for v, _ in metronome_glyphs(img, st)] == [1.0]
    img, st = _page_with("letter")
    assert metronome_glyphs(img, st) == []


def test_local_convention_d41c():
    from omr.inference.tempo import local_convention
    # (0-based page, glyph value): halves in the first movement, quarters in the second
    ev = [{"page": p, "system": 0, "value": v} for p, v in ((13, 2.0), (16, 2.0), (18, 2.0), (20, 2.0), (27, 2.0), (37, 2.0),
                                                              (41, 2.0), (45, 1.0), (47, 1.0), (56, 1.0))]
    assert local_convention(ev, 0) == 2.0
    assert local_convention(ev, 44) == 2.0
    assert local_convention(ev, 46) == 1.0
    assert local_convention(ev, 49) == 1.0
    assert local_convention([], 3) is None
    assert local_convention(ev, 46, k=3) == 2.0
