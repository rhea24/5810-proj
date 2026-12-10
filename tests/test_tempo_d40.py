"""Tests that a bare number above a later system is not read as a tempo change."""
import numpy as np

import omr.inference.tempo as tempo_mod
from omr.inference.tempo import detect_tempo, parse_tempo_text


def test_bare_number_only_on_the_tempo_heading():
    assert parse_tempo_text("41") == (41, "metronome")
    assert parse_tempo_text("41", bare_number=False) is None
    assert parse_tempo_text("113", bare_number=False) is None
    assert parse_tempo_text("q = 96", bare_number=False) == (96, "metronome")
    assert parse_tempo_text("M.M. 72", bare_number=False) == (72, "metronome")
    assert parse_tempo_text("= 120", bare_number=False) == (120, "metronome")
    assert parse_tempo_text("Allegro", bare_number=False)[1] == "allegro"
    assert parse_tempo_text("Un poco piu mosso", bare_number=False) is not None or parse_tempo_text("piu mosso", bare_number=False) is None


class _Staff:
    def __init__(self, top=200, spacing=10.0, x0=100.0, x1=1200.0):
        self.top, self.bottom, self.spacing, self.x0, self.x1 = top, top + 4 * spacing, spacing, x0, x1
        self.lines = [top + k * spacing for k in range(5)]


def test_detect_tempo_ignores_a_bare_figure_on_a_later_system(monkeypatch):
    page = np.full((600, 1400), 255, np.uint8)
    page[150:170, 110:150] = 0  # ink in the tempo band so that a text band is found
    monkeypatch.setattr(tempo_mod, "ocr_text", lambda band, psm=7, whitelist=None: "41")
    staves = [_Staff()]
    bpm, src, _ = detect_tempo(page, staves, default=-1)
    assert (bpm, src) == (41, "metronome")
    bpm2, src2, _ = detect_tempo(page, staves, default=-1, bare_number=False)
    assert (bpm2, src2) == (-1, "default")
    monkeypatch.setattr(tempo_mod, "ocr_text", lambda band, psm=7, whitelist=None: "q = 72")
    assert detect_tempo(page, staves, default=-1, bare_number=False)[:2] == (72, "metronome")
