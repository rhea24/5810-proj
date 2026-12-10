"""Tests that a figure read at a later system's start is a tempo only with a mark's evidence."""
import pytest

import omr.inference.tempo as tempo_mod
from omr.inference.tempo import has_mark_syntax, later_system_tempo_ok


@pytest.fixture(autouse=True)
def d42_on():
    old = tempo_mod.TEMPO_D42
    tempo_mod.TEMPO_D42 = True
    yield
    tempo_mod.TEMPO_D42 = old


def test_bare_figures_are_no_tempo():
    # readings at later system starts, as OCR gave them
    assert not later_system_tempo_ok("metronome", "41", None)
    assert not later_system_tempo_ok("metronome", "50 dim.", None)
    assert not later_system_tempo_ok("metronome", "52 4 rit. aten", None)


def test_marks_are_kept():
    assert later_system_tempo_ok("metronome", "i Vivods60 = =", None)
    assert later_system_tempo_ok("metronome", "wes Uera069 ll I", 2.0)
    assert later_system_tempo_ok("metronome", "DA eroseerzan0O =116", None)
    assert later_system_tempo_ok("metronome", "q = 96", None) and has_mark_syntax("q = 96")
    assert later_system_tempo_ok("allegro", "Allegro", None)


def test_switch():
    tempo_mod.TEMPO_D42 = False
    assert later_system_tempo_ok("metronome", "41", None)
