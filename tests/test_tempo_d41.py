"""Tests that a metronome figure without a readable note value counts in the beat of the metre."""
import pytest

import omr.inference.tempo as tempo_mod
from omr.inference.tempo import beat_quarters, metronome_in_quarters, note_value_in_text, parse_tempo_text


@pytest.fixture(autouse=True)
def d41_on():
    old = tempo_mod.TEMPO_D41
    tempo_mod.TEMPO_D41 = True
    yield
    tempo_mod.TEMPO_D41 = old


def test_beat_of_the_metre():
    assert beat_quarters("timeSignature-C/") == 2.0 and beat_quarters("2/2") == 2.0 and beat_quarters("timeSignature-3/2") == 2.0
    assert beat_quarters("timeSignature-6/8") == 1.5 and beat_quarters("12/8") == 1.5
    assert beat_quarters("timeSignature-4/4") == 1.0 and beat_quarters("timeSignature-C") == 1.0 and beat_quarters(None) == 1.0


def test_unitless_figures_count_in_the_beat():
    heading = "JA . WeUUTAALYV19=66"  # a "half = 66" heading as OCR reads it
    bpm, src = parse_tempo_text(heading)
    assert (bpm, src) == (66, "metronome") and note_value_in_text(heading) is None
    assert metronome_in_quarters(bpm, src, heading, "timeSignature-C/") == 132
    assert metronome_in_quarters(bpm, src, heading, "timeSignature-4/4") == 66
    assert metronome_in_quarters(72, "metronome", "M.M. 72", "timeSignature-6/8") == 108


def test_an_explicit_note_value_is_untouched():
    for text in ("q = 112", "h = 60", "q. = 60"):
        bpm, src = parse_tempo_text(text)
        assert note_value_in_text(text) is not None
        assert metronome_in_quarters(bpm, src, text, "timeSignature-C/") == bpm
    # 'e = 60' is the quarter glyph misread: no unit was read
    assert note_value_in_text("e = 60") is None


def test_words_and_the_switch():
    assert metronome_in_quarters(132, "allegro", "Allegro", "timeSignature-C/") == 132
    old = tempo_mod.TEMPO_D41
    try:
        tempo_mod.TEMPO_D41 = False
        assert metronome_in_quarters(66, "metronome", "= 66", "timeSignature-C/") == 66
    finally:
        tempo_mod.TEMPO_D41 = old
