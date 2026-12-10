"""Tests of instrument labels in the condensed alignment: abbreviations, a label shared by two staves, continuity."""
import numpy as np

import omr.inference.instruments as inst
from omr.inference.instruments import InstrumentGuess, match_instrument
from omr.inference.symphony import CONTINUITY_BONUS, RosterEntry, StaffFeatures, align_staves


def test_engraved_abbreviations_match():
    assert match_instrument("Fag.").name == "Bassoon"
    assert match_instrument("Tr-be").name == "Trumpet"
    assert match_instrument("Tr-ni").name == "Trombone"
    assert match_instrument("P-no").name == "Piano"
    assert match_instrument("V-le").name == "Viola"
    assert match_instrument("V-c.").name == "Cello"
    assert match_instrument("C-b.").name == "Contrabass"
    assert match_instrument("Cor.").name == "Horn"
    # a group label that names no single instrument
    assert match_instrument("Archi") is None


class _Staff:
    def __init__(self, top, system=0, spacing=10.0, x0=200.0):
        self.top, self.bottom, self.system, self.spacing, self.x0 = top, top + 4 * spacing, system, spacing, x0


def test_group_label_guess_reads_the_band_between_two_staves(monkeypatch):
    calls = []

    def fake_ocr(region, psm=7):
        calls.append((region.shape, psm))
        return "Cor." if psm == 7 else "Cor.\n"

    monkeypatch.setattr(inst, "ocr_text", fake_ocr)
    page = np.full((600, 800), 255, np.uint8)
    a, b = _Staff(100), _Staff(200)
    g = inst.group_label_guess(page, a, b)
    assert g is not None and g.name == "Horn" and g.source == "group-label"
    (shape, psm), = calls[:1]
    assert shape[0] >= (b.bottom - a.top) and shape[1] <= int(a.x0)
    monkeypatch.setattr(inst, "ocr_text", lambda region, psm=7: "")
    assert inst.group_label_guess(page, a, b) is None


def _guess(name):
    return InstrumentGuess(name=name, program=0, transpose=0, source="ocr", text=name, score=1.0)


def test_continuity_separates_horns_from_trumpet_when_features_tie():
    roster = [RosterEntry(guess=_guess(n), label=n, clef="G2", fifths=0, median_pitch=None) for n in ("Horn", "Horn", "Trumpet", "Trombone")]
    feats = [StaffFeatures(clef="G2", fifths=0, median_pitch=65.0), StaffFeatures(clef="G2", fifths=0, median_pitch=57.0)]
    assert align_staves(feats, roster, prev_present=[0, 1]) == [0, 1]
    assert align_staves(feats, roster, prev_present=[2, 3]) == [2, 3]
    assert CONTINUITY_BONUS > 0


def test_continuity_does_not_override_a_label():
    roster = [RosterEntry(guess=_guess(n), label=n, clef="G2", fifths=0, median_pitch=None) for n in ("Horn", "Horn", "Trumpet", "Trombone")]
    feats = [StaffFeatures(clef="G2", fifths=0, median_pitch=65.0, label="Tr-be", guess=match_instrument("Tr-be"))]
    assert align_staves(feats, roster, prev_present=[0, 1]) == [2]
