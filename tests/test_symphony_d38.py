"""Tests of the condensed-score alignment: a braced pair of staves goes to the roster's grand staff."""
import numpy as np

from omr.inference.instruments import InstrumentGuess
from omr.inference.symphony import (PAIR_BONUS, PAIR_BREAK, RosterEntry, StaffFeatures, align_staves, pair_score,
                                    roster_grand_staff_pairs)


def _guess(name, group=None, role=""):
    return InstrumentGuess(name=name, program=0, transpose=0, source="ocr", text=name, score=1.0, group=group, staff_role=role)


def _roster():
    # the first trombone and the viola are misread with a treble clef on the roster page
    rows = [("Clarinet", None, "", "G2", -1, None), ("Trombone", None, "", "G2", -3, None), ("Trombone", None, "", "F4", -3, None),
            ("Piano", "Piano", "upper", "G2", -3, 63.0), ("Piano", "Piano", "lower", "F4", -3, 43.0),
            ("Violin", None, "", "G2", -3, None), ("Violin", None, "", "G2", -3, None), ("Viola", None, "", "G2", -2, None),
            ("Cello", None, "", "F4", -3, None)]
    return [RosterEntry(guess=_guess(n, g, role), label=n, clef=c, fifths=f, median_pitch=m) for n, g, role, c, f, m in rows]


def _system():
    # clarinet, piano (treble / bass), violin I, violin II, viola, cello
    return [StaffFeatures(clef="G2", fifths=-1, median_pitch=62.0, label="Cl.", guess=_guess("Clarinet")),
            StaffFeatures(clef="G2", fifths=-3, median_pitch=60.0), StaffFeatures(clef="F4", fifths=-3, median_pitch=48.0),
            StaffFeatures(clef="G2", fifths=-3, median_pitch=60.0), StaffFeatures(clef="G2", fifths=-3, median_pitch=60.0),
            StaffFeatures(clef="C3", fifths=-3, median_pitch=61.0), StaffFeatures(clef="F4", fifths=-3, median_pitch=40.5)]


def test_roster_grand_staff_pairs_from_the_group_tags():
    roster = _roster()
    assert roster_grand_staff_pairs(roster) == [(3, 4)]
    two = [RosterEntry(guess=_guess("Piano", "Piano", r), label="Piano", clef=c, fifths=0, median_pitch=None)
           for r, c in (("upper", "G2"), ("lower", "F4"), ("upper", "G2"), ("lower", "F4"))]
    assert roster_grand_staff_pairs(two) == [(0, 1), (2, 3)]
    assert roster_grand_staff_pairs(two[:1]) == []


def test_a_brace_pins_the_piano_to_the_grand_staff():
    roster, feats = _roster(), _system()
    pairs = roster_grand_staff_pairs(roster)
    assert align_staves(feats, roster, staff_pairs=[(1, 2)], roster_pairs=pairs) == [0, 3, 4, 5, 6, 7, 8]
    # without the brace the DP may put the pair anywhere
    without = align_staves(feats, roster, staff_pairs=[], roster_pairs=pairs)
    assert len(without) == 7 and without == sorted(without)


def test_a_spurious_brace_next_to_the_real_one_does_not_move_the_piano():
    roster, feats = _roster(), _system()
    pairs = roster_grand_staff_pairs(roster)
    got = align_staves(feats, roster, staff_pairs=[(0, 1), (1, 2)], roster_pairs=pairs)
    assert got[1:3] == [3, 4] and got == [0, 3, 4, 5, 6, 7, 8]


def test_pair_terms_are_soft():
    roster = _roster()
    for r in roster:
        r.guess.group = None
    feats = _system()
    got = align_staves(feats, roster, staff_pairs=[(1, 2)], roster_pairs=[])
    assert len(got) == 7 and got == sorted(got) and got[0] == 0
    assert PAIR_BONUS > 0 and PAIR_BREAK > 0


def test_symmetric_register_term():
    f = StaffFeatures(clef="G2", fifths=-3, median_pitch=60.0)
    known = RosterEntry(guess=_guess("Piano"), label="Piano", clef="G2", fifths=-3, median_pitch=63.0)
    unknown = RosterEntry(guess=_guess("Trombone"), label="Trombone", clef="G2", fifths=-3, median_pitch=None)
    assert pair_score(f, known) > pair_score(f, unknown)
    far = RosterEntry(guess=_guess("Piccolo"), label="Piccolo", clef="G2", fifths=-3, median_pitch=63.0 + 30)
    assert pair_score(f, far) < pair_score(f, unknown)


def _page_with_four_staves_and_a_brace(piano_x0=366, brace_reach_px=10):
    sp = 10
    h, w = 900, 1800
    gray = np.full((h, w), 255, np.uint8)
    tops = [100, 100 + 5 * sp + 50, 100 + 2 * (5 * sp + 50), 100 + 3 * (5 * sp + 50)]
    for k, top in enumerate(tops):
        x0 = 349 if k < 2 else piano_x0
        for j in range(5):
            gray[top + j * sp, x0:1600] = 0
    gray[tops[0]:tops[3] + 4 * sp + 1, 347:350] = 0
    y_a, y_b = tops[2] - 3, tops[3] + 4 * sp + 3
    for y in range(y_a, y_b + 1):
        t = (y - y_a) / max(1, (y_b - y_a))
        xl = int(round(346 - brace_reach_px * np.sin(np.pi * t)))
        gray[y, xl:xl + 3] = 0
    return gray


def test_brace_detector_does_not_double_the_brace_onto_the_pair_above():
    from omr.inference.page import PagePipeline
    res = PagePipeline(None).analyze(_page_with_four_staves_and_a_brace(), deskew=False, page_crop=False)
    assert len(res.staves) == 4 and len({s.system for s in res.staves}) == 1
    assert res.braces == [(2, 3)]


def test_brace_detector_keeps_a_brace_that_touches_the_staff_and_reaches_0_8_spacings_left():
    from omr.inference.page import PagePipeline
    res = PagePipeline(None).analyze(_page_with_four_staves_and_a_brace(piano_x0=349, brace_reach_px=8), deskew=False,
                                     page_crop=False)
    assert res.braces == [(2, 3)]
