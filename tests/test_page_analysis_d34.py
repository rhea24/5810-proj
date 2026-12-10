"""Tests of the roster of an engraved orchestral score: connector window, braces, a label between two staves."""
import numpy as np

from omr.inference import instruments as I
from omr.inference.page import PagePipeline, Staff, _joined, group_systems

INK = 255


def _staff(top: int, sp: int, x0: int, x1: int, system: int = 0) -> Staff:
    return Staff(lines=[top + k * sp for k in range(5)], spacing=float(sp), x0=x0, x1=x1, system=system)


def _draw_staff(page: np.ndarray, top: int, sp: int, x0: int, x1: int, ink: int = INK) -> None:
    for k in range(5):
        page[top + k * sp, x0:x1 + 1] = ink


def test_connector_window_starts_at_the_page_left_edge_when_staff_ends_are_truncated():
    sp = 10
    page = np.zeros((700, 1800), np.uint8)
    a = _staff(100, sp, 465, 1500)
    b = _staff(a.bottom + 1 + int(7.5 * sp), sp, 395, 1500)
    _draw_staff(page, a.top, sp, 181, 1500)
    _draw_staff(page, b.top, sp, 181, 1500)
    page[a.top:b.bottom + 1, 180:183] = INK
    assert _joined(a, b, page) is False
    assert _joined(a, b, page, page_left=176) is True
    # group_systems takes page_left from the lower quartile of all staves' left ends
    c = _staff(b.bottom + 1 + int(7.5 * sp), sp, 181, 1500)
    d = _staff(c.bottom + 1 + int(7.5 * sp), sp, 181, 1500)
    for s in (c, d):
        _draw_staff(page, s.top, sp, 181, 1500)
    page[a.top:d.bottom + 1, 180:183] = INK
    staves = [a, b, c, d]
    assert group_systems(staves, page) == 1 and [s.system for s in staves] == [0, 0, 0, 0]


def test_braces_are_detected_before_the_system_extents_are_unified():
    sp = 10
    h, w = 900, 1800
    gray = np.full((h, w), 255, np.uint8)
    tops = [100, 100 + 5 * sp + 50, 100 + 2 * (5 * sp + 50), 100 + 3 * (5 * sp + 50)]
    for k, top in enumerate(tops):
        x0 = 349 if k < 2 else 366
        for j in range(5):
            gray[top + j * sp, x0:1600] = 0
    gray[tops[0]:tops[3] + 4 * sp + 1, 347:350] = 0
    y_a, y_b = tops[2] - 3, tops[3] + 4 * sp + 3
    for y in range(y_a, y_b + 1):
        t = (y - y_a) / max(1, (y_b - y_a))
        xl = int(round(346 - 10 * np.sin(np.pi * t)))
        gray[y, xl:xl + 3] = 0
    res = PagePipeline(None).analyze(gray, deskew=False, page_crop=False)
    assert len(res.staves) == 4 and len({s.system for s in res.staves}) == 1
    assert res.braces == [(2, 3)]


def test_a_label_between_two_unlabelled_staves_names_both(monkeypatch):
    sp = 10
    page = np.full((600, 1600), 255, np.uint8)
    staves = [_staff(100, sp, 300, 1500), _staff(100 + 5 * sp + 50, sp, 300, 1500), _staff(100 + 2 * (5 * sp + 50), sp, 300, 1500)]
    for s in staves:
        s.tokens = ["clef-G2", "note-C4_quarter"]
    pair_height = (staves[1].bottom + sp) - (staves[0].top - sp)

    def fake_ocr(region, psm=7, whitelist=None):
        return "4 Corni (F)" if abs(region.shape[0] - pair_height) <= 2 else ""
    monkeypatch.setattr(I, "ocr_text", fake_ocr)
    guesses = I.identify_instruments(page, staves, [[0], [1], [2]])
    assert [g.name for g in guesses] == ["Horn", "Horn", "Violin"]
    assert guesses[0].source == "group-label" and guesses[1].source == "group-label" and guesses[2].source == "clef"
    assert guesses[0].transpose == -7 and guesses[1] is not guesses[0]
