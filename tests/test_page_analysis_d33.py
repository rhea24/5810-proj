"""Tests of page analysis on engraved orchestral scores: staves joined by the systemic barline, spurious staves."""
import numpy as np

from omr.inference.page import Staff, _joined, detect_staff_lines, group_staves

INK = 255


def _staff(top: int, sp: int, x0: int, x1: int) -> Staff:
    return Staff(lines=[top + k * sp for k in range(5)], spacing=float(sp), x0=x0, x1=x1)


def _page(h: int = 700, w: int = 1800) -> np.ndarray:
    return np.zeros((h, w), np.uint8)


def _draw_staff(page: np.ndarray, top: int, sp: int, x0: int, x1: int, fill: float = 1.0, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for k in range(5):
        y = top + k * sp
        if fill >= 1.0:
            page[y, x0:x1 + 1] = INK
        else:
            x = x0
            while x < x1:
                piece = int(rng.integers(40, 120))
                if rng.random() < fill:
                    page[y, x:min(x1 + 1, x + piece)] = INK
                x += piece


def test_a_continuous_left_connector_joins_staves_beyond_twelve_spacings():
    sp, x0, x1 = 10, 60, 1500
    a = _staff(100, sp, x0, x1)
    gap = int(13.5 * sp)
    b = _staff(a.bottom + 1 + gap, sp, x0, x1)
    page = _page()
    _draw_staff(page, a.top, sp, x0, x1)
    _draw_staff(page, b.top, sp, x0, x1)
    assert _joined(a, b, page) is False
    page[a.top:b.bottom + 1, x0 - 1:x0 + 2] = INK
    assert _joined(a, b, page) is True
    c = _staff(a.bottom + 1 + 30 * sp, sp, x0, x1)
    page2 = _page(h=900)
    _draw_staff(page2, a.top, sp, x0, x1)
    _draw_staff(page2, c.top, sp, x0, x1)
    page2[a.top:c.bottom + 1, x0 - 1:x0 + 2] = INK
    assert _joined(a, c, page2) is False
    page3 = _page()
    _draw_staff(page3, a.top, sp, x0, x1)
    _draw_staff(page3, b.top, sp, x0, x1)
    page3[a.top:b.bottom + 1:2, x0 - 1:x0 + 2] = INK
    assert _joined(a, b, page3) is False


def test_group_staves_prefers_the_well_inked_staff_over_a_shifted_spurious_one():
    sp, x0, x1 = 10, 100, 1600
    page = _page()
    _draw_staff(page, 300, sp, x0, x1)
    # two slur-like rows above the staff, just long enough to be line candidates
    page[280, x0:x0 + int(0.2 * page.shape[1])] = INK
    page[290, x0:x0 + int(0.2 * page.shape[1])] = INK
    lines, _ = detect_staff_lines(page)
    ys = sorted(l[0] for l in lines)
    assert {280, 290, 300, 310, 320, 330, 340} <= set(ys)
    staves = group_staves(lines, page.shape[1], page)
    assert [s.lines for s in staves] == [[300, 310, 320, 330, 340]]


def test_group_staves_keeps_a_photographed_staff_with_one_broken_line():
    sp, x0, x1 = 10, 100, 1600
    page = _page()
    _draw_staff(page, 200, sp, x0, x1)
    page[220, :] = 0
    rng = np.random.default_rng(1)
    x = x0
    while x < x1:
        piece = int(rng.integers(40, 120))
        if rng.random() < 0.45:
            page[220, x:min(x1 + 1, x + piece)] = INK
        x += piece
    lines, _ = detect_staff_lines(page)
    staves = group_staves(lines, page.shape[1], page)
    assert len(staves) == 1 and staves[0].lines[0] == 200 and staves[0].lines[-1] == 240


def test_group_staves_without_the_binary_still_groups_a_clean_page():
    sp, x0, x1 = 12, 80, 1700
    page = _page()
    _draw_staff(page, 150, sp, x0, x1)
    _draw_staff(page, 400, sp, x0, x1)
    lines, _ = detect_staff_lines(page)
    staves = group_staves(lines, page.shape[1])
    assert [s.top for s in staves] == [150, 400]
    assert all(len(s.lines) == 5 and abs(s.spacing - sp) < 0.5 for s in staves)
