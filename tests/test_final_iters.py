"""Tests of fermata fusion, key agreement, the small-page switch and late extent tracking."""
import os

import numpy as np

from omr.inference.fermata import assign_by_side, fuse, page_fermatas
from omr.inference.keys import agree_keys, end_key, respell

F, Bb, Db, C, D = -1, -2, -5, 0, 2


def test_key_agreement_scattered_misreads_take_the_key_above():
    opening = [[F] * 6, [F, F, F, C, D, Bb], [Bb, Bb, Bb, F, Db, Db]]
    assert agree_keys(opening, [[None] * 6] * 3) == [[F] * 6] * 3


def test_key_agreement_keeps_a_change_most_parts_read():
    assert agree_keys([[0, 2, 0], [3, 5, 3], [3, 5, 1]], [[None] * 3] * 3) == [[0, 2, 0], [3, 5, 3], [3, 5, 3]]
    assert agree_keys([[-3, -3], [1, 1]], [[1, 1], [None, None]]) == [[-3, -3], [1, 1]]


def test_key_agreement_first_system_and_two_staff_systems():
    assert agree_keys([[-2, -1, -1], [-1, -1, -1], [-1, -1, -1]], [[None] * 3] * 3) == [[-1] * 3] * 3
    assert agree_keys([[0, 0], [0, 4]], [[None] * 2] * 2) == [[0, 0], [0, 4]]
    assert agree_keys([[0, 0], [0, 4]], [[None] * 2] * 2, two_staff_prior=True) == [[0, 0], [0, 0]]


def test_end_key_and_respell():
    toks = ["clef-G2", "keySignature-BbM", "note-Eb5_quarter", "barline", "keySignature-DM", "note-F#4_half"]
    assert end_key(toks, -2) == 2
    out, n = respell(["clef-G2", "keySignature-BbM", "note-Eb5_quarter", "note-A4_half"], -2, -1)
    assert out == ["clef-G2", "keySignature-FM", "note-E5_quarter", "note-A4_half"] and n == 1


def test_fermata_goes_to_the_staff_it_stands_over():
    lines = [[100, 110, 120, 130, 140], [260, 270, 280, 290, 300]]
    boxes = [[0.9, 500.0, 190.0, 30.0, 16.0, 1.0], [0.9, 800.0, 200.0, 30.0, 16.0, 0.0]]
    got = assign_by_side(lines, [(50, 1000), (50, 1000)], [10.0, 10.0], boxes, reach_sp=8.0)
    assert [b[1] for b in got[1]] == [500.0]          # upright: the staff below
    assert [b[1] for b in got[0]] == [800.0]          # inverted: the staff above


def test_fuse_adds_and_arbitrates():
    toks = ["clef-G2", "note-A4_quarter", "note-B4_half", "barline", "note-C5_half_fermata"]
    xs = [10, 100, 200, 300, 400]
    out, added, removed = fuse(toks, xs, [[0.9, 205.0, 40.0, 30.0, 16.0, 1.0]], 10.0, mode="add", t_add=0.5)
    assert out[2] == "note-B4_half_fermata" and (added, removed) == (1, 0) and out[4].endswith("_fermata")
    out, added, removed = fuse(toks, xs, [[0.9, 205.0, 40.0, 30.0, 16.0, 1.0]], 10.0, mode="arbiter", t_add=0.5, t_rm=0.1)
    assert out[4] == "note-C5_half" and (added, removed) == (1, 1)
    assert fuse(toks, xs, [[0.3, 205.0, 40.0, 30.0, 16.0, 1.0]], 10.0, mode="add", t_add=0.5)[0] == toks


def test_page_fermatas_orientation():
    class Det:
        def __init__(self, box):
            self.cls, self.conf, self.box = "fermata", 0.9, box
            self.cx, self.cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    binary = np.zeros((100, 200), np.uint8)
    binary[10:14, 20:60] = 255; binary[20:22, 38:42] = 255       # arc above, dot below: upright
    binary[70:72, 138:142] = 255; binary[78:82, 120:160] = 255   # dot above, arc below: inverted
    got = page_fermatas(binary, [Det((20, 10, 60, 22)), Det((120, 70, 160, 82))])
    assert [g[5] for g in got] == [1.0, 0.0]


def test_small_page_switch_is_off_by_default():
    assert os.environ.get("OMR_UPSCALE_SMALL", "0") in ("0", "")


def _drawn_page(drift_px):
    img = np.full((1400, 2000), 255, np.uint8)
    for top in (150, 400, 750, 1000):
        for k in range(5):
            for x in range(200, 1800):
                y = top + 20 * k + int(round(drift_px * (x - 200) / 1600))
                img[y:y + 2, x] = 0
    for a, b in ((150, 480), (750, 1080)):
        img[a:b + 2, 200:204] = 0
        img[a:b + 2, 1796:1800] = 0
    return img


def test_late_extent_tracking_restores_cut_staff_starts_and_keeps_the_grouping(monkeypatch):
    from omr.inference.page import PagePipeline
    pipe = PagePipeline(None)
    img = _drawn_page(3)

    def read(value):
        monkeypatch.setenv("OMR_PAGE_TRACK_EXTENT", value)
        page = pipe.analyze(img, deskew=True)
        return [(s.system, s.crop_box[0] / page.scale, s.crop_box[2] / page.scale) for s in page.staves]
    off, late = read("0"), read("late")
    assert len(off) == len(late) == 4
    assert all(x0 - 200 >= 2.5 * 20 for _, x0, _ in off)
    assert all(abs(x0 - 200) <= 20 and abs(x1 - 1800) <= 20 for _, x0, x1 in late)
    assert [s for s, _, _ in late] == [s for s, _, _ in off]
    monkeypatch.delenv("OMR_PAGE_TRACK_EXTENT")
    page = pipe.analyze(img, deskew=True)
    assert [(s.system, s.crop_box[0] / page.scale, s.crop_box[2] / page.scale) for s in page.staves] == late
    straight = _drawn_page(0)
    monkeypatch.setenv("OMR_PAGE_TRACK_EXTENT", "0")
    a = [s.crop_box for s in pipe.analyze(straight, deskew=True).staves]
    monkeypatch.setenv("OMR_PAGE_TRACK_EXTENT", "late")
    b = [s.crop_box for s in pipe.analyze(straight, deskew=True).staves]
    assert all(abs(p - q) <= 2 for u, v in zip(a, b) for p, q in zip(u, v))


def test_late_extent_tracking_does_not_walk_into_a_bracket(monkeypatch):
    from omr.inference.page import PagePipeline
    pipe = PagePipeline(None)

    def starts(img, value):
        monkeypatch.setenv("OMR_PAGE_TRACK_EXTENT", value)
        page = pipe.analyze(img, deskew=True)
        return [s.crop_box[0] / page.scale for s in page.staves]
    for drift in (0, 3):
        img = _drawn_page(drift)
        for a, b in ((150, 480), (750, 1080)):
            img[a - 6:b + 8, 182:190] = 0                  # the bracket: a thick stroke over each system's height
        late, early = starts(img, "late"), starts(img, "1")
        assert len(late) == 4 and all(abs(x - 200) <= 15 for x in late)
        assert all(x <= 200 - 5 for x in early)
    assert starts(_drawn_page(0), "late") == starts(_drawn_page(0), "0") or         all(abs(a - b) <= 2 for a, b in zip(starts(_drawn_page(0), "late"), starts(_drawn_page(0), "0")))

