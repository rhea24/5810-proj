"""Unit tests for scripts/tie_label_audit.py."""
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load():
    spec = importlib.util.spec_from_file_location("tie_label_audit", os.path.join(ROOT, "scripts", "tie_label_audit.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


T = _load()


def test_setaside_class_is_exactly_same_pitch_across_one_barline():
    assert T.setaside_positions(["clef-G2", "note-C5_half", "tie", "barline", "note-C5_half", "barline"]) == [2]
    assert T.strip_setaside(["note-C5_half", "tie", "barline", "note-C5_half"]) == ["note-C5_half", "barline", "note-C5_half"]
    assert T.setaside_positions(["note-C5_half", "tie", "note-C5_quarter"]) == []
    assert T.setaside_positions(["note-C5_half", "tie", "barline", "note-D5_half"]) == []
    assert T.setaside_positions(["note-C5_half", "tie", "barline", "barline", "note-C5_half"]) == []
    assert T.setaside_positions(["note-C5_half", "tie", "barline", "gracenote-C5_eighth", "note-C5_half"]) == []
    assert T.setaside_positions(["note-C#5_half", "tie", "barline", "note-C5_half"]) == []
    assert T.tie_context(["note-C5_half", "tie", "barline", "note-C5_half"], 1) == "barline-same"
    assert T.tie_context(["note-C5_half", "tie", "note-C5_half"], 1) == "adjacent-same"
    assert T.tie_context(["note-C5_half", "tie", "note-D5_half"], 1) == "adjacent-diff"
    assert T.tie_context(["tie", "note-D5_half"], 0) == "other"


def test_official_and_setaside_rows():
    rows = [
        ("a", ["note-C5_half", "tie", "barline", "note-C5_half"], ["note-C5_half", "barline", "note-C5_half"], None),
        ("b", ["note-D5_half", "note-D5_half"], ["note-D5_half", "tie", "note-D5_half"], None),
        ("c", ["note-E5_half", "tie", "barline", "note-E5_half"], ["note-E5_half", "tie", "barline", "note-E5_half"], None),
    ]
    r = T.score_rows(rows)
    assert r["official"] == {"total": 2, "sub": 0, "del": 1, "ins": 1, "errors": 2, "error_pct": 100.0}
    assert r["setaside"] == {"total": 1, "sub": 0, "del": 1, "ins": 0, "errors": 1, "error_pct": 100.0}
    c = r["setaside_class"]
    assert (c["removed_pred"], c["removed_gt"], c["pred_right"], c["pred_wrong"], c["gt_found"], c["gt_missed"]) == (2, 1, 1, 1, 1, 0)
    assert r["errors_removed_by_setaside"] == 1
    assert r["errors_by_context"] == {"ins": {"barline-same": 1}, "del": {"adjacent-same": 1}, "sub": {}}
    assert abs(r["SER"]["official"] - 2 / 10) < 1e-9 and abs(r["SER"]["setaside"] - 1 / 9) < 1e-9


def test_rescoring_origin_and_tie_outcomes():
    params = {"t_ins": 0.05, "t_del": 0.7, "t_del_same": None}
    dump = {"items": [
        {"id": "x", "pred": ["note-C5_half", "barline", "note-C5_half"], "gt": ["note-C5_half", "barline", "note-C5_half"],
         "conf": [1.0, 1.0, 1.0], "tie_gap": [0.0, 0.0, 0.9, 0.0]},
        {"id": "y", "pred": ["note-C5_half", "barline", "note-C5_half"], "gt": ["note-C5_half", "tie", "barline", "note-C5_half"],
         "conf": [1.0, 1.0, 1.0], "tie_gap": [0.0, 0.0, 0.9, 0.0]},
        {"id": "z", "pred": ["note-C5_half", "note-D5_half"], "gt": ["note-C5_half", "tie", "note-D5_half"],
         "conf": [1.0, 1.0], "tie_gap": [0.0, 0.01, 0.0]},
    ]}
    rows = T.dump_sequences(dump, params)
    sid, pred, gt, origin = rows[0]
    assert pred == ["note-C5_half", "tie", "barline", "note-C5_half"] and origin == [0, -1, 1, 2]
    pt, gtt = T.tie_outcomes(pred, gt, origin)
    assert pt == [{"i": 1, "right": False, "aligned": False, "by_rule": True, "context": "barline-same"}] and gtt == []
    _, pred, gt, origin = rows[1]
    pt, gtt = T.tie_outcomes(pred, gt, origin)
    assert pt[0]["right"] and pt[0]["by_rule"] and gtt[0]["missed"] is False
    _, pred, gt, origin = rows[2]
    pt, gtt = T.tie_outcomes(pred, gt, origin)
    assert pt == [] and gtt[0]["missed"] and gtt[0]["context"] == "adjacent-diff"
    rows = T.dump_sequences({"items": dump["items"][:1]}, None, ignore=["barline"])
    assert rows[0][1] == ["note-C5_half", "note-C5_half"] and rows[0][3] is None
    assert T.resolve_params("none", dump) is None and T.resolve_params(None, dump) is None
    assert T.resolve_params(params, dump) == params


def test_score_dump_from_file_matches_rows():
    dump = {"ckpt": "runs/x/best.pt", "split": "val", "ignore": [], "items": [
        {"id": "x", "pred": ["note-C5_half", "barline", "note-C5_half"], "gt": ["note-C5_half", "barline", "note-C5_half"],
         "conf": [1.0, 1.0, 1.0], "tie_gap": [0.0, 0.0, 0.9, 0.0]}]}
    d = tempfile.mkdtemp()
    path = os.path.join(d, "dump.json")
    json.dump(dump, open(path, "w"))
    greedy = T.score_dump(path, "none")
    rescored = T.score_dump(path, {"t_ins": 0.05, "t_del": 0.7, "t_del_same": None})
    assert greedy["official"]["errors"] == 0 and rescored["official"]["ins"] == 1 and rescored["setaside"]["errors"] == 0
    assert rescored["tie_params"]["t_ins"] == 0.05 and rescored["split"] == "val"


def _draw_staff(width=720, height=160, top=40, space=18):
    import cv2
    img = np.full((height, width), 255, np.uint8)
    for k in range(5):
        y = top + k * space
        cv2.rectangle(img, (8, y - 1), (width - 8, y + 1), 0, -1)
    bottom = top + 4 * space
    cv2.rectangle(img, (20, top - 24), (26, bottom + 24), 0, -1)  # a clef stand-in
    cv2.ellipse(img, (36, top + 3 * space), (12, 9), 0, 0, 360, 0, -1)
    for xb in (300, 650):
        cv2.rectangle(img, (xb - 1, top - 1), (xb + 1, bottom + 1), 0, -1)
    heads = [(120, top + 2 * space, "filled"), (190, top + 2 * space + space // 2, "filled"), (250, top + 3 * space, "hollow"),
             (360, top + 3 * space, "hollow"), (450, top + space, "filled"), (540, top + space + space // 2, "filled")]
    for x, y, kind in heads:
        cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1 if kind == "filled" else 3)
        cv2.rectangle(img, (x + 9, y - 63), (x + 10, y), 0, -1)
    return img, [(x, y) for x, y, _ in heads]


def test_locator_on_a_drawn_staff():
    img, heads = _draw_staff()
    seq = ["clef-G2", "note-B4_quarter", "note-A4_quarter", "note-G4_half", "tie", "barline", "note-G4_half",
           "note-D5_quarter", "note-C5_quarter", "barline"]
    geo = T.analyse_staff(img, seq)
    assert geo is not None and abs(geo["lines"]["space"] - 18) < 0.5 and geo["lines"]["top"] == 39
    assert geo["barline_status"] == "ok" and [round(x) for x in geo["barlines"]] == [300, 650]
    assert len(geo["heads"]) == 6, [(round(h["x"]), round(h["y"])) for h in geo["heads"]]
    for h, (x, y) in zip(geo["heads"], heads):
        assert abs(h["x"] - x) <= 3 and abs(h["y"] - y) <= 3, (h, x, y)
    loc = T.locate_pair(img, seq, 4)
    assert loc["status"] == "exact" and loc["barline_between"] and loc["left_index"] == 3 and loc["right_index"] == 6
    assert abs(loc["x_left"] - 250) <= 3 and abs(loc["x_right"] - 360) <= 3 and abs(loc["x_bar"] - 300) <= 1
    crop, box = T.crop_pair(img, loc, 3)
    x0, y0, x1, y1 = box
    assert x0 <= 250 - 4 * 18 + 1 and x1 >= 360 + 4 * 18 - 1 and (y0, y1) == (0, img.shape[0])
    assert crop.shape == (img.shape[0] * 3, (x1 - x0) * 3)


def test_locator_marks_its_fallbacks():
    img, _ = _draw_staff()
    # the tokens claim seven notes in the first bar, three are drawn
    seq = ["note-B4_quarter"] * 6 + ["note-G4_half", "tie", "barline", "note-G4_half", "note-D5_quarter", "note-C5_quarter", "barline"]
    loc = T.locate_pair(img, seq, 7)
    assert loc["status"] == "proportional-bar" and loc["bar_left"]["status"] == "proportional-bar" and loc["bar_right"]["status"] == "exact"
    assert loc["x_bar"] is not None and abs(loc["x_bar"] - 300) <= 1
    # one head more than notes in the first bar: the crop takes that whole bar
    seq = ["note-A4_quarter", "note-G4_half", "tie", "barline", "note-G4_half", "note-D5_quarter", "note-C5_quarter", "barline"]
    loc = T.locate_pair(img, seq, 2)
    assert loc["status"] == "heads-approx" and abs(loc["x_left"] - 250) <= 3 and abs(loc["x_right"] - 360) <= 3
    assert loc["window"][0] <= 120 - 11 and abs(loc["window"][1] - 300) <= 1, loc["window"]
    crop, box = T.crop_pair(img, loc, 3)
    assert box[0] <= 120 - 11 - 4 * 18 + 1, box
    seq = ["note-B4_quarter", "barline", "note-A4_quarter", "barline", "note-G4_half", "tie", "barline", "note-G4_half", "barline"]
    loc = T.locate_pair(img, seq, 5)
    assert loc["status"] == "proportional" and loc["x_left"] is not None and loc["x_bar"] is None
    crop, box = T.crop_pair(img, loc, 3)
    assert crop.shape[0] == img.shape[0] * 3 and box[2] > box[0]
    blank = np.full((80, 300), 255, np.uint8)
    loc = T.locate_pair(blank, ["note-C5_half", "tie", "note-C5_half"], 1)
    assert loc["status"] == "no-staff" and loc["x_left"] is not None


def test_summarize_answers_per_kind():
    key = {"items": {"1": {"kind": "ins_wrong"}, "2": {"kind": "ins_wrong"}, "3": {"kind": "ins_right"}, "4": {"kind": "missed"}, "5": {"kind": "missed"}}}
    s = T.summarize_answers(key, {"1": "tie", "2": "none", "3": "yes", "4": "unsure"})
    assert s["ins_wrong"] == {"n": 2, "tie": 1, "none": 1, "unsure": 0, "unanswered": 0, "tie_share_of_answered": 0.5}
    assert s["ins_right"]["tie"] == 1 and s["missed"]["unsure"] == 1 and s["missed"]["unanswered"] == 1
    assert s["missed"]["tie_share_of_answered"] == 0.0


def test_summarize_reads_every_answers_layout_and_refuses_an_empty_one():
    import argparse
    key = {"iteration": "D28", "dump": "d", "seed": 0,
           "items": {"1": {"kind": "ins_wrong"}, "2": {"kind": "ins_right"}, "3": {"kind": "missed"}}}
    d = tempfile.mkdtemp()
    json.dump(key, open(os.path.join(d, "key.json"), "w"))
    layouts = {
        "flat": {"1": "tie", "2": "none", "3": "unsure"},
        "list": ["tie", "none", "unsure"],
        "record": {"auditor": "x", "protocol": "y", "answers": {"1": "tie", "2": "none", "3": "unsure"}},
    }
    for name, content in layouts.items():
        path = os.path.join(d, f"{name}.json")
        json.dump(content, open(path, "w"))
        answers, meta = T.load_answers(path)
        assert answers == {"1": "tie", "2": "none", "3": "unsure"}, name
        assert meta == ({"auditor": "x", "protocol": "y"} if name == "record" else {}), (name, meta)
        T.cmd_summarize(argparse.Namespace(answers=path, out_dir=d))
        summ = json.load(open(os.path.join(d, "summary.json")))
        assert summ["answered"] == 3 and summ["crops"] == 3, (name, summ)
        assert summ["per_kind"]["ins_wrong"]["tie"] == 1 and summ["per_kind"]["missed"]["unsure"] == 1, name
        if name == "record":
            assert summ["auditor"] == "x" and summ["protocol"] == "y" and summ["per_kind"]["ins_right"]["none"] == 1
    path = os.path.join(d, "wrong.json")
    json.dump({"auditor": "x", "notes": "no answers at all"}, open(path, "w"))
    try:
        T.cmd_summarize(argparse.Namespace(answers=path, out_dir=d))
    except SystemExit as e:
        assert "answers none" in str(e)
    else:
        raise AssertionError("an answers file that answers no crop must be refused")


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL ", name, "-", repr(e))
    sys.exit(1 if failed else 0)
