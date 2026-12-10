"""Unit tests for scripts/grace_run_order.py: grace scoring, the drawn-order detector and canonicalize."""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import grace_run_order as g  # noqa: E402


def test_pitch_key_and_direction():
    assert g.pitch_key("gracenote-B4_sixteenth")[0] < g.pitch_key("gracenote-C5_sixteenth")[0]
    assert g.pitch_key("gracenote-Bb4_eighth")[:2] < g.pitch_key("gracenote-B4_eighth")[:2]
    assert g.pitch_key("gracenote-C#5_eighth")[:2] < g.pitch_key("gracenote-D5_eighth")[:2]
    assert g.position_key("gracenote-C#5_eighth") == g.position_key("gracenote-C5_sixteenth")
    assert g.direction(["gracenote-C5_x", "gracenote-D5_x", "gracenote-E5_x"]) == "asc"
    assert g.direction(["gracenote-D5_x", "gracenote-C5_x"]) == "desc"
    assert g.direction(["gracenote-B4_x", "gracenote-D5_x", "gracenote-C5_x"]) == "mixed"
    assert g.direction(["gracenote-B4_x", "gracenote-B4_x"]) == "flat"
    assert g.direction(["gracenote-B4_x"]) == "single"


def test_runs_and_sorting():
    toks = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D6_half", "gracenote-E5_eighth",
            "note-E5_quarter", "gracenote-B4_x", "gracenote-D5_x", "gracenote-C5_x", "barline"]
    assert g.grace_groups(toks) == [(1, 3), (4, 5), (6, 9)]
    assert g.grace_runs(toks) == [(1, 3), (6, 9)]
    s = g.sort_runs(toks)
    assert s[1:3] == ["gracenote-D4_sixteenth", "gracenote-D5_sixteenth"]
    assert s[4] == "gracenote-E5_eighth" and s[6:9] == ["gracenote-B4_x", "gracenote-C5_x", "gracenote-D5_x"]
    assert [t for t in s if not g.is_grace(t)] == [t for t in toks if not g.is_grace(t)]
    assert g.sort_runs(toks) == g.sort_runs(g.sort_runs(toks))


def test_score_official_vs_order_free():
    gt_a = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D6_half", "barline"]
    pred_a = ["clef-G2", "gracenote-D4_sixteenth", "gracenote-D5_sixteenth", "note-D6_half", "barline"]
    gt_b = ["clef-G2", "gracenote-B4_sixteenth", "note-C5_quarter"]
    pred_b = ["clef-G2", "gracenote-A4_sixteenth", "note-C5_quarter"]
    gt_c = ["clef-G2", "gracenote-C5_x", "gracenote-E5_x", "note-F5_quarter"]
    pred_c = ["clef-G2", "gracenote-E5_x", "gracenote-D5_x", "note-F5_quarter"]
    gt_d = ["clef-G2", "gracenote-G4_x", "gracenote-A4_x", "note-B4_quarter"]
    pred_d = ["clef-G2", "gracenote-G4_x", "gracenote-A4_x", "gracenote-A4_x", "note-B4_quarter"]
    items = [{"id": "a", "pred": pred_a, "gt": gt_a}, {"id": "b", "pred": pred_b, "gt": gt_b},
             {"id": "c", "pred": pred_c, "gt": gt_c}, {"id": "d", "pred": pred_d, "gt": gt_d}]
    rep = g.score_items(items)
    off, free = rep["official"], rep["order_free"]
    assert off["total"] == 7 and off["sub"] == 5 and off["del"] == 0 and off["ins"] == 1 and off["errors"] == 6
    assert free["total"] == 7 and free["sub"] == 2 and free["ins"] == 1 and free["errors"] == 3   # the single + c's D5 + d's extra
    assert rep["errors_removed_by_order"] == 3
    b = rep["official_breakdown"]
    assert b["tokens"]["single"] == {"tokens": 1, "sub": 1, "del": 0, "ins": 0, "wrong": 1, "wrong_pct": 100.0}
    assert b["tokens"]["run"]["tokens"] == 6 and b["tokens"]["run"]["sub"] == 4 and b["tokens"]["run"]["ins"] == 1
    d = b["by_label_direction"]
    assert d["desc"]["runs"] == 1 and d["desc"]["runs_wrong"] == 1 and d["desc"]["exactly_reversed"] == 1
    assert d["asc"]["runs"] == 2 and d["asc"]["runs_wrong"] == 2 and d["asc"]["exactly_reversed"] == 0
    of = rep["order_free_breakdown"]["by_label_direction"]
    assert of["desc"]["runs_wrong"] == 0 and of["asc"]["runs_wrong"] == 2
    rep2 = g.score_items([{"id": "a", "pred": pred_a + ["keySignature-CM"], "gt": gt_a}], ignore=["keySignature-CM"])
    assert rep2["official"]["errors"] == 2 and rep2["order_free"]["errors"] == 0


SPACE = 18
LINES = [50, 68, 86, 104, 122]          # y of the five staff lines, top to bottom (L5 .. L1)


def _pos_y(pos):
    return LINES[-1] - g.agnostic_position("x-" + pos) * SPACE / 2.0


def _draw_staff(width=1000, height=170):
    img = np.full((height, width), 255, np.uint8)
    for y in LINES:
        cv2.rectangle(img, (15, y - 1), (width - 15, y + 1), 0, -1)
    return img


def _grace(img, x, pos, slash=True):
    y = int(round(_pos_y(pos)))
    cv2.ellipse(img, (x, y), (8, 6), -20, 0, 360, 0, -1)
    cv2.line(img, (x + 7, y - 2), (x + 7, y - 46), 0, 2)
    cv2.line(img, (x + 7, y - 46), (x + 14, y - 30), 0, 2)
    if slash:
        cv2.line(img, (x + 1, y - 22), (x + 15, y - 38), 0, 2)
    return x


def _note(img, x, pos):
    y = int(round(_pos_y(pos)))
    cv2.ellipse(img, (x, y), (11, 8), -20, 0, 360, 0, -1)
    cv2.line(img, (x + 10, y - 2), (x + 10, y - 62), 0, 3)
    return x


def _entry(sem, agn):
    return {"id": "synthetic", "image": "none.png", "semantic": sem, "agnostic": agn}


def test_detector_resolves_drawn_order():
    img = _draw_staff()
    # labelled D5, D4 but drawn D4 (left) then D5 (right)
    _grace(img, 300, "S0")
    _grace(img, 341, "L4")
    _note(img, 385, "L4")
    _grace(img, 600, "L3")
    _note(img, 642, "L3")
    sem = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D5_quarter", "gracenote-B4_sixteenth",
           "note-B4_quarter"]
    agn = ["clef.G-L2", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "note.quarter-L4", "gracenote.sixteenth-L3",
           "note.quarter-L3"]
    ink = g.binarise(img)
    centres, space, bands = g.find_staff_lines(ink)
    assert len(centres) == 5 and abs(space - SPACE) < 0.5 and abs(centres[-1] - LINES[-1]) < 0.6
    small, normal, _ = g.find_heads(ink, space, bands)
    assert [round(h["x"]) for h in small] == [300, 341, 600], small
    assert len(normal) == 2 and abs(normal[0]["x"] - 385) < 2
    recs, diag = g.detect_entry(_entry(sem, agn), img)
    assert len(recs) == 1
    r = recs[0]
    assert r["status"] == "resolved", r
    assert r["span"] == [1, 3] and r["gt"] == sem[1:3]
    assert r["drawn"] == ["gracenote-D4_sixteenth", "gracenote-D5_sixteenth"] and r["perm"] == [1, 0]
    assert r["label_dir"] == "desc" and r["drawn_dir"] == "asc" and r["agree"] is False
    assert len(r["heads"]) == 2 and r["heads"][0][0] < r["heads"][1][0]
    sem2 = ["clef-G2", "gracenote-D4_sixteenth", "gracenote-D5_sixteenth", "note-D5_quarter", "gracenote-B4_sixteenth",
            "note-B4_quarter"]
    agn2 = ["clef.G-L2", "gracenote.sixteenth-S0", "gracenote.sixteenth-L4", "note.quarter-L4", "gracenote.sixteenth-L3",
            "note.quarter-L3"]
    r2 = g.detect_entry(_entry(sem2, agn2), img)[0][0]
    assert r2["status"] == "resolved" and r2["perm"] == [0, 1] and r2["agree"] is True


def test_detector_guards():
    img = _draw_staff()
    _grace(img, 300, "S0")
    _grace(img, 341, "L4")
    _note(img, 385, "L4")
    sem = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D5_quarter"]
    agn = ["clef.G-L2", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "note.quarter-L4"]
    sem3 = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "gracenote-E5_sixteenth", "note-D5_quarter"]
    agn3 = ["clef.G-L2", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "gracenote.sixteenth-S4", "note.quarter-L4"]
    r = g.detect_entry(_entry(sem3, agn3), img)[0][0]
    assert r["status"] == "unresolved" and r["reason"] == "group_sizes" and r["drawn"] is None
    sem4 = ["clef-G2", "gracenote-C5_sixteenth", "gracenote-D4_sixteenth", "note-D5_quarter"]
    agn4 = ["clef.G-L2", "gracenote.sixteenth-S3", "gracenote.sixteenth-S0", "note.quarter-L4"]
    r = g.detect_entry(_entry(sem4, agn4), img)[0][0]
    assert r["status"] == "unresolved" and r["reason"] == "y_mismatch"
    sem5 = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D5_eighth", "note-D5_quarter"]
    img5 = _draw_staff()
    _grace(img5, 300, "L4")
    _grace(img5, 341, "L4")
    _note(img5, 385, "L4")
    r = g.detect_entry(_entry(sem5, agn), img5)[0][0]
    assert r["status"] == "unresolved" and r["reason"] == "ambiguous_same_position"
    assert g.detect_entry(_entry(sem, agn), img)[0][0]["status"] == "resolved"
    # look-alikes: a beam stub and a digit junction are not grace heads
    img6 = _draw_staff()
    cv2.rectangle(img6, (300, 80), (315, 91), 0, -1)
    cv2.line(img6, (314, 80), (314, 40), 0, 2)
    cv2.ellipse(img6, (500, 86), (8, 6), -20, 0, 360, 0, -1)
    cv2.line(img6, (507, 84), (507, 50), 0, 2)
    cv2.line(img6, (500, 92), (500, 120), 0, 3)
    ink6 = g.binarise(img6)
    small6, _, _ = g.find_heads(ink6, SPACE, g.find_staff_lines(ink6)[2])
    assert small6 == [], small6


def test_agnostic_units_and_apply():
    agn = ["clef.G-L2", "accidental.sharp-L4", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "dot-S0",
           "note.quarter-L4", "accidental.flat-L3", "note.quarter-L3"]
    segs = g.agnostic_segments(agn)
    assert [s[0] for s in segs] == ["plain", "grace", "grace", "plain", "plain", "plain"]
    assert segs[1][1] == ["accidental.sharp-L4", "gracenote.sixteenth-L4"]
    assert segs[2][1] == ["gracenote.sixteenth-S0", "dot-S0"]
    assert [t for s in segs for t in s[1]] == agn
    entry = {"id": "x", "semantic": ["clef-G2", "gracenote-D#5_sixteenth", "gracenote-D4_sixteenth.", "note-D5_quarter",
                                     "note-Bb4_quarter"], "agnostic": agn}
    run = {"span": [1, 3], "gt": entry["semantic"][1:3], "perm": [1, 0]}
    new, why = g.apply_runs(entry, [run])
    assert why == "changed"
    assert new["semantic"] == ["clef-G2", "gracenote-D4_sixteenth.", "gracenote-D#5_sixteenth", "note-D5_quarter",
                               "note-Bb4_quarter"]
    assert new["agnostic"] == ["clef.G-L2", "gracenote.sixteenth-S0", "dot-S0", "accidental.sharp-L4",
                               "gracenote.sixteenth-L4", "note.quarter-L4", "accidental.flat-L3", "note.quarter-L3"]
    assert entry["agnostic"] == agn and entry["semantic"][1] == "gracenote-D#5_sixteenth"
    assert g.apply_runs(entry, [dict(run, perm=[0, 1])]) == (None, "identity")
    broken = dict(entry, agnostic=["clef.G-L2", "gracenote.sixteenth-L4", "barline-L1", "gracenote.sixteenth-S0",
                                   "note.quarter-L4", "note.quarter-L3"])
    assert g.apply_runs(broken, [run]) == (None, "agnostic_not_contiguous")
    assert g.apply_runs(dict(entry, agnostic=agn[:3] + agn[5:]), [run]) == (None, "agnostic_count")


def test_canonicalize_leaves_val_and_test_untouched():
    sem = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D5_quarter"]
    agn = ["clef.G-L2", "accidental.sharp-L4", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "note.quarter-L4"]
    ids = {"train": "t-1_1_1", "val": "v-1_1_1", "test": "s-1_1_1"}
    entries = [{"id": i, "image": f"primus/{i}.png", "semantic": list(sem), "agnostic": list(agn), "width": 10, "height": 5}
               for i in ids.values()]
    entries.append({"id": "t-2_1_1", "image": "primus/t2.png", "semantic": list(sem), "agnostic": list(agn), "width": 1, "height": 1})
    runs = [{"id": i, "span": [1, 3], "gt": sem[1:3], "status": "resolved", "perm": [1, 0]} for i in ids.values()]
    runs.append({"id": "t-2_1_1", "span": [1, 3], "gt": sem[1:3], "status": "resolved", "perm": [0, 1]})
    runs.append({"id": "t-2_1_1", "span": [1, 3], "gt": sem[1:3], "status": "unresolved", "perm": None})
    with tempfile.TemporaryDirectory() as td:
        idx, cam, spl, rf = (os.path.join(td, n) for n in ("idx.json", "cam.json", "split.json", "runs.json"))
        out, cout, st = (os.path.join(td, n) for n in ("out.json", "cam_out.json", "stats.json"))
        json.dump(entries, open(idx, "w"))
        json.dump(entries, open(cam, "w"))
        json.dump({"train": [ids["train"], "t-2_1_1"], "val": [ids["val"]], "test": [ids["test"]]}, open(spl, "w"))
        json.dump({"runs": runs}, open(rf, "w"))
        g.main(["canonicalize", "--runs", rf, "--index", idx, "--camera", cam, "--split-file", spl,
                "--out", out, "--camera-out", cout, "--stats", st])
        for path in (out, cout):
            text = open(path, encoding="utf-8").read()
            new = {e["id"]: e for e in json.loads(text)}
            assert set(new) == {e["id"] for e in entries}
            assert new[ids["train"]]["semantic"] == ["clef-G2", "gracenote-D4_sixteenth", "gracenote-D5_sixteenth", "note-D5_quarter"]
            assert new[ids["train"]]["agnostic"] == ["clef.G-L2", "gracenote.sixteenth-S0", "accidental.sharp-L4",
                                                     "gracenote.sixteenth-L4", "note.quarter-L4"]
            for k in ("val", "test"):
                assert new[ids[k]] == entries[[e["id"] for e in entries].index(ids[k])]
                assert json.dumps(new[ids[k]]) in text
            assert new["t-2_1_1"]["semantic"] == sem
        stats = json.load(open(st))["stats"]
        assert stats["runs_resolved_outside_train_ignored"] == 2 and stats["runs_to_reorder"] == 1
        assert stats["runs_unchanged_identity"] == 1 and stats["runs_unresolved"] == 1
        assert stats["primus_staves_touched"] == 1 and stats["camera_staves_touched"] == 1
        assert stats["camera_ids_not_in_primus"] == 0 and stats["camera_semantic_differs_before"] == 0


def test_canonicalize_camera_reuses_permutation_only_for_identical_labels():
    sem = ["clef-G2", "gracenote-D5_sixteenth", "gracenote-D4_sixteenth", "note-D5_quarter"]
    agn = ["clef.G-L2", "gracenote.sixteenth-L4", "gracenote.sixteenth-S0", "note.quarter-L4"]
    prim = [{"id": "t-1_1_1", "image": "primus/t.png", "semantic": list(sem), "agnostic": list(agn)}]
    cam = [{"id": "t-1_1_1", "image": "camera/t.png", "semantic": sem + ["barline"], "agnostic": agn + ["barline-L1"]}]
    runs = [{"id": "t-1_1_1", "span": [1, 3], "gt": sem[1:3], "status": "resolved", "perm": [1, 0]}]
    with tempfile.TemporaryDirectory() as td:
        idx, camf, spl, rf = (os.path.join(td, n) for n in ("idx.json", "cam.json", "split.json", "runs.json"))
        out, cout, st = (os.path.join(td, n) for n in ("out.json", "cam_out.json", "stats.json"))
        json.dump(prim, open(idx, "w"))
        json.dump(cam, open(camf, "w"))
        json.dump({"train": ["t-1_1_1"], "val": [], "test": []}, open(spl, "w"))
        json.dump({"runs": runs}, open(rf, "w"))
        g.main(["canonicalize", "--runs", rf, "--index", idx, "--camera", camf, "--split-file", spl,
                "--out", out, "--camera-out", cout, "--stats", st])
        assert json.load(open(out))[0]["semantic"][1:3] == ["gracenote-D4_sixteenth", "gracenote-D5_sixteenth"]
        assert open(cout, encoding="utf-8").read() == open(camf, encoding="utf-8").read()
        stats = json.load(open(st))["stats"]
        assert stats["camera_semantic_differs_before"] == 1 and stats["camera_staves_touched"] == 0

if __name__ == "__main__":
    import traceback
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok   ", name)
            except Exception:
                failed += 1
                print("FAIL ", name)
                traceback.print_exc()
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
