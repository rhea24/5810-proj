"""D28 - the tie label audit: are the reader's remaining tie errors label noise? Decided from the pixels.

* ``sample``: seeded crops of rule-inserted ties (scored wrong / scored right) and of missed ground-truth ties from a
  PRIMUS validation tie dump (never a test staff), cut from the native image with a light locator (no reader involved)
  and shuffled -> output/tie_audit/crops/<k>.png and output/tie_audit/key.json.
* ``score``: the official tie row of a dump and the set-aside row (every tie between two same-pitch notes separated by
  exactly one barline removed from prediction and truth before alignment).  A tie-score dump is rescored with
  ``--tie-params`` (``none`` = greedy); a plain prediction dump is scored as it is.
* ``score-all``: both rows for every archived S1 test dump -> output/tie_audit/score_s1.json.
* ``summarize``: the auditor's answers.json (k -> "tie" | "none" | "unsure") -> output/tie_audit/summary.json.
* ``check``: the locator's agreement with the labels on seeded validation staves (barline and notehead counts).

Audit protocol: for crop k, find the two noteheads of the same pitch nearest the centre of the crop and answer "tie" if
a curved line joins them, "none" if nothing joins them, "unsure" otherwise.  Read key.json only after answers.json is
written.

    python scripts/tie_label_audit.py sample --dump output/postproc/v5_primus_val_ties.json --tie-params assets/recognizer/tie_rescoring_v5.json
    python scripts/tie_label_audit.py score --dump output/postproc/v5_primus_test_ties.json --tie-params assets/recognizer/tie_rescoring_v5.json
    python scripts/tie_label_audit.py score-all --out output/tie_audit/score_s1.json
    python scripts/tie_label_audit.py summarize --answers output/tie_audit/answers.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.eval.metrics import align, per_category_errors, symbol_error_rate  # noqa: E402
from omr.inference.postprocess import load_tie_params, rescore_ties  # noqa: E402

NOTE = "note-"
OUT_DIR = os.path.join("output", "tie_audit")
SAMPLE_PLAN = (("ins_wrong", 40), ("ins_right", 30), ("missed", 10))
SCALE = 3
S1_DUMPS = (
    ("v1", "output/postproc/v1_primus_test_preds.json", None),
    ("v2", "output/postproc/v2_primus_test_preds.json", None),
    ("v3 greedy", "output/postproc/v3_primus_test_ties.json", "none"),
    ("v3 + tie rescoring", "output/postproc/v3_primus_test_ties.json", "assets/recognizer/tie_rescoring_v3.json"),
    ("v4 greedy", "output/postproc/v4_primus_test_ties.json", "none"),
    ("v4 + tie rescoring", "output/postproc/v4_primus_test_ties.json", "assets/recognizer/tie_rescoring_v4.json"),
    ("v5 greedy", "output/postproc/v5_primus_test_ties.json", "none"),
    ("v5 + tie rescoring", "output/postproc/v5_primus_test_ties.json", "assets/recognizer/tie_rescoring_v5.json"),
    ("v3 greedy (evaluator dump)", "output/postproc/v3_primus_test_preds.json", None),
    ("v3 + tie rescoring (evaluator dump)", "output/postproc/v3tie_primus_test_preds.json", None),
    ("v4 + tie rescoring (evaluator dump)", "output/eval_v5/v4_primus_test_preds.json", None),
    ("v5 + tie rescoring (evaluator dump)", "output/eval_v5/primus_test_preds.json", None),
    ("v6 greedy", "output/postproc/v6_primus_test_ties.json", "none"),
    ("v6 + tie rescoring", "output/postproc/v6_primus_test_ties.json", "assets/recognizer/tie_rescoring_v6.json"),
    ("v7 greedy", "output/postproc/v7_primus_test_ties.json", "none"),
    ("v7 + tie rescoring", "output/postproc/v7_primus_test_ties.json", "assets/recognizer/tie_rescoring_v7.json"),
    ("v6 + tie rescoring (evaluator dump)", "output/eval_v6/primus_test_preds.json", None),
    ("v7 + tie rescoring (evaluator dump)", "output/eval_v7/primus_test_preds.json", None),
)


def pitch_of(tok: str) -> Optional[str]:
    return tok[len(NOTE):].split("_", 1)[0] if tok.startswith(NOTE) else None


def pair_indices(seq: Sequence[str], i: int) -> Tuple[Optional[int], Optional[int], bool]:
    left = next((k for k in range(i - 1, -1, -1) if seq[k].startswith(NOTE)), None)
    j, bar = i + 1, False
    if j < len(seq) and seq[j] == "barline":
        bar, j = True, j + 1
    right = j if j < len(seq) and seq[j].startswith(NOTE) else None
    return left, right, bar


def tie_context(seq: Sequence[str], i: int) -> str:
    left, right, bar = pair_indices(seq, i)
    if left is None or right is None:
        return "other"
    same = pitch_of(seq[left]) == pitch_of(seq[right])
    return ("barline-" if bar else "adjacent-") + ("same" if same else "diff")


def setaside_positions(seq: Sequence[str]) -> List[int]:
    """Indices of the ties between two notes of the same pitch separated by exactly one barline."""
    out = []
    for i, t in enumerate(seq):
        if t == "tie" and i >= 1 and i + 2 < len(seq) and seq[i + 1] == "barline":
            p = pitch_of(seq[i - 1])
            if p is not None and p == pitch_of(seq[i + 2]):
                out.append(i)
    return out


def strip_setaside(seq: Sequence[str]) -> List[str]:
    drop = set(setaside_positions(seq))
    return [t for i, t in enumerate(seq) if i not in drop]


def load_dump(path: str) -> dict:
    return json.load(open(path))


def resolve_params(spec, dump: dict):
    if spec is None or str(spec).lower() == "none":
        if spec is None and dump["items"] and "conf" in dump["items"][0]:
            print("NOTE: a tie-score dump scored as its greedy decode (no --tie-params given; pass the thresholds JSON, "
                  "or 'none' to say greedy is meant)")
        return None
    params = load_tie_params(spec)
    if params is None:
        raise SystemExit(f"no tie thresholds in {spec!r}")
    if dump["items"] and "conf" not in dump["items"][0]:
        raise SystemExit("this dump carries no confidences / gap probabilities: rescoring cannot be applied to it")
    return params


def dump_sequences(dump: dict, params: Optional[dict], ignore: Sequence[str] = ()) -> List[tuple]:
    ign = set(ignore) | set(dump.get("ignore", []))
    rows = []
    for it in dump["items"]:
        pred, gt = list(it["pred"]), list(it["gt"])
        origin = None
        if params and "conf" in it:
            pred, origin = rescore_ties(pred, it["conf"], it["tie_gap"], return_index=True, **params)
        if ign:
            keep = [k for k, t in enumerate(pred) if t not in ign]
            pred = [pred[k] for k in keep]
            origin = [origin[k] for k in keep] if origin is not None else None
            gt = [t for t in gt if t not in ign]
        rows.append((it["id"], pred, gt, origin))
    return rows


def tie_row(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, float]:
    c = per_category_errors(preds, gts).get("tie", {"total": 0, "sub": 0, "del": 0, "ins": 0})
    e = c["sub"] + c["del"] + c["ins"]
    return {"total": c["total"], "sub": c["sub"], "del": c["del"], "ins": c["ins"], "errors": e,
            "error_pct": round(100.0 * e / max(c["total"], 1), 3)}


def tie_outcomes(pred: Sequence[str], gt: Sequence[str], origin: Optional[Sequence[int]] = None):
    pairs = align(pred, gt)
    p2g = dict(pairs)
    g2p = {j: i for i, j in pairs}
    pred_ties, gt_ties = [], []
    for i, t in enumerate(pred):
        if t == "tie":
            pred_ties.append({"i": i, "right": i in p2g and gt[p2g[i]] == "tie", "aligned": i in p2g,
                              "by_rule": origin is not None and origin[i] == -1, "context": tie_context(pred, i)})
    for j, t in enumerate(gt):
        if t == "tie":
            gt_ties.append({"i": j, "missed": not (j in g2p and pred[g2p[j]] == "tie"), "aligned": j in g2p,
                            "context": tie_context(gt, j)})
    return pred_ties, gt_ties


def score_rows(rows: Sequence[tuple]) -> dict:
    """The official and the set-aside tie rows of one dump, with the errors by context."""
    preds = [r[1] for r in rows]
    gts = [r[2] for r in rows]
    sp = [strip_setaside(p) for p in preds]
    sg = [strip_setaside(g) for g in gts]
    by_ctx = {"ins": Counter(), "del": Counter(), "sub": Counter()}
    cls = Counter()
    for _, p, g, _ in rows:
        pt, gtt = tie_outcomes(p, g)
        sa_p, sa_g = set(setaside_positions(p)), set(setaside_positions(g))
        for d in pt:
            if d["i"] in sa_p:
                cls["pred_right" if d["right"] else "pred_wrong"] += 1
            if not d["aligned"]:
                by_ctx["ins"][d["context"]] += 1
        for d in gtt:
            if d["i"] in sa_g:
                cls["gt_missed" if d["missed"] else "gt_found"] += 1
            if d["missed"]:
                by_ctx["del" if not d["aligned"] else "sub"][d["context"]] += 1
    official, setaside = tie_row(preds, gts), tie_row(sp, sg)
    return {
        "n": len(rows),
        "official": official,
        "setaside": setaside,
        "setaside_class": {"removed_pred": sum(len(a) - len(b) for a, b in zip(preds, sp)),
                           "removed_gt": sum(len(a) - len(b) for a, b in zip(gts, sg)),
                           "pred_right": cls["pred_right"], "pred_wrong": cls["pred_wrong"],
                           "gt_found": cls["gt_found"], "gt_missed": cls["gt_missed"]},
        "errors_removed_by_setaside": official["errors"] - setaside["errors"],
        "SER": {"official": symbol_error_rate(preds, gts), "setaside": symbol_error_rate(sp, sg)},
        "errors_by_context": {k: dict(v) for k, v in by_ctx.items()},
    }


def score_dump(path: str, tie_params=None, ignore: Sequence[str] = ()) -> dict:
    dump = load_dump(path)
    params = resolve_params(tie_params, dump)
    res = score_rows(dump_sequences(dump, params, ignore))
    res.update({"dump": path, "ckpt": dump.get("ckpt"), "split": dump.get("split"), "tie_params": params,
                "ignore": sorted(set(ignore) | set(dump.get("ignore", [])))})
    return res


def fmt_row(name: str, r: dict) -> str:
    return (f"{name:10s} total={r['total']:5d}  sub={r['sub']:3d}  del={r['del']:3d}  ins={r['ins']:3d}  "
            f"errors={r['errors']:3d}  ({r['error_pct']:.2f} %)")


def print_score(res: dict, label: str = "") -> None:
    print(f"{label or res['dump']}  n={res['n']}  tie_params={res.get('tie_params')}")
    print("  " + fmt_row("official", res["official"]))
    print("  " + fmt_row("set-aside", res["setaside"]))
    c = res["setaside_class"]
    print(f"  class ties removed: pred {c['removed_pred']} (right {c['pred_right']}, wrong {c['pred_wrong']}), "
          f"gt {c['removed_gt']} (found {c['gt_found']}, missed {c['gt_missed']}); "
          f"SER {res['SER']['official'] * 100:.3f} % -> {res['SER']['setaside'] * 100:.3f} %")
    print("  errors by context: " + "; ".join(f"{k} {dict(sorted(v.items()))}" for k, v in res["errors_by_context"].items()))


def _runs(idx) -> List[Tuple[int, int]]:
    out: List[List[int]] = []
    for v in (int(x) for x in idx):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return [(a, b) for a, b in out]


def binarize(gray: np.ndarray) -> np.ndarray:
    import cv2
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw > 0


def find_staff_lines(ink: np.ndarray) -> Optional[dict]:
    frac = ink.mean(axis=1)
    groups: List[Tuple[int, int]] = []
    for thr in (0.5, 0.35, 0.25):
        groups = _runs(np.where(frac >= thr)[0])
        if len(groups) >= 5:
            break
    if len(groups) < 5:
        return None
    if len(groups) > 5:
        best = None
        for s in range(len(groups) - 4):
            g = groups[s:s + 5]
            d = np.diff([(a + b) / 2.0 for a, b in g])
            sc = d.std() / max(d.mean(), 1e-6)
            if best is None or sc < best[0]:
                best = (sc, g)
        groups = best[1]
    centres = [(a + b) / 2.0 for a, b in groups]
    d = np.diff(centres)
    space = float(d.mean())
    if space < 4 or d.std() > 0.2 * space:
        return None
    return {"rows": groups, "centres": centres, "space": space, "top": groups[0][0], "bottom": groups[-1][1],
            "thickness": float(np.mean([b - a + 1 for a, b in groups]))}


def remove_staff_lines(ink: np.ndarray, lines: dict) -> np.ndarray:
    out = ink.copy()
    H, W = ink.shape
    nothing = np.zeros(W, bool)
    for r0, r1 in lines["rows"]:
        above = ink[r0 - 2] if r0 - 2 >= 0 else nothing
        below = ink[r1 + 2] if r1 + 2 < H else nothing
        out[r0:r1 + 1, ~(above | below)] = False
    return out


def _runs_through(col: np.ndarray, y0: int, y1: int) -> List[Tuple[int, int]]:
    H = col.shape[0]
    out, r = [], y0
    while r < y1:
        if col[r]:
            a = r
            while a > 0 and col[a - 1]:
                a -= 1
            b = r
            while b + 1 < H and col[b + 1]:
                b += 1
            out.append((a, b))
            r = b + 1
        else:
            r += 1
    return out


def _passed_by_a_stem(ink: np.ndarray, x: int, y: int, w: int, h: int, space: float) -> bool:
    W = ink.shape[1]
    ext = 0.4 * space
    for c in (x - 2, x - 1, x + w, x + w + 1):
        if 0 <= c < W:
            for a, b in _runs_through(ink[:, c], y, y + h):
                if a <= y - ext and b >= y + h - 1 + ext:
                    return True
    return False


def _vertical_neighbours(img: np.ndarray, x: int, y: int, w: int, h: int) -> Tuple[int, int]:
    H = img.shape[0]
    up = down = 0
    for c in range(max(x + w // 2 - 1, 0), min(x + w // 2 + 2, img.shape[1])):
        r, t = y - 1, 0
        while r >= 0 and img[r, c]:
            t, r = t + 1, r - 1
        up = max(up, t)
        r, t = y + h, 0
        while r < H and img[r, c]:
            t, r = t + 1, r + 1
        down = max(down, t)
    return up, down


def _side_thickness(ink: np.ndarray, x: int, y: int, w: int, h: int) -> Tuple[int, int]:
    H, W = ink.shape
    left = right = 0
    for r in range(max(y + h // 2 - 1, 0), min(y + h // 2 + 2, H)):
        c, t = x - 1, 0
        while c >= 0 and ink[r, c]:
            t, c = t + 1, c - 1
        left = max(left, t)
        c, t = x + w, 0
        while c < W and ink[r, c]:
            t, c = t + 1, c + 1
        right = max(right, t)
    return left, right


def _head_like_holes(img: np.ndarray, space: float) -> np.ndarray:
    import cv2
    H, W = img.shape
    bg = np.pad(~img, 1, constant_values=True).astype(np.uint8) * 255
    ff = np.zeros((H + 4, W + 4), np.uint8)
    cv2.floodFill(bg, ff, (0, 0), 128)
    holes = (bg[1:-1, 1:-1] == 255).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[k])
        if h > 1.1 * space or w > 1.8 * space or w < 0.4 * space or a < 0.06 * space * space or a > 0.86 * w * h:
            continue
        if _passed_by_a_stem(img, x, y, w, h, space):
            continue
        thick = _side_thickness(img, x, y, w, h)
        if min(thick) <= 1 or max(thick) > 0.65 * space or min(_vertical_neighbours(img, x, y, w, h)) < 1:
            continue
        sub = lab[y:y + h, x:x + w] == k
        pts = np.column_stack(np.nonzero(sub))[:, ::-1].astype(np.int32)
        hull = cv2.convexHull(pts)
        canvas = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(canvas, hull, 1)
        if a < 0.85 * max(int(canvas.sum()), 1):
            continue
        keep[k] = True
    return keep[lab]


def fill_holes(ink: np.ndarray, space: float, lines: Optional[dict] = None) -> np.ndarray:
    filled = ink | _head_like_holes(ink, space)
    if lines is not None:
        filled |= _head_like_holes(remove_staff_lines(ink, lines), space)
    return filled


def find_barlines(ink: np.ndarray, lines: dict) -> List[dict]:
    H, W = ink.shape
    top, bottom, space = lines["top"], lines["bottom"], lines["space"]
    frac = ink[top:bottom + 1].mean(axis=0)
    win, half = max(2, int(round(space))), max(1, int(round(0.6 * space)))
    cands = []
    for c0, c1 in _runs(np.where(frac >= 0.9)[0]):
        w = c1 - c0 + 1
        if w > 0.5 * space:
            continue
        col = ink[:, c0:c1 + 1].any(axis=1)
        ext_top, r = 0, top - 1
        while r >= 0 and col[r]:
            ext_top, r = ext_top + 1, r - 1
        ext_bot, r = 0, bottom + 1
        while r < H and col[r]:
            ext_bot, r = ext_bot + 1, r + 1

        def side(yc: int) -> float:
            y0, y1 = max(yc - half, 0), min(yc + half + 1, H)
            lf = ink[y0:y1, max(c0 - win, 0):c0]
            rt = ink[y0:y1, c1 + 1:min(c1 + 1 + win, W)]
            return max(float(lf.mean()) if lf.size else 0.0, float(rt.mean()) if rt.size else 0.0)

        cands.append({"x": (c0 + c1) / 2.0, "w": w, "ext": max(ext_top, ext_bot) / space,
                      "side": max(side(top), side(bottom))})
    merged: List[dict] = []
    for c in cands:
        if merged and c["x"] - merged[-1]["x"] < 0.8 * space:
            if c["side"] + c["ext"] < merged[-1]["side"] + merged[-1]["ext"]:
                merged[-1] = c
            continue
        merged.append(c)
    return merged


SIDE_STRICT, SIDE_RELAXED, EXT_MAX = 0.3, 0.8, 0.5
SIDE_WEIGHT = 0.5


def notes_per_bar(seq: Sequence[str]) -> List[int]:
    counts = [0]
    for t in seq:
        if t == "barline":
            counts.append(0)
        elif t.startswith(NOTE):
            counts[-1] += 1
    return counts


def choose_barlines(cands: Sequence[dict], counts: Sequence[int], heads: Sequence[dict], header_x: float, width: float
                    ) -> Tuple[List[float], str]:
    import bisect
    m = len(counts) - 1
    xs = [c["x"] for c in cands]
    if m == 0:
        return [], "ok"
    if len(cands) < m:
        return xs, "mismatch"
    hx = sorted(h["x"] for h in heads)

    def cost(xa: float, xb: float, bar: int) -> int:
        return abs(bisect.bisect_left(hx, xb) - bisect.bisect_right(hx, xa) - counts[bar])

    n, inf = len(cands), float("inf")
    dp = [[inf] * n for _ in range(m + 1)]
    back = [[-1] * n for _ in range(m + 1)]
    for i in range(n):
        dp[1][i] = cost(header_x, xs[i], 0) + SIDE_WEIGHT * cands[i]["side"]
    for j in range(2, m + 1):
        for i in range(j - 1, n):
            for k in range(j - 2, i):
                if dp[j - 1][k] < inf:
                    c = dp[j - 1][k] + cost(xs[k], xs[i], j - 1) + SIDE_WEIGHT * cands[i]["side"]
                    if c < dp[j][i]:
                        dp[j][i], back[j][i] = c, k
    last = min(range(n), key=lambda i: dp[m][i] + cost(xs[i], width, m))
    chosen, j, i = [], m, last
    while j >= 1:
        chosen.append(i)
        i, j = back[j][i], j - 1
    chosen.reverse()
    sel = [cands[i] for i in chosen]
    bounds = [header_x] + [c["x"] for c in sel] + [width]
    exact = all(cost(bounds[k], bounds[k + 1], k) == 0 for k in range(m + 1))
    if any(c["side"] > SIDE_STRICT for c in sel):
        status = "relaxed"
    else:
        status = "ok" if exact else "pruned"
    return [c["x"] for c in sel], status


def clef_end(nolines: np.ndarray, lines: dict) -> float:
    import cv2
    space = lines["space"]
    n, _, stats, _ = cv2.connectedComponentsWithStats(nolines.astype(np.uint8), connectivity=8)
    comps = sorted((tuple(int(v) for v in stats[k]) for k in range(1, n)), key=lambda s: s[0])
    first = next((c for c in comps if c[3] >= 2.0 * space), None)
    if first is None:
        return 0.0
    return float(max(x + w for x, y, w, h, a in comps if x < first[0] + 2.8 * space))


KEY_ACCIDENTALS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7,
                   "F": 1, "Bb": 2, "Eb": 3, "Ab": 4, "Db": 5, "Gb": 6, "Cb": 7}


def key_accidentals(seq: Sequence[str]) -> int:
    for t in seq:
        if t.startswith("keySignature-"):
            return KEY_ACCIDENTALS.get(t[len("keySignature-"):].rstrip("Mm"), 0)
    return 0


def header_end(nolines: np.ndarray, lines: dict, clef_x: float, n_acc: int, has_time_sig: bool, first_bar_x: float) -> float:
    import cv2
    space = lines["space"]
    hx = clef_x
    n, _, stats, _ = cv2.connectedComponentsWithStats(nolines.astype(np.uint8), connectivity=8)
    comps = sorted((tuple(int(v) for v in stats[k]) for k in range(1, n)), key=lambda c: c[0])
    taken = 0
    for x, y, w, h, a in comps:
        if taken >= n_acc or x < clef_x - 0.5 * space or x >= first_bar_x:
            continue
        if x > hx + 1.5 * space:
            break
        if 1.8 * space <= h <= 3.4 * space and w <= 1.3 * space:
            hx, taken = max(hx, float(x + w)), taken + 1
    if has_time_sig:
        centres = lines["centres"]
        for x, y, w, h, a in comps:
            if not (clef_x <= x < min(first_bar_x, clef_x + 12 * space)) or w > 2.0 * space:
                continue
            on_lines = min(abs(y - c) for c in centres) <= 0.35 * space and min(abs(y + h - 1 - c) for c in centres) <= 0.35 * space
            one = 1.7 * space <= h <= 2.3 * space
            stacked = 3.9 * space <= h <= 4.4 * space and a >= 0.35 * w * h
            if on_lines and (one or stacked):
                hx = max(hx, float(x + w))
    return hx


def find_noteheads(nolines: np.ndarray, lines: dict, header_x: float) -> List[dict]:
    import cv2
    space = lines["space"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(0.9 * space))), max(3, int(round(0.7 * space)))))
    opened = cv2.morphologyEx(nolines.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, _, stats, cent = cv2.connectedComponentsWithStats(opened, connectivity=8)
    heads = []
    for k in range(1, n):
        x, y, w, h, a = (int(v) for v in stats[k])
        if h > 1.7 * space or w > 2.6 * space or h < 0.5 * space or w < 0.5 * space or cent[k][0] < header_x:
            continue
        heads.append({"x": float(cent[k][0]), "y": float(cent[k][1]), "w": w, "h": h})
    heads.sort(key=lambda d: d["x"])
    return heads


def analyse_staff(gray: np.ndarray, seq: Sequence[str]) -> Optional[dict]:
    ink = binarize(gray)
    lines = find_staff_lines(ink)
    if lines is None:
        return None
    W = gray.shape[1]
    filled = fill_holes(ink, lines["space"], lines)
    nolines = remove_staff_lines(filled, lines)
    clef_x = clef_end(nolines, lines)
    counts = notes_per_bar(seq)
    pool = [c for c in find_barlines(ink, lines) if c["x"] > clef_x and c["ext"] <= EXT_MAX]
    cands = [c for c in pool if c["side"] <= SIDE_RELAXED]
    if len(cands) < len(counts) - 1:
        cands = pool
    hx = header_end(nolines, lines, clef_x, key_accidentals(seq), any(t.startswith("timeSignature") for t in seq),
                    cands[0]["x"] if cands else W)
    heads = find_noteheads(nolines, lines, hx)
    bars, status = choose_barlines(cands, counts, heads, hx, float(W))
    return {"lines": lines, "barlines": bars, "barline_status": status, "candidates": cands, "header_x": hx, "heads": heads}


STATUS_ORDER = ("exact", "heads-approx", "proportional-bar", "proportional", "no-staff")


def locate_pair(gray: np.ndarray, seq: Sequence[str], i_tie: int) -> dict:
    H, W = gray.shape[:2]
    left, right, bar_between = pair_indices(seq, i_tie)
    n_tok = len(seq)
    res = {"left_index": left, "right_index": right, "barline_between": bar_between, "status": "exact", "x_bar": None}
    geo = analyse_staff(gray, seq)
    if geo is None:
        res.update({"status": "no-staff", "staff_space": None, "margin": 1.5 * H,
                    "x_left": (left + 0.5) / n_tok * W if left is not None else None,
                    "x_right": (right + 0.5) / n_tok * W if right is not None else None, "y_left": None, "y_right": None})
        return res
    space = geo["lines"]["space"]
    res.update({"staff_space": space, "margin": 4 * space, "header_x": geo["header_x"], "barlines_tokens": seq.count("barline"),
                "barlines_detected": len(geo["barlines"]), "barline_status": geo["barline_status"],
                "heads_detected": len(geo["heads"]), "notes_tokens": sum(t.startswith(NOTE) for t in seq)})
    bar_of, b = [], 0
    for t in seq:
        bar_of.append(b)
        b += t == "barline"
    bars = geo["barlines"]
    if geo["barline_status"] == "mismatch" or len(bars) != seq.count("barline"):
        x0 = geo["header_x"]
        res.update({"status": "proportional", "margin": max(6 * space, 0.2 * W),
                    "x_left": x0 + (left + 0.5) / n_tok * (W - x0) if left is not None else None,
                    "x_right": x0 + (right + 0.5) / n_tok * (W - x0) if right is not None else None, "y_left": None, "y_right": None})
        return res
    bounds = [geo["header_x"]] + list(bars) + [float(W)]
    notes_in_bar: Dict[int, List[int]] = defaultdict(list)
    for k, t in enumerate(seq):
        if t.startswith(NOTE):
            notes_in_bar[bar_of[k]].append(k)

    def head_of(k: int):
        bi = bar_of[k]
        xa, xb = bounds[bi], bounds[bi + 1]
        hs = [h for h in geo["heads"] if xa < h["x"] < xb]
        toks = notes_in_bar[bi]
        p, n_n, n_h = toks.index(k), len(toks), len(hs)
        q = n_n - p
        if n_h == n_n:
            return hs[p], "exact", n_h, n_n

        def approx(h: dict):
            return {**h, "window": (xa, xb)}, "heads-approx", n_h, n_n

        if bi == 0 and n_n < n_h <= n_n + 2:  # header leftovers (a digit, a clef piece) are at the left
            return approx(hs[n_h - n_n + p])
        if n_h and abs(n_h - n_n) <= 2:
            if q - 1 <= p and n_h - q >= 0:
                return approx(hs[n_h - q])
            if p < n_h:
                return approx(hs[p])
        return {"x": xa + (p + 0.5) / n_n * (xb - xa), "y": None, "window": (xa, xb)}, "proportional-bar", n_h, n_n

    worst = "exact"
    for name, k in (("left", left), ("right", right)):
        if k is None:
            res[f"x_{name}"] = res[f"y_{name}"] = None
            continue
        h, st, n_h, n_n = head_of(k)
        res[f"x_{name}"], res[f"y_{name}"] = h["x"], h["y"]
        res[f"bar_{name}"] = {"heads": n_h, "notes": n_n, "status": st}
        if "window" in h:
            prev = res.get("window", [W, 0])
            res["window"] = [min(h["window"][0], prev[0]), max(h["window"][1], prev[1])]
        if STATUS_ORDER.index(st) > STATUS_ORDER.index(worst):
            worst = st
    res["status"] = worst
    if bar_between and left is not None:
        res["x_bar"] = bars[bar_of[left]]
    return res


def crop_pair(gray: np.ndarray, loc: dict, scale: int = SCALE):
    import cv2
    H, W = gray.shape[:2]
    space = loc.get("staff_space") or H / 8.0
    xs = [x for x in (loc.get("x_left"), loc.get("x_right"), loc.get("x_bar")) if x is not None]
    xs += list(loc.get("window", []))
    if not xs:
        xs = [W / 2.0]
    margin = loc.get("margin", 4 * space)
    x0 = int(max(0, np.floor(min(xs) - 0.8 * space - margin)))
    x1 = int(min(W, np.ceil(max(xs) + 0.8 * space + margin)))
    crop = gray[:, x0:x1]
    up = cv2.resize(crop, ((x1 - x0) * scale, H * scale), interpolation=cv2.INTER_CUBIC)
    return up, [x0, 0, x1, H]


def find_image(sid: str, data_root: str = "data") -> str:
    hits = sorted(glob.glob(os.path.join(data_root, "primus", "package_*", sid, sid + ".png")))
    if not hits:
        raise FileNotFoundError(f"no image for {sid} under {data_root}/primus")
    return hits[0]


def locator_check(rows: Sequence[tuple], n: int, seed: int, data_root: str, debug_dir: str = "") -> dict:
    import cv2
    rng = random.Random(seed)
    sample = rng.sample(list(rows), min(n, len(rows)))
    c = Counter()
    head_delta = Counter()
    bars_exact = bars_total = 0
    for sid, _, gt, _ in sample:
        gray = cv2.imread(find_image(sid, data_root), cv2.IMREAD_GRAYSCALE)
        geo = analyse_staff(gray, gt)
        if geo is None:
            c["no_staff"] += 1
            continue
        c["staff"] += 1
        c["barlines_" + geo["barline_status"]] += 1
        n_notes = sum(t.startswith(NOTE) for t in gt)
        head_delta[int(np.clip(len(geo["heads"]) - n_notes, -3, 3))] += 1
        if geo["barline_status"] != "mismatch":
            bounds = [geo["header_x"]] + list(geo["barlines"]) + [float(gray.shape[1])]
            per_bar: Dict[int, int] = defaultdict(int)
            b = 0
            for t in gt:
                per_bar[b] += t.startswith(NOTE)
                b += t == "barline"
            for bi in range(len(bounds) - 1):
                if per_bar.get(bi, 0) == 0:
                    continue
                n_h = sum(bounds[bi] < h["x"] < bounds[bi + 1] for h in geo["heads"])
                bars_total += 1
                bars_exact += n_h == per_bar[bi]
                if debug_dir and n_h != per_bar[bi] and c["debug"] < 12:
                    c["debug"] += 1
                    _debug_overlay(gray, geo, os.path.join(debug_dir, f"{sid}.png"))
        if debug_dir and c["debug_ok"] < 4 and geo["barline_status"] == "ok" and len(geo["heads"]) == n_notes:
            c["debug_ok"] += 1
            _debug_overlay(gray, geo, os.path.join(debug_dir, f"ok_{sid}.png"))
    out = {"n": len(sample), "seed": seed, "staff_found": c["staff"], "no_staff": c["no_staff"],
           "barlines": {k[len("barlines_"):]: v for k, v in c.items() if k.startswith("barlines_")},
           "heads_minus_notes_per_staff": {str(k): v for k, v in sorted(head_delta.items())},
           "bars_with_exact_head_count": bars_exact, "bars_with_notes": bars_total}
    return out


def _debug_overlay(gray: np.ndarray, geo: dict, path: str) -> None:
    import cv2
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for x in geo["barlines"]:
        cv2.line(img, (int(x), 0), (int(x), img.shape[0] - 1), (255, 0, 0), 1)
    for c in geo["candidates"]:
        cv2.circle(img, (int(c["x"]), 4), 3, (255, 128, 0) if c in geo["candidates"] else (0, 0, 0), -1)
    cv2.line(img, (int(geo["header_x"]), 0), (int(geo["header_x"]), img.shape[0] - 1), (0, 160, 0), 1)
    for h in geo["heads"]:
        cv2.circle(img, (int(h["x"]), int(h["y"])), 5, (0, 0, 255), 1)
    cv2.imwrite(path, cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def cmd_sample(args) -> None:
    import cv2
    dump = load_dump(args.dump)
    params = resolve_params(args.tie_params, dump)
    if params is None:
        raise SystemExit("sample needs the shipped thresholds (--tie-params assets/recognizer/tie_rescoring_v5.json)")
    if dump.get("split") == "test":
        raise SystemExit("the audit sample is drawn from validation staves only (rule 8); refuse a test dump")
    rows = dump_sequences(dump, params)
    pools: Dict[str, list] = {k: [] for k, _ in SAMPLE_PLAN}
    for sid, pred, gt, origin in rows:
        pred_ties, gt_ties = tie_outcomes(pred, gt, origin)
        for d in pred_ties:
            if d["by_rule"]:
                pools["ins_right" if d["right"] else "ins_wrong"].append((sid, "pred", d["i"]))
        for d in gt_ties:
            if d["missed"]:
                pools["missed"].append((sid, "gt", d["i"]))
    rng = random.Random(args.seed)
    chosen = []
    for kind, n in SAMPLE_PLAN:
        pool = sorted(pools[kind])
        chosen += [(kind,) + c for c in rng.sample(pool, min(n, len(pool)))]
    rng.shuffle(chosen)
    print("pools: " + ", ".join(f"{k} {len(v)}" for k, v in pools.items()) + f"; sampled {len(chosen)} (seed {args.seed})")
    crops_dir = os.path.join(args.out_dir, "crops")
    os.makedirs(crops_dir, exist_ok=True)
    for old in glob.glob(os.path.join(crops_dir, "*.png")):
        os.remove(old)
    by_id = {r[0]: r for r in rows}
    items = {}
    status = Counter()
    for k, (kind, sid, seqname, i) in enumerate(chosen, 1):
        _, pred, gt, origin = by_id[sid]
        seq = pred if seqname == "pred" else gt
        img_path = find_image(sid, args.data_root)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        loc = locate_pair(gray, seq, i)
        crop, box = crop_pair(gray, loc, SCALE)
        cv2.imwrite(os.path.join(crops_dir, f"{k}.png"), crop)
        status[loc["status"]] += 1
        left, right = loc["left_index"], loc["right_index"]
        items[str(k)] = {
            "id": sid, "kind": kind, "seq": seqname, "tie_index": i, "context": tie_context(seq, i),
            "left_token": seq[left] if left is not None else None, "right_token": seq[right] if right is not None else None,
            "barline_between": loc["barline_between"], "image": os.path.relpath(img_path, args.data_root).replace(os.sep, "/"),
            "crop_box": box, "scale": SCALE,
            "pair_in_crop": {"left": [round((loc["x_left"] - box[0]) * SCALE, 1), round(loc["y_left"] * SCALE, 1) if loc.get("y_left") is not None else None] if loc.get("x_left") is not None else None,
                             "right": [round((loc["x_right"] - box[0]) * SCALE, 1), round(loc["y_right"] * SCALE, 1) if loc.get("y_right") is not None else None] if loc.get("x_right") is not None else None,
                             "barline": round((loc["x_bar"] - box[0]) * SCALE, 1) if loc.get("x_bar") is not None else None},
            "locator": {kk: (round(v, 2) if isinstance(v, float) else v) for kk, v in loc.items()
                        if kk not in ("left_index", "right_index", "barline_between", "x_left", "x_right", "y_left", "y_right", "x_bar", "margin", "window")},
            "pred": pred, "gt": gt,
        }
    print("locator status of the sampled pairs: " + ", ".join(f"{k} {v}" for k, v in sorted(status.items())))
    check = locator_check(rows, args.check_n, args.seed, args.data_root) if args.check_n else None
    if check:
        print(f"locator check on {check['n']} validation staves: barlines {check['barlines']}, heads-notes per staff "
              f"{check['heads_minus_notes_per_staff']}, bars with the exact head count {check['bars_with_exact_head_count']} of {check['bars_with_notes']}")
    key = {
        "iteration": "D28", "dump": args.dump, "split": dump.get("split"), "ckpt": dump.get("ckpt"), "tie_params": params,
        "seed": args.seed, "plan": dict(SAMPLE_PLAN), "pools": {k: len(v) for k, v in pools.items()},
        "kinds": {"ins_wrong": "a tie the rescoring rule inserted that the evaluator scores as an insertion (the label has no tie here)",
                  "ins_right": "a tie the rescoring rule inserted that is aligned to a label tie",
                  "missed": "a label tie with no predicted tie aligned to it after rescoring (deletion or substitution)"},
        "protocol": "For crop k, find the two noteheads of the same pitch nearest the centre (on either side of a barline, or "
                    "next to each other) and answer 'tie' if a curved line joins them, 'none' if nothing joins them, 'unsure' "
                    "otherwise; write answers.json as {k: answer} before reading this file.",
        "crop": "native PRIMUS render, full height, from the left note to the right note plus one staff height on each side "
                "(the whole bar when the bar's head count differs from its note count, 1.5 staff heights when the locator "
                "fell back to a proportional position), upscaled 3x, nothing drawn on it",
        "locator_status_counts": dict(status), "locator_check": check, "items": items,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "key.json"), "w") as f:
        json.dump(key, f, indent=1)
    print(f"wrote {len(items)} crops to {crops_dir} and {os.path.join(args.out_dir, 'key.json')}")


def cmd_score(args) -> None:
    res = score_dump(args.dump, args.tie_params, [t for t in args.ignore_tokens.split(",") if t])
    print_score(res)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
        print("wrote", args.out)


def cmd_score_all(args) -> None:
    out = {"iteration": "D28", "benchmark": "S1 (PRIMUS test, 8,768 staves)",
           "setaside_rule": "every 'note-P tie barline note-P' (same pitch P, exactly one barline) removed from prediction and truth",
           "rows": []}
    for label, path, params in S1_DUMPS:
        if not os.path.exists(path):
            print(f"{label}: {path} missing, skipped")
            out["rows"].append({"label": label, "dump": path, "missing": True})
            continue
        res = score_dump(path, params)
        res["label"] = label
        print_score(res, label)
        out["rows"].append(res)
    try:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        print("wrote", args.out)
    except OSError as e:
        print(f"COULD NOT WRITE {args.out}: {e}")


ANSWER_WORDS = {"tie": "tie", "yes": "tie", "drawn": "tie", "none": "none", "no": "none", "unsure": "unsure", "?": "unsure"}


def summarize_answers(key: dict, answers: dict) -> dict:
    per: Dict[str, Counter] = defaultdict(Counter)
    for k, item in key["items"].items():
        a = answers.get(k, answers.get(int(k)) if k.isdigit() else None)
        per[item["kind"]][ANSWER_WORDS.get(str(a).strip().lower(), "unanswered") if a is not None else "unanswered"] += 1
    out = {}
    for kind, c in per.items():
        n = sum(c.values())
        answered = n - c["unanswered"]
        out[kind] = {"n": n, "tie": c["tie"], "none": c["none"], "unsure": c["unsure"], "unanswered": c["unanswered"],
                     "tie_share_of_answered": round(c["tie"] / answered, 3) if answered else None}
    return out


def load_answers(path: str) -> Tuple[Dict[str, object], dict]:
    answers = json.load(open(path))
    meta = {}
    if isinstance(answers, dict) and isinstance(answers.get("answers"), (dict, list)):
        meta = {k: v for k, v in answers.items() if k != "answers"}
        answers = answers["answers"]
    if isinstance(answers, list):
        answers = {str(i + 1): a for i, a in enumerate(answers)}
    return {str(k): v for k, v in answers.items()}, meta


def cmd_summarize(args) -> None:
    key = json.load(open(os.path.join(args.out_dir, "key.json")))
    answers, meta = load_answers(args.answers)
    per_kind = summarize_answers(key, answers)
    answered = sum(s["n"] - s["unanswered"] for s in per_kind.values())
    if not answered:
        raise SystemExit(f"{args.answers} answers none of the {len(key['items'])} crops of key.json: it must map k -> "
                         "'tie' | 'none' | 'unsure' (a flat map, a list, or a record with the map under 'answers')")
    summ = {"iteration": "D28", "dump": key["dump"], "seed": key["seed"], "answers": args.answers, **meta,
            "crops": len(key["items"]), "answered": answered, "per_kind": per_kind}
    for kind, s in summ["per_kind"].items():
        print(f"{kind:10s} n={s['n']:3d}  tie drawn {s['tie']:3d}  none {s['none']:3d}  unsure {s['unsure']:3d}  unanswered {s['unanswered']}")
    path = os.path.join(args.out_dir, "summary.json")
    json.dump(summ, open(path, "w"), indent=1)
    print("wrote", path)


def cmd_check(args) -> None:
    dump = load_dump(args.dump)
    rows = dump_sequences(dump, None)
    res = locator_check(rows, args.n, args.seed, args.data_root, args.debug_dir)
    print(json.dumps(res, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="seeded audit crops from the validation tie dump")
    s.add_argument("--dump", default="output/postproc/v5_primus_val_ties.json")
    s.add_argument("--tie-params", default="assets/recognizer/tie_rescoring_v5.json")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", default=OUT_DIR)
    s.add_argument("--data-root", default="data")
    s.add_argument("--check-n", type=int, default=400, help="validation staves for the locator's self-check (0 = skip)")
    s.set_defaults(fn=cmd_sample)
    s = sub.add_parser("score", help="official and set-aside tie rows of one dump")
    s.add_argument("--dump", required=True)
    s.add_argument("--tie-params", default=None, help="thresholds JSON for a tie-score dump, or 'none' for greedy")
    s.add_argument("--ignore-tokens", default="")
    s.add_argument("--out", default="")
    s.set_defaults(fn=cmd_score)
    s = sub.add_parser("score-all", help="both rows for every archived S1 dump")
    s.add_argument("--out", default=os.path.join(OUT_DIR, "score_s1.json"))
    s.set_defaults(fn=cmd_score_all)
    s = sub.add_parser("summarize", help="answers.json -> summary.json")
    s.add_argument("--answers", default=os.path.join(OUT_DIR, "answers.json"))
    s.add_argument("--out-dir", default=OUT_DIR)
    s.set_defaults(fn=cmd_summarize)
    s = sub.add_parser("check", help="locator self-check on seeded validation staves")
    s.add_argument("--dump", default="output/postproc/v5_primus_val_ties.json")
    s.add_argument("--n", type=int, default=400)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--data-root", default="data")
    s.add_argument("--debug-dir", default="")
    s.add_argument("--out", default="")
    s.set_defaults(fn=cmd_check)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
