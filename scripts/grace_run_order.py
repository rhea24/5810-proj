"""The drawn order of grace-note runs, measured from the pixels: score, detect, canonicalize.

    python scripts/grace_run_order.py score --dump output/eval_v5/primus_test_preds.json --label v5
    python scripts/grace_run_order.py detect --split train --out output/grace_order/runs_train.json --audit-crops 50
    python scripts/grace_run_order.py canonicalize --runs output/grace_order/runs_train.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, OrderedDict
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.eval.metrics import align, per_category_errors  # noqa: E402

GRACE = "gracenote-"
AGN_GRACE = "gracenote."
STEPS = {c: i for i, c in enumerate("CDEFGAB")}
ACC = {"": 0, "#": 1, "##": 2, "b": -1, "bb": -2, "n": 0}

# detector geometry, in staff spaces
DET = {
    "kernel_w": 0.50, "kernel_h": 0.39,
    "small_area": (0.38, 0.68), "small_major": (0.83, 1.15), "small_minor": (0.57, 0.78), "small_fill": (0.62, 0.82),
    "normal_w": (1.05, 1.50), "normal_h": (0.88, 1.30), "normal_area": (0.72, 1.40), "normal_fill": (0.60, 0.95),
    "stem_len": (0.6, 2.0), "stem_frac": 0.9, "stem_width": 0.30,
    "clear_len": (0.6, 1.6), "clear_frac": 0.3, "clear_halfwidth": 0.2,
    "gap_max": 3.5,
    "y_tol": 0.30,
    "min_x": 3.0,
}


def is_grace(tok: str) -> bool:
    return tok.startswith(GRACE)


def pitch_key(tok: str) -> Tuple[int, int, str]:
    body = tok.split("-", 1)[1] if "-" in tok else tok
    pitch = body.split("_", 1)[0]
    step = STEPS.get(pitch[:1], 0)
    rest = pitch[1:]
    i = 0
    while i < len(rest) and rest[i] in "#bn":
        i += 1
    acc = ACC.get(rest[:i], 0)
    try:
        octave = int(rest[i:])
    except ValueError:
        octave = 0
    return octave * 7 + step, acc, tok


def position_key(tok: str) -> int:
    return pitch_key(tok)[0]


def grace_groups(tokens: Sequence[str]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    i, n = 0, len(tokens)
    while i < n:
        if is_grace(tokens[i]):
            j = i
            while j < n and is_grace(tokens[j]):
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def grace_runs(tokens: Sequence[str]) -> List[Tuple[int, int]]:
    return [(s, e) for s, e in grace_groups(tokens) if e - s >= 2]


def sort_runs(tokens: Sequence[str]) -> List[str]:
    out = list(tokens)
    for s, e in grace_runs(out):
        out[s:e] = sorted(out[s:e], key=pitch_key)
    return out


def direction(tokens: Sequence[str]) -> str:
    if len(tokens) < 2:
        return "single"
    keys = [pitch_key(t)[:2] for t in tokens]
    ups = sum(1 for a, b in zip(keys, keys[1:]) if b > a)
    downs = sum(1 for a, b in zip(keys, keys[1:]) if b < a)
    if ups and not downs:
        return "asc"
    if downs and not ups:
        return "desc"
    if not ups and not downs:
        return "flat"
    return "mixed"


def _row(cats: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    c = cats.get("gracenote", {"total": 0, "sub": 0, "del": 0, "ins": 0})
    err = c["sub"] + c["del"] + c["ins"]
    return {"total": c["total"], "sub": c["sub"], "del": c["del"], "ins": c["ins"], "errors": err,
            "error_pct": round(100.0 * err / max(c["total"], 1), 3)}


def grace_breakdown(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]],
                    label_gts: Optional[Sequence[Sequence[str]]] = None) -> Dict:
    tok = {"single": {"tokens": 0, "sub": 0, "del": 0, "ins": 0}, "run": {"tokens": 0, "sub": 0, "del": 0, "ins": 0}}
    other_ins = 0
    dirs: Dict[str, Dict[str, int]] = {}
    for si, (p, g) in enumerate(zip(preds, gts)):
        lg = label_gts[si] if label_gts is not None else g
        pairs = align(p, g)
        mg = {j: i for i, j in pairs}
        mp = {i: j for i, j in pairs}
        groups = grace_groups(g)
        owner = {}
        for k, (s, e) in enumerate(groups):
            for j in range(s, e):
                owner[j] = k
        wrong = [0] * len(groups)
        for k, (s, e) in enumerate(groups):
            kind = "run" if e - s >= 2 else "single"
            tok[kind]["tokens"] += e - s
            for j in range(s, e):
                if j not in mg:
                    tok[kind]["del"] += 1; wrong[k] += 1
                elif p[mg[j]] != g[j]:
                    tok[kind]["sub"] += 1; wrong[k] += 1
        for i, t in enumerate(p):
            if i in mp or not is_grace(t):
                continue
            prev_j = next((mp[a] for a in range(i - 1, -1, -1) if a in mp), -1)
            next_j = next((mp[a] for a in range(i + 1, len(p)) if a in mp), len(g))
            touched = {owner[j] for j in range(max(prev_j, 0), min(next_j + 1, len(g))) if j in owner}
            if not touched:
                other_ins += 1
                continue
            k = min(touched, key=lambda q: abs(groups[q][0] - i))
            s, e = groups[k]
            tok["run" if e - s >= 2 else "single"]["ins"] += 1
            wrong[k] += 1
        for k, (s, e) in enumerate(groups):
            if e - s < 2:
                continue
            run = list(g[s:e])
            d = dirs.setdefault(direction(lg[s:e]), {"runs": 0, "runs_wrong": 0, "tokens": 0, "tokens_wrong": 0,
                                                     "exactly_reversed": 0})
            d["runs"] += 1
            d["tokens"] += e - s
            d["tokens_wrong"] += wrong[k]
            if wrong[k]:
                d["runs_wrong"] += 1
            aligned = [p[mg[j]] for j in range(s, e) if j in mg]
            if len(aligned) == len(run) and aligned == run[::-1] and run != run[::-1]:
                d["exactly_reversed"] += 1
    for kind in tok.values():
        kind["wrong"] = kind["sub"] + kind["del"] + kind["ins"]
        kind["wrong_pct"] = round(100.0 * kind["wrong"] / max(kind["tokens"], 1), 2)
    for d in dirs.values():
        d["runs_wrong_pct"] = round(100.0 * d["runs_wrong"] / max(d["runs"], 1), 1)
        d["tokens_wrong_pct"] = round(100.0 * d["tokens_wrong"] / max(d["tokens"], 1), 1)
    return {"tokens": tok, "insertions_away_from_grace": other_ins,
            "by_label_direction": OrderedDict((k, dirs[k]) for k in ("asc", "desc", "mixed", "flat") if k in dirs)}


def score_items(items: Sequence[Dict], ignore: Sequence[str] = (), tie_params: Optional[dict] = None) -> Dict:
    ign = set(ignore)
    preds, gts = [], []
    for it in items:
        p = it["pred"]
        if tie_params and "conf" in it and "tie_gap" in it:
            from omr.inference.postprocess import rescore_ties
            p = rescore_ties(p, it["conf"], it["tie_gap"], **tie_params)
        preds.append([t for t in p if t not in ign])
        gts.append([t for t in it["gt"] if t not in ign])
    sp = [sort_runs(p) for p in preds]
    sg = [sort_runs(g) for g in gts]
    official = _row(per_category_errors(preds, gts))
    order_free = _row(per_category_errors(sp, sg))
    rel = (official["errors"] - order_free["errors"]) / max(official["errors"], 1)
    return {"n_staves": len(items), "official": official, "order_free": order_free,
            "errors_removed_by_order": official["errors"] - order_free["errors"], "share_of_errors_that_are_order": round(rel, 4),
            "official_breakdown": grace_breakdown(preds, gts), "order_free_breakdown": grace_breakdown(sp, sg, gts)}


def print_score(label: str, rep: Dict) -> None:
    for name in ("official", "order_free"):
        r = rep[name]
        print(f"  {label:18s} {name:10s} total={r['total']:5d} sub={r['sub']:4d} del={r['del']:4d} ins={r['ins']:4d} "
              f"errors={r['errors']:4d}  error={r['error_pct']:.2f} %")
    b = rep["official_breakdown"]
    t = b["tokens"]
    print(f"  {'':18s} wrong tokens: singles {t['single']['wrong']} of {t['single']['tokens']} ({t['single']['wrong_pct']} %), "
          f"runs {t['run']['wrong']} of {t['run']['tokens']} ({t['run']['wrong_pct']} %), "
          f"insertions away from grace notes {b['insertions_away_from_grace']}")
    for d, v in b["by_label_direction"].items():
        o = rep["order_free_breakdown"]["by_label_direction"].get(d, {})
        print(f"  {'':18s} {d:5s} runs={v['runs']:4d} wrong={v['runs_wrong']:4d} ({v['runs_wrong_pct']} %) "
              f"reversed={v['exactly_reversed']:3d} | order-free wrong={o.get('runs_wrong', 0)}")


def cmd_score(args) -> None:
    d = json.load(open(args.dump, encoding="utf-8"))
    items = d["items"] if isinstance(d, dict) else d
    ignore = [t for t in args.ignore_tokens.split(",") if t]
    tie_params = None
    if args.tie_rescoring:
        from omr.inference.postprocess import load_tie_params
        tie_params = load_tie_params(args.tie_rescoring)
        if tie_params is None:
            sys.exit(f"no tie parameters in {args.tie_rescoring}")
        if not all("conf" in it and "tie_gap" in it for it in items[:5]):
            sys.exit("--tie-rescoring needs a --dump-tie-scores dump (conf + tie_gap per staff)")
    rep = score_items(items, ignore, tie_params)
    rep.update({"label": args.label, "dump": args.dump, "ignore": ignore, "tie_rescoring": args.tie_rescoring or None,
                "record": "D29"})
    print(f"{args.dump}  n={rep['n_staves']}" + (f"  tie rescoring {args.tie_rescoring}" if args.tie_rescoring else ""))
    print_score(args.label, rep)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(rep, open(args.out, "w"), indent=1)
        print("wrote", args.out)
    if args.table:
        table = json.load(open(args.table)) if os.path.exists(args.table) else {}
        table[args.label] = {"dump": args.dump, "tie_rescoring": args.tie_rescoring or None, "ignore": ignore,
                             "official": rep["official"], "order_free": rep["order_free"],
                             "errors_removed_by_order": rep["errors_removed_by_order"],
                             "singles_vs_runs": rep["official_breakdown"]["tokens"],
                             "by_label_direction": rep["official_breakdown"]["by_label_direction"]}
        os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)
        json.dump(table, open(args.table, "w"), indent=1)
        print("updated", args.table)


def iter_index(path: str, with_text: bool = False) -> Iterator:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    dec = json.JSONDecoder()
    pos = text.index("[") + 1
    n = len(text)
    while pos < n:
        while pos < n and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= n or text[pos] == "]":
            return
        start = pos
        obj, pos = dec.raw_decode(text, pos)
        yield (obj, text[start:pos]) if with_text else obj


def load_split(path: str) -> Dict[str, set]:
    return {k: set(v) for k, v in json.load(open(path, encoding="utf-8")).items()}


def load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        from PIL import Image
        img = np.array(Image.open(path).convert("L"))
    return img


def binarise(img: np.ndarray) -> np.ndarray:
    _, ink = cv2.threshold(img, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return ink.astype(np.uint8)


def find_staff_lines(ink: np.ndarray):
    h, w = ink.shape
    rows = ink.sum(1).astype(np.int64)
    cand = np.flatnonzero(rows > 0.5 * w)
    groups: List[List[int]] = []
    for r in cand.tolist():
        if groups and r - groups[-1][-1] <= 1:
            groups[-1].append(r)
        else:
            groups.append([r])
    if len(groups) > 5:
        groups = sorted(sorted(groups, key=lambda g: -max(rows[g]))[:5], key=lambda g: g[0])
    if len(groups) != 5:
        return None
    centres = [float(np.mean(g)) for g in groups]
    diffs = np.diff(centres)
    space = float(diffs.mean())
    if space <= 4 or diffs.max() - diffs.min() > 0.2 * space:
        return None
    return centres, space, [(g[0], g[-1]) for g in groups]


def remove_staff_lines(ink: np.ndarray, bands: Sequence[Tuple[int, int]]) -> np.ndarray:
    out = ink.copy()
    h, w = ink.shape
    zero = np.zeros(w, np.uint8)
    for top, bot in bands:
        above = ink[top - 1] if top - 1 >= 0 else zero
        below = ink[bot + 1] if bot + 1 < h else zero
        only = (above == 0) & (below == 0)
        out[top:bot + 1, only] = 0
    return out


def _odd(x: float) -> int:
    return max(3, int(round(x)) | 1)


def _in(v: float, lo_hi: Tuple[float, float]) -> bool:
    return lo_hi[0] <= v <= lo_hi[1]


def _stem(ink: np.ndarray, nl: np.ndarray, x_left: int, x_right: int, cx: float, cy: float, space: float) -> bool:
    h, w = ink.shape
    lo, hi = DET["stem_len"]
    c0, c1 = DET["clear_len"]
    hw = DET["clear_halfwidth"] * space

    def thin_stem(x0, x1, y0, y1):
        x0, x1, y0, y1 = max(0, x0), min(w, x1), max(0, y0), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return False
        strip = ink[y0:y1, x0:x1]
        runs = []
        for row in strip:
            best = cur = 0
            for v in row:
                cur = cur + 1 if v else 0
                best = max(best, cur)
            runs.append(best)
        with_ink = [r for r in runs if r > 0]
        if len(with_ink) < DET["stem_frac"] * len(runs):
            return False
        return float(np.median(with_ink)) <= DET["stem_width"] * space

    def clear(y0, y1):
        x0, x1 = max(0, int(round(cx - hw))), min(w, int(round(cx + hw)) + 1)
        y0, y1 = max(0, y0), min(h, y1)
        if y1 <= y0 or x1 <= x0:
            return True
        return float((nl[y0:y1, x0:x1].max(axis=1) > 0).mean()) <= DET["clear_frac"]

    up = (thin_stem(x_right - 5, x_right + 2, int(round(cy - hi * space)), int(round(cy - lo * space)))
          and clear(int(round(cy + c0 * space)), int(round(cy + c1 * space))))
    down = (thin_stem(x_left - 1, x_left + 6, int(round(cy + lo * space)), int(round(cy + hi * space)))
            and clear(int(round(cy - c1 * space)), int(round(cy - c0 * space))))
    return up or down


def _axes(mask: np.ndarray) -> Tuple[float, float]:
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return 0.0, 0.0
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    ev = np.linalg.eigvalsh(cov)
    return 4.0 * float(np.sqrt(max(ev[1], 0.0))), 4.0 * float(np.sqrt(max(ev[0], 0.0)))


def find_heads(ink: np.ndarray, space: float, bands) -> Tuple[List[Dict], List[Dict], np.ndarray]:
    nl = remove_staff_lines(ink, bands)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(DET["kernel_w"] * space), _odd(DET["kernel_h"] * space)))
    opened = cv2.morphologyEx(nl, cv2.MORPH_OPEN, k)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(opened, connectivity=8)
    small, normal = [], []
    s2 = space * space
    for c in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[c])
        if not 0.3 * s2 <= area <= 1.5 * s2:
            continue
        fill = area / float(bw * bh)
        cx, cy = float(cents[c][0]), float(cents[c][1])
        rec = {"x": round(cx, 1), "y": round(cy, 1), "w": bw, "h": bh, "area": area, "fill": round(fill, 3)}
        if (_in(bw / space, DET["normal_w"]) and _in(bh / space, DET["normal_h"]) and _in(area / s2, DET["normal_area"])
                and _in(fill, DET["normal_fill"])):
            normal.append(rec)
            continue
        if not (_in(area / s2, DET["small_area"]) and _in(fill, DET["small_fill"]) and cx >= DET["min_x"] * space):
            continue
        major, minor = _axes((lab[y:y + bh, x:x + bw] == c).astype(np.uint8))
        rec.update({"major": round(major, 1), "minor": round(minor, 1)})
        if (_in(major / space, DET["small_major"]) and _in(minor / space, DET["small_minor"])
                and _stem(ink, nl, x, x + bw, cx, cy, space)):
            small.append(rec)
    small.sort(key=lambda r: r["x"])
    normal.sort(key=lambda r: r["x"])
    return small, normal, opened


def group_heads(small: Sequence[Dict], normal: Sequence[Dict], space: float) -> List[List[Dict]]:
    groups: List[List[Dict]] = []
    nx = [r["x"] for r in normal]
    for r in small:
        if groups:
            prev = groups[-1][-1]
            between = any(prev["x"] < x < r["x"] for x in nx)
            if r["x"] - prev["x"] > DET["gap_max"] * space or between:
                groups.append([r])
                continue
            groups[-1].append(r)
        else:
            groups.append([r])
    return groups


def agnostic_position(tok: str) -> Optional[int]:
    """Staff position of an agnostic token in half-steps above the bottom line (L1 = 0, S1 = 1, S0 = -1)."""
    if "-" not in tok:
        return None
    pos = tok.split("-", 1)[1]  # 'L-1' keeps its sign
    try:
        n = int(pos[1:])
    except ValueError:
        return None
    if pos[0] == "L":
        return 2 * (n - 1)
    if pos[0] == "S":
        return 2 * n - 1
    return None


def resolve_run(run_tokens: List[str], agn_tokens: List[str], heads: List[Dict], centres: Sequence[float],
                space: float) -> Tuple[str, Optional[str], Optional[List[str]], Optional[List[int]]]:
    k = len(run_tokens)
    if len(heads) != k:
        return "unresolved", "head_count", None, None
    pos = [position_key(t) for t in run_tokens]
    for i in range(k):
        for j in range(i + 1, k):
            if pos[i] == pos[j] and run_tokens[i] != run_tokens[j]:
                return "unresolved", "ambiguous_same_position", None, None
    y_l1 = centres[-1]  # L1 is the bottom line (largest y)
    by_pitch = sorted(range(k), key=lambda i: (pos[i], i))
    staff_pos = [int(round((y_l1 - h["y"]) * 2.0 / space)) for h in heads]
    by_height = sorted(range(k), key=lambda i: (staff_pos[i], i))
    assign = [None] * k
    for r in range(k):
        assign[by_height[r]] = by_pitch[r]
    for hi in range(k):
        ti = assign[hi]
        ap = agnostic_position(agn_tokens[ti]) if ti < len(agn_tokens) else None
        if ap is None:
            return "unresolved", "agnostic_position", None, None
        y_exp = y_l1 - ap * space / 2.0
        if abs(heads[hi]["y"] - y_exp) > DET["y_tol"] * space:
            return "unresolved", "y_mismatch", None, None
    perm = [int(assign[hi]) for hi in range(k)]
    drawn = [run_tokens[p] for p in perm]
    return "resolved", None, drawn, perm


def detect_entry(entry: Dict, img: np.ndarray) -> Tuple[List[Dict], Dict]:
    sem, agn = entry["semantic"], entry.get("agnostic", [])
    groups_gt = grace_groups(sem)
    runs = [(s, e) for s, e in groups_gt if e - s >= 2]
    agn_grace = [t for t in agn if t.startswith(AGN_GRACE)]
    sem_grace_idx = [i for i, t in enumerate(sem) if is_grace(t)]
    base = {"id": entry["id"], "image": entry["image"]}
    diag: Dict = {"small": [], "normal": [], "space": None}

    def fail(reason: str) -> Tuple[List[Dict], Dict]:
        return ([dict(base, span=[s, e], gt=sem[s:e], label_dir=direction(sem[s:e]), status="unresolved", reason=reason,
                      drawn=None, perm=None, heads=[], space=diag["space"]) for s, e in runs], diag)

    ink = binarise(img)
    st = find_staff_lines(ink)
    if st is None:
        return fail("staff_lines")
    centres, space, bands = st
    diag["space"] = round(space, 2)
    small, normal, _ = find_heads(ink, space, bands)
    diag["small"], diag["normal"] = small, normal
    groups = group_heads(small, normal, space)
    diag["group_sizes"] = [len(g) for g in groups]
    diag["gt_group_sizes"] = [e - s for s, e in groups_gt]
    if len(agn_grace) != len(sem_grace_idx):
        return fail("agnostic_count")
    if not small:
        return fail("no_small_heads")
    if len(groups) != len(groups_gt):
        return fail("group_count")
    if any(len(g) != e - s for g, (s, e) in zip(groups, groups_gt)):
        return fail("group_sizes")
    out = []
    for g, (s, e) in zip(groups, groups_gt):
        if e - s < 2:
            continue
        run_tokens = sem[s:e]
        agn_tokens = [agn_grace[sem_grace_idx.index(i)] for i in range(s, e)]
        status, reason, drawn, perm = resolve_run(run_tokens, agn_tokens, g, centres, space)
        rec = dict(base, span=[s, e], gt=run_tokens, label_dir=direction(run_tokens), status=status, reason=reason,
                   drawn=drawn, perm=perm, heads=[[h["x"], h["y"], h["w"], h["h"], h["area"]] for h in g],
                   space=round(space, 2))
        if drawn is not None:
            rec["drawn_dir"] = direction(drawn)
            rec["agree"] = drawn == run_tokens
        out.append(rec)
    return out, diag


def summarise(records: Sequence[Dict]) -> Dict:
    n = len(records)
    res = [r for r in records if r["status"] == "resolved"]
    reasons = Counter(r["reason"] for r in records if r["status"] != "resolved")
    by_dir: Dict[str, Dict] = {}
    for d in ("asc", "desc", "mixed", "flat"):
        rr = [r for r in records if r["label_dir"] == d]
        if not rr:
            continue
        rs = [r for r in rr if r["status"] == "resolved"]
        by_dir[d] = {"runs": len(rr), "resolved": len(rs), "agree": sum(r["agree"] for r in rs),
                     "agree_pct_of_resolved": round(100.0 * sum(r["agree"] for r in rs) / max(len(rs), 1), 1),
                     "drawn_dir": dict(Counter(r["drawn_dir"] for r in rs))}
    by_size = {}
    for name, sel in (("2", lambda r: len(r["gt"]) == 2), ("3+", lambda r: len(r["gt"]) >= 3)):
        rr = [r for r in records if sel(r)]
        rs = [r for r in rr if r["status"] == "resolved"]
        by_size[name] = {"runs": len(rr), "resolved": len(rs), "agree": sum(r["agree"] for r in rs)}
    drawn = Counter(r["drawn_dir"] for r in res)
    return {"runs": n, "resolved": len(res), "resolved_pct": round(100.0 * len(res) / max(n, 1), 1),
            "staves": len({r["id"] for r in records}), "staves_resolved_all": len({r["id"] for r in records}) - len(
                {r["id"] for r in records if r["status"] != "resolved"}),
            "unresolved_reasons": dict(reasons),
            "label_agrees_with_drawn": sum(r["agree"] for r in res),
            "label_agrees_pct_of_resolved": round(100.0 * sum(r["agree"] for r in res) / max(len(res), 1), 1),
            "drawn_order": {"sorted_ascending": drawn.get("asc", 0), "sorted_descending": drawn.get("desc", 0),
                            "other": drawn.get("mixed", 0), "flat": drawn.get("flat", 0)},
            "by_label_direction": by_dir, "by_run_length": by_size,
            "label_dir_x_drawn_dir": {f"{a}->{b}": c for (a, b), c in sorted(Counter((r["label_dir"], r["drawn_dir"]) for r in res).items())}}


def write_audit(records: Sequence[Dict], n: int, out_dir: str, data_root: str, seed: int) -> Dict:
    rng = random.Random(seed)
    strata: Dict[Tuple[str, str], List[Dict]] = {}
    for r in records:
        if r["status"] != "resolved" or r["label_dir"] not in ("asc", "desc", "mixed"):
            continue
        strata.setdefault((r["label_dir"], "2" if len(r["gt"]) == 2 else "3+"), []).append(r)
    keys = sorted(strata)
    for k in keys:
        rng.shuffle(strata[k])
    chosen: List[Dict] = []
    while len(chosen) < n and any(strata[k] for k in keys):
        for k in keys:
            if strata[k] and len(chosen) < n:
                chosen.append(strata[k].pop())
    rng.shuffle(chosen)
    os.makedirs(out_dir, exist_ok=True)
    key = {}
    for k, r in enumerate(chosen, 1):
        img = load_gray(os.path.join(data_root, r["image"]))
        h, w = img.shape[:2]
        sp = r["space"]
        xs = [hd[0] for hd in r["heads"]]
        x0, x1 = int(max(0, min(xs) - 2.0 * sp)), int(min(w, max(xs) + 3.0 * sp))
        crop = img[:, x0:x1]
        big = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(out_dir, f"{k}.png"), big)
        key[str(k)] = {"id": r["id"], "gt_order": r["gt"], "detector_order": r["drawn"], "label_dir": r["label_dir"],
                       "run_length": len(r["gt"]), "agree": r["agree"], "window_x": [x0, x1], "heads": r["heads"]}
    json.dump({"note": "answer the drawn left-to-right order of the small noteheads in <k>.png before reading this",
               "seed": seed, "n": len(chosen), "items": key}, open(os.path.join(out_dir, "key.json"), "w"), indent=1)
    return {"n": len(chosen), "dir": out_dir, "strata": {f"{a}/{b}": sum(1 for r in chosen if r["label_dir"] == a and
                                                                        ("2" if len(r["gt"]) == 2 else "3+") == b)
                                                        for a, b in keys}}


def cmd_detect(args) -> None:
    split = load_split(args.split_file)
    want = None if args.split == "all" else split[args.split]
    of = {i: k for k, v in split.items() for i in v}
    only = set(args.ids.split(",")) if args.ids else None
    records: List[Dict] = []
    gaps_within: List[float] = []
    gaps_between: List[float] = []
    n_staves = 0
    debug = args.debug_dir
    if debug:
        os.makedirs(debug, exist_ok=True)
    for e in iter_index(args.index):
        if want is not None and e["id"] not in want:
            continue
        if only and e["id"] not in only:
            continue
        if not grace_runs(e["semantic"]):
            continue
        img = load_gray(os.path.join(args.data_root, e["image"]))
        recs, diag = detect_entry(e, img)
        for r in recs:
            r["split"] = of.get(e["id"], "?")
        records.extend(recs)
        n_staves += 1
        small = diag["small"]
        gt_sizes = diag.get("gt_group_sizes", [])
        if small and len(small) == sum(gt_sizes) and diag["space"]:
            owner = [k for k, s in enumerate(gt_sizes) for _ in range(s)]
            for a in range(1, len(small)):
                gap = (small[a]["x"] - small[a - 1]["x"]) / diag["space"]
                (gaps_within if owner[a] == owner[a - 1] else gaps_between).append(gap)
        if debug and any(r["status"] != "resolved" for r in recs):
            vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            for hd in diag["small"]:
                cv2.rectangle(vis, (int(hd["x"] - hd["w"] / 2), int(hd["y"] - hd["h"] / 2)),
                              (int(hd["x"] + hd["w"] / 2), int(hd["y"] + hd["h"] / 2)), (0, 0, 255), 1)
            for hd in diag["normal"]:
                cv2.rectangle(vis, (int(hd["x"] - hd["w"] / 2), int(hd["y"] - hd["h"] / 2)),
                              (int(hd["x"] + hd["w"] / 2), int(hd["y"] + hd["h"] / 2)), (0, 160, 0), 1)
            cv2.imwrite(os.path.join(debug, f"{e['id']}.png"), cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        if args.limit and n_staves >= args.limit:
            break
        if n_staves % 200 == 0:
            print(f"  {n_staves} staves, {len(records)} runs, resolved {sum(r['status'] == 'resolved' for r in records)}", flush=True)
    summary = summarise(records)

    def q(v):
        if not v:
            return None
        a = np.array(v)
        return {"n": len(v), "min": round(float(a.min()), 2), "p05": round(float(np.percentile(a, 5)), 2),
                "median": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2),
                "max": round(float(a.max()), 2)}

    summary["head_gaps_in_staff_spaces"] = {"within_run": q(gaps_within), "between_groups": q(gaps_between)}
    summary["staves_scanned"] = n_staves
    summary["params"] = DET
    audit = None
    if args.audit_crops:
        audit = write_audit(records, args.audit_crops, args.audit_dir, args.data_root, args.seed)
        summary["audit"] = audit
    print(f"[{args.split}] staves {n_staves}  runs {summary['runs']}  resolved {summary['resolved']} ({summary['resolved_pct']} %)  "
          f"label order == drawn order: {summary['label_agrees_with_drawn']} of {summary['resolved']} "
          f"({summary['label_agrees_pct_of_resolved']} %)")
    print(f"  drawn order sorted: {summary['drawn_order']}")
    print(f"  unresolved: {summary['unresolved_reasons']}")
    for d, v in summary["by_label_direction"].items():
        print(f"  label {d:5s} runs={v['runs']:5d} resolved={v['resolved']:5d} agree={v['agree']:5d} ({v['agree_pct_of_resolved']} %) drawn={v['drawn_dir']}")
    print(f"  gaps (staff spaces): within run {summary['head_gaps_in_staff_spaces']['within_run']}  "
          f"between groups {summary['head_gaps_in_staff_spaces']['between_groups']}")
    if audit:
        print(f"  audit crops: {audit}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"record": "D29", "split": args.split, "index": args.index, "summary": summary, "runs": records},
              open(args.out, "w"), indent=0)
    print("wrote", args.out)
    if args.summary:
        allsum = json.load(open(args.summary)) if os.path.exists(args.summary) else {}
        allsum[args.split] = {k: v for k, v in summary.items() if k != "params"}
        allsum["params"] = DET
        allsum["record"] = "D29"
        json.dump(allsum, open(args.summary, "w"), indent=1)
        print("updated", args.summary)


def agnostic_segments(agn: Sequence[str]) -> List[List]:
    segs: List[List] = []
    pending: List[str] = []
    for t in agn:
        if t.startswith("accidental."):
            pending.append(t)
        elif t.startswith(AGN_GRACE):
            segs.append(["grace", pending + [t]])
            pending = []
        elif t.startswith("dot") and segs and segs[-1][0] == "grace" and not pending:
            segs[-1][1].append(t)
        else:
            for p in pending:
                segs.append(["plain", [p]])
            pending = []
            segs.append(["plain", [t]])
    for p in pending:
        segs.append(["plain", [p]])
    return segs


def apply_runs(entry: Dict, runs: Sequence[Dict]) -> Tuple[Optional[Dict], str]:
    sem = list(entry["semantic"])
    agn = list(entry.get("agnostic", []))
    segs = agnostic_segments(agn)
    grace_segs = [i for i, s in enumerate(segs) if s[0] == "grace"]
    sem_grace = [i for i, t in enumerate(sem) if is_grace(t)]
    if len(grace_segs) != len(sem_grace):
        return None, "agnostic_count"
    changed = False
    for r in runs:
        s, e = r["span"]
        perm = r["perm"]
        if sem[s:e] != r["gt"] or sorted(perm) != list(range(e - s)):
            return None, "span_mismatch"
        if perm == list(range(e - s)):
            continue
        ks = [sem_grace.index(i) for i in range(s, e)]
        seg_ids = [grace_segs[k] for k in ks]
        if seg_ids != list(range(seg_ids[0], seg_ids[0] + len(seg_ids))):
            return None, "agnostic_not_contiguous"
        sem[s:e] = [sem[s + p] for p in perm]
        units = [segs[i][1] for i in seg_ids]
        for i, p in zip(seg_ids, perm):
            segs[i] = ["grace", units[p]]
        changed = True
    if not changed:
        return None, "identity"
    new = dict(entry)
    new["semantic"] = sem
    new["agnostic"] = [t for seg in segs for t in seg[1]]
    return new, "changed"


def rewrite_index(src: str, dst: str, plan: Dict[str, List[Dict]], train: set, stats: Counter, label: str,
                  reference: Optional[Dict[str, List[str]]] = None) -> Dict[str, List[str]]:
    changed: Dict[str, List[str]] = {}
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    with open(dst, "w", encoding="utf-8") as f:
        f.write("[")
        first = True
        for e, raw in iter_index(src, with_text=True):
            text = raw
            runs = plan.get(e["id"])
            if runs and e["id"] in train:
                if reference is not None and e["id"] not in reference:
                    stats[f"{label}_skipped_unchanged_in_primus"] += 1
                else:
                    new, why = apply_runs(e, runs)
                    if new is not None and json.dumps(new) == raw:
                        new, why = None, "identity_text"
                    stats[f"{label}_staves_{why}"] += 1
                    if new is not None:
                        text = json.dumps(new)
                        changed[e["id"]] = new["semantic"]
                        if reference is not None and reference[e["id"]] != new["semantic"]:
                            stats[f"{label}_camera_semantic_differs"] += 1
            elif runs:
                stats[f"{label}_runs_file_ids_outside_train"] += 1
            f.write(text if first else ", " + text)
            first = False
        f.write("]")
    return changed


def cmd_canonicalize(args) -> None:
    split = load_split(args.split_file)
    train = split["train"]
    d = json.load(open(args.runs, encoding="utf-8"))
    recs = d["runs"] if isinstance(d, dict) else d
    plan: Dict[str, List[Dict]] = {}
    stats: Counter = Counter()
    for r in recs:
        if r["status"] != "resolved":
            stats["runs_unresolved"] += 1
            continue
        if r["id"] not in train:
            stats["runs_resolved_outside_train_ignored"] += 1
            continue
        if r["perm"] == list(range(len(r["perm"]))):
            stats["runs_unchanged_identity"] += 1
        else:
            stats["runs_to_reorder"] += 1
        plan.setdefault(r["id"], []).append(r)
    stats["runs_total_in_file"] = len(recs)
    prim_sem: Dict[str, List[str]] = {}
    for e in iter_index(args.index):
        if e["id"] in plan:
            prim_sem[e["id"]] = e["semantic"]
    changed = rewrite_index(args.index, args.out, plan, train, stats, "primus")
    stats["primus_staves_touched"] = len(changed)
    stats["primus_runs_reordered"] = sum(1 for i in changed for r in plan[i] if r["perm"] != list(range(len(r["perm"])))
                                         and [r["gt"][p] for p in r["perm"]] != r["gt"])
    print(f"primus: {stats['primus_staves_touched']} staves rewritten, {stats['primus_runs_reordered']} runs re-ordered -> {args.out}")
    if args.camera:
        n_cam, bad_id, bad_sem = 0, 0, 0
        differs: set = set()
        for e in iter_index(args.camera):
            n_cam += 1
            if e["id"] in plan:
                if e["id"] not in prim_sem:
                    bad_id += 1
                elif e["semantic"] != prim_sem[e["id"]]:
                    bad_sem += 1
                    differs.add(e["id"])
        stats.update({"camera_entries": n_cam, "camera_ids_not_in_primus": bad_id, "camera_semantic_differs_before": bad_sem})
        if bad_id or bad_sem:
            print(f"camera index: {bad_id} ids missing from PRIMUS, {bad_sem} with different semantic labels - those staves are left unchanged")
        cam_plan = {i: r for i, r in plan.items() if i in prim_sem and i not in differs}
        cam_changed = rewrite_index(args.camera, args.camera_out, cam_plan, train, stats, "camera", reference=changed)
        stats["camera_staves_touched"] = len(cam_changed)
        print(f"camera: {len(cam_changed)} staves rewritten -> {args.camera_out}")
    out = {"record": "D30 training labels (D29 detector)", "runs_file": args.runs, "index": args.index, "out": args.out,
           "camera": args.camera or None, "camera_out": args.camera_out if args.camera else None,
           "train_ids_only": True, "stats": dict(sorted(stats.items()))}
    os.makedirs(os.path.dirname(args.stats) or ".", exist_ok=True)
    json.dump(out, open(args.stats, "w"), indent=1)
    for k, v in sorted(stats.items()):
        print(f"  {k:45s} {v}")
    print("wrote", args.stats)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="official and order-free S1 grace rows from a prediction dump")
    s.add_argument("--dump", required=True)
    s.add_argument("--label", default="")
    s.add_argument("--ignore-tokens", default="", help="comma-separated tokens dropped from pred and gt (as the evaluator)")
    s.add_argument("--tie-rescoring", default="", help="tie thresholds JSON to apply to a --dump-tie-scores dump first")
    s.add_argument("--out", default="")
    s.add_argument("--table", default="", help="JSON table of rows keyed by --label, created / updated")
    s.set_defaults(func=cmd_score)
    d = sub.add_parser("detect", help="drawn order of every grace run from the images")
    d.add_argument("--index", default="data/primus_index.json")
    d.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    d.add_argument("--split-file", default="data/primus_split.json")
    d.add_argument("--data-root", default="data")
    d.add_argument("--out", default="")
    d.add_argument("--summary", default="output/grace_order/summary.json")
    d.add_argument("--audit-crops", type=int, default=0)
    d.add_argument("--audit-dir", default="output/grace_order/audit")
    d.add_argument("--seed", type=int, default=29)
    d.add_argument("--limit", type=int, default=0, help="stop after this many staves with runs (development)")
    d.add_argument("--ids", default="", help="comma-separated ids to run on (development)")
    d.add_argument("--debug-dir", default="", help="write component pictures of the unresolved staves here (development)")
    d.set_defaults(func=cmd_detect)
    c = sub.add_parser("canonicalize", help="TRAIN labels in the drawn order")
    c.add_argument("--runs", default="output/grace_order/runs_train.json")
    c.add_argument("--index", default="data/primus_index.json")
    c.add_argument("--camera", default="data/camera_primus_index.json")
    c.add_argument("--split-file", default="data/primus_split.json")
    c.add_argument("--out", default="data/primus_index_graceorder.json")
    c.add_argument("--camera-out", default="data/camera_primus_index_graceorder.json")
    c.add_argument("--stats", default="output/grace_order/canonicalize_stats.json")
    c.set_defaults(func=cmd_canonicalize)
    args = ap.parse_args(argv)
    if args.cmd == "detect" and not args.out:
        args.out = f"output/grace_order/runs_{args.split}.json"
    args.func(args)


if __name__ == "__main__":
    main()
