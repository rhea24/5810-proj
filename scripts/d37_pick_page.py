"""D37: pick the second held-out C2 page mechanically.

Among data/scores/rach2/pages/p009.png - p051.png, the page whose PIANO staves carry the most columns of >= 3 noteheads
in a filled + hollow blob census.  Nothing here reads a note: the page pipeline's analysis (CPU, no recognizer) finds the
staves and systems; the piano pair of a system is, in this order, the lowest pair of adjacent staves joined by a BRACE
with at least four staves below it (the strings; the cello / bass brace inside the string bracket has at most one
below), else - in a system of seven staves or more - the two staves above the five string staves, else the lowest
braced pair (a piano-only system).  The brace is found here, not by the pipeline's detector (which misses most of this
engraving's braces and reports brackets as braces): a connected component in the margin left of the pair's staff
lines (0.3-6 sp left of the staff start) that is 85-130 % of the pair's height (upper top line to lower bottom line),
whose bounding box is 0.8-3.5 sp wide while its stroke is thin (no row of its middle 60 % wider than 0.8 sp) - the
curly line of a brace, where a bracket is a straight bar as wide as its box.  The census counts, inside each piano staff's crop box,
filled heads (staff lines and stems removed by openings, components 0.7-1.9 sp wide, 0.55-1.35 sp tall, >= 35 % filled
- the investigator's rule of the design notes) and hollow heads (the binary closed with a 0.5 sp ellipse, components
0.7-2.4 sp wide, 0.55-6.5 sp tall, at least 60 % filled after the closing and 25-75 % before it - a ring, not a slur
fragment - not already counted, round(height / sp) heads each: stacked hollow thirds merge into one component), clusters
heads into columns 1.0 sp wide and counts the columns with >= 3 heads.
The census of every page, the chosen piano staves and the pick are written to output/d37/pick_page.json; the page with
the most such columns is C2's second held-out page, labelled under the C2 protocol before any candidate reads it.

    python scripts/d37_pick_page.py --first 9 --last 51 --out output/d37/pick_page.json
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from omr.inference.page import PagePipeline  # noqa: E402

PAGES_DIR = os.path.join("data", "scores", "rach2", "pages")


def has_brace(binary, upper, lower):
    sp = float(upper.spacing)
    top, bottom = int(upper.lines[0]), int(lower.lines[-1])
    xs = int(min(upper.x0, lower.x0))
    x0, x1 = max(0, int(xs - 6 * sp)), max(0, int(xs - 0.3 * sp))
    y0, y1 = max(0, int(top - 1.5 * sp)), min(binary.shape[0] - 1, int(bottom + 1.5 * sp))
    if x1 <= x0 or y1 <= y0:
        return False
    sub = (binary[y0:y1 + 1, x0:x1 + 1] > 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
    height = bottom - top
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if not (0.85 * height <= h <= 1.3 * height):
            continue
        if not (0.8 * sp <= w <= 3.5 * sp):
            continue
        rows = (lab[y:y + h, x:x + w] == k)
        mid = rows[int(0.2 * h): max(int(0.2 * h) + 1, int(0.8 * h))]
        widths = mid.sum(axis=1)
        if widths.size and widths.max() <= 0.8 * sp:
            return True
    return False


def piano_pairs(page):
    """[(system, upper staff index, lower staff index, method)], at most one piano pair per system."""
    systems = {}
    for i, s in enumerate(page.staves):
        systems.setdefault(s.system, []).append(i)
    out = []
    for sysno, idx in sorted(systems.items()):
        idx.sort(key=lambda i: page.staves[i].top)
        pos = {i: k for k, i in enumerate(idx)}
        n = len(idx)
        cands = [(u, l) for u, l in zip(idx, idx[1:]) if has_brace(page.binary, page.staves[u], page.staves[l])]
        with_strings = [(u, l) for u, l in cands if n - 1 - pos[l] >= 4]
        if with_strings:
            u, l = max(with_strings, key=lambda p: pos[p[0]])
            out.append((sysno, u, l, "lowest brace with >= 4 staves below"))
        elif n >= 7:
            out.append((sysno, idx[n - 7], idx[n - 6], "no brace with >= 4 staves below: the two staves above the five string staves"))
        elif cands:
            u, l = max(cands, key=lambda p: pos[p[0]])
            out.append((sysno, u, l, "lowest brace (a system of fewer than seven staves)"))
    return out


def _components(mask, sp, w_range, h_range, min_fill):
    n, _, stats, cents = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if w_range[0] * sp <= w <= w_range[1] * sp and h_range[0] * sp <= h <= h_range[1] * sp and area >= min_fill * w * h:
            out.append((float(cents[k][0]), float(cents[k][1]), int(w), int(h)))
    return out


def head_census(binary, staff):
    x0, y0, x1, y1 = staff.crop_box
    sp = float(staff.spacing)
    sub = binary[y0:y1 + 1, x0:x1 + 1]
    k = max(2, int(round(0.45 * sp)))
    no_lines = cv2.morphologyEx(sub, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    heads_only = cv2.morphologyEx(no_lines, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    filled = _components(heads_only, sp, (0.7, 1.9), (0.55, 1.35), 0.35)
    e = max(3, int(round(0.5 * sp)))
    closed = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    hollow = []
    for cx, cy, w, h in _components(closed, sp, (0.7, 2.4), (0.55, 6.5), 0.6):
        if any(abs(fx - cx) <= w / 2 + 1 and abs(fy - cy) <= h / 2 + 1 for fx, fy, _, _ in filled):
            continue
        bx0, by0 = int(round(cx - w / 2)), int(round(cy - h / 2))
        before = (sub[max(0, by0):by0 + h, max(0, bx0):bx0 + w] > 0).mean() if w and h else 0.0
        if not (0.25 <= before <= 0.75):
            continue
        hollow.append((cx, cy, w, h, int(min(6, max(1, round(h / sp))))))
    xs = sorted([(cx, 1) for cx, _, _, _ in filled] + [(cx, n) for cx, _, _, _, n in hollow])
    columns = []
    for cx, n in xs:
        if columns and cx - columns[-1][0] <= 1.0 * sp:
            columns[-1][1] += n
        else:
            columns.append([cx, n])
    return {"filled": len(filled), "hollow_components": len(hollow), "hollow_heads": sum(n for *_, n in hollow),
            "columns": len(columns), "columns_ge3": sum(1 for _, n in columns if n >= 3),
            "columns_ge2": sum(1 for _, n in columns if n >= 2), "crop_box": [int(v) for v in staff.crop_box],
            "lines": [int(v) for v in staff.lines], "spacing": sp}


def census_page(pipe, path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    page = pipe.analyze(img, deskew=True)
    pairs = piano_pairs(page)
    staves = []
    for sysno, u, l, method in pairs:
        for role, i in (("upper", u), ("lower", l)):
            c = head_census(page.binary, page.staves[i])
            c.update({"system": sysno, "staff": i, "role": role, "method": method})
            staves.append(c)
    return {"n_staves": len(page.staves), "n_systems": page.n_systems, "pipeline_braces": [list(b) for b in page.braces],
            "braces_found": [[u, l] for _, u, l, m in pairs], "methods": [m for *_, m in pairs],
            "scale": page.scale, "angle": page.angle, "piano_staves": staves,
            "columns_ge3": sum(c["columns_ge3"] for c in staves), "columns_ge2": sum(c["columns_ge2"] for c in staves),
            "heads": sum(c["filled"] + c["hollow_heads"] for c in staves)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--first", type=int, default=9)
    ap.add_argument("--last", type=int, default=51)
    ap.add_argument("--out", default="output/d37/pick_page.json")
    args = ap.parse_args()
    os.chdir(ROOT)
    pipe = PagePipeline(None)
    pages = {}
    t0 = time.time()
    for n in range(args.first, args.last + 1):
        path = os.path.join(PAGES_DIR, f"p{n:03d}.png")
        if not os.path.exists(path):
            continue
        pages[f"p{n:03d}"] = c = census_page(pipe, path)
        print(f"p{n:03d}: {c['n_systems']} systems, {c['n_staves']} staves, piano staves {[s['staff'] for s in c['piano_staves']]}, "
              f"heads {c['heads']}, columns >= 3 heads {c['columns_ge3']}, >= 2 {c['columns_ge2']} ({time.time() - t0:.0f} s)", flush=True)
    ranking = sorted(pages, key=lambda k: (-pages[k]["columns_ge3"], -pages[k]["columns_ge2"], k))
    pick = ranking[0] if ranking else None
    out = {"rule": __doc__.split("\n\n")[1].strip(), "range": [args.first, args.last], "pick": pick, "ranking": ranking[:10],
           "created": time.strftime("%Y-%m-%d %H:%M"), "pages": pages}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"pick: {pick} (columns >= 3 heads: {pages[pick]['columns_ge3'] if pick else None}); ranking {ranking[:5]} -> {args.out}")


if __name__ == "__main__":
    main()
