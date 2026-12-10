"""D37: the C2 typing crops and page geometry of the concerto's piano staves (CPU, no recognizer).

    python scripts/d37_c2_crops.py --pages 1 5 --out-dir output/d37/c2_crops --geometry output/d37/c2_geometry.json
    python scripts/d37_c2_crops.py --pages 1 --bars-per-crop 1 --guides
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from omr.data.synth import CLEF_BOTTOM, STEPS  # noqa: E402
from omr.inference.page import PagePipeline  # noqa: E402
from d37_pick_page import PAGES_DIR, piano_pairs  # noqa: E402


def draw_guides(big, staves_clefs, ya, xa, z, steps=8):
    margin = int(22 * z) if len(staves_clefs) > 1 else int(14 * z)
    out = np.full((big.shape[0], big.shape[1] + margin, 3), 255, np.uint8)
    out[:, margin:] = big
    for staff, clef in staves_clefs:
        sp = float(staff.spacing)
        bottom = CLEF_BOTTOM[clef]
        for k in range(-steps, 8 + steps + 1):
            y = (staff.lines[-1] - k * sp / 2.0 - ya) * z
            if y < 0 or y >= out.shape[0]:
                continue
            d = bottom + k
            name = f"{STEPS[d % 7]}{d // 7}"
            on_line = 0 <= k <= 8 and k % 2 == 0
            colour = (200, 200, 200) if on_line else (235, 200, 160)
            if not on_line:
                for x in range(margin, out.shape[1], int(6 * z)):
                    cv2.line(out, (x, int(y)), (min(out.shape[1] - 1, x + int(2 * z)), int(y)), colour, 1)
            fs = 0.38 * z / 3 * 2 if len(staves_clefs) > 1 else 0.11 * z
            cv2.putText(out, name, (2, int(y) + 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 120, 0) if k % 2 == 0 else (160, 60, 0), 1)
    return out


def pair_barlines(binary, upper, lower):
    y0, y1 = int(upper.lines[0]), int(lower.lines[-1])
    x0, x1 = int(min(upper.x0, lower.x0)), int(max(upper.x1, lower.x1))
    band = cv2.dilate(binary[y0:y1 + 1, x0:x1 + 1], np.ones((1, 3), np.uint8)) > 0
    frac = band.mean(axis=0)
    cols = np.where(frac >= 0.9)[0]
    runs = []
    for c in cols:
        if runs and c - runs[-1][1] <= 2:
            runs[-1][1] = c
        else:
            runs.append([c, c])
    return [int(x0 + a) for a, b in runs]


def staff_geometry(staff, bar_edges):
    return {"lines": [int(v) for v in staff.lines], "spacing": float(staff.spacing), "x_range": [int(staff.x0), int(staff.x1)],
            "crop_box": [int(v) for v in staff.crop_box],
            "bars": [{"x0": int(a), "x1": int(b)} for a, b in zip(bar_edges, bar_edges[1:])]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pages", type=int, nargs="+", required=True)
    ap.add_argument("--out-dir", default="output/d37/c2_crops")
    ap.add_argument("--geometry", default="output/d37/c2_geometry.json")
    ap.add_argument("--bars-per-crop", type=int, default=2)
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--margin-sp", type=float, default=7.0, help="rows kept above the upper and below the lower staff, in spacings")
    ap.add_argument("--guides", action="store_true", help="also write *_guided.png with every line and space ruled and named")
    ap.add_argument("--per-staff", action="store_true",
                    help="also write one guided image per staff and bar (*_upper_guided.png / *_lower_guided.png) at --staff-zoom, "
                         "8 spacings beyond the staff: the typist's close reading")
    ap.add_argument("--staff-zoom", type=float, default=4.0)
    ap.add_argument("--pipeline-braces", action="store_true",
                    help="name the piano pair by the page pipeline's own brace detector (D38): per system the braced pair with the "
                         "most staves below it, else the census rule (the census picked page 47's flute / clarinet, D43)")
    args = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(args.out_dir, exist_ok=True)
    geo = json.load(open(args.geometry, encoding="utf-8")) if os.path.exists(args.geometry) else {}
    pipe = PagePipeline(None)
    for n in args.pages:
        key = f"p{n:03d}"
        img = cv2.imread(os.path.join(PAGES_DIR, key + ".png"), cv2.IMREAD_GRAYSCALE)
        page = pipe.analyze(img, deskew=True)
        entry = {"file": key + ".png", "scale": page.scale, "angle": page.angle, "n_staves": len(page.staves), "systems": []}
        pairs = piano_pairs(page)
        if args.pipeline_braces:
            by_sys = {}
            for u, l in page.braces:
                by_sys.setdefault(page.staves[u].system, []).append((u, l))
            fixed = []
            for sysno, u, l, method in pairs:
                cands = by_sys.get(sysno, [])
                if cands:
                    below = lambda p: sum(1 for s in page.staves if s.system == sysno and s.top > page.staves[p[1]].top)
                    bu, bl = max(cands, key=below)
                    if (bu, bl) != (u, l):
                        u, l, method = bu, bl, "the pipeline's brace (D38) with the most staves below"
                fixed.append((sysno, u, l, method))
            pairs = fixed
        for sysno, u, l, method in pairs:
            up, lo = page.staves[u], page.staves[l]
            edges = pair_barlines(page.binary, up, lo)
            merged = []
            for e in edges:
                if merged and e - merged[-1] < 2 * up.spacing:
                    merged[-1] = e
                else:
                    merged.append(e)
            edges = merged
            left = int(min(up.x0, lo.x0))
            if not edges or edges[0] > left + 2 * up.spacing:
                edges = [left] + edges
            entry["systems"].append({"system": sysno, "upper_staff": u, "lower_staff": l, "method": method,
                                     "barline_x": edges, "n_bars": max(0, len(edges) - 1),
                                     "upper": staff_geometry(up, edges), "lower": staff_geometry(lo, edges)})
            sp = float(up.spacing)
            ya = max(0, int(up.lines[0] - args.margin_sp * sp))
            yb = min(page.image.shape[0] - 1, int(lo.lines[-1] + args.margin_sp * sp))
            n_bars = len(edges) - 1
            for b0 in range(0, n_bars, args.bars_per_crop):
                b1 = min(n_bars, b0 + args.bars_per_crop)
                xa = max(0, int(edges[b0] - 1.5 * sp))
                xb = min(page.image.shape[1] - 1, int(edges[b1] + 1.5 * sp))
                crop = page.image[ya:yb + 1, xa:xb + 1]
                z = args.zoom
                big = cv2.resize(crop, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
                big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
                strip = np.full((int(14 * z), big.shape[1], 3), 255, np.uint8)
                for k in range(b0, b1 + 1):
                    x = int((edges[k] - xa) * z)
                    cv2.line(strip, (x, 0), (x, strip.shape[0] - 1), (0, 0, 255), 2)
                    if k < b1:
                        cv2.putText(strip, f"bar {k + 1}", (x + 6, int(10 * z)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
                out = np.vstack([strip, big])
                fn = os.path.join(args.out_dir, f"{key}_s{sysno}_b{b0 + 1}-{b1}.png")
                cv2.imwrite(fn, out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if args.guides:
                    guided = draw_guides(big, [(up, ("G", 2)), (lo, ("F", 4))], ya, xa, z)
                    pad = np.full((strip.shape[0], guided.shape[1] - strip.shape[1], 3), 255, np.uint8)
                    cv2.imwrite(fn.replace(".png", "_guided.png"), np.vstack([np.hstack([pad, strip]), guided]), [cv2.IMWRITE_PNG_COMPRESSION, 3])
                if args.per_staff:
                    zs = args.staff_zoom
                    for role, st, clef in (("upper", up, ("G", 2)), ("lower", lo, ("F", 4))):
                        sa = max(0, int(st.lines[0] - 8.5 * sp))
                        sb = min(page.image.shape[0] - 1, int(st.lines[-1] + 8.5 * sp))
                        sc = cv2.resize(page.image[sa:sb + 1, xa:xb + 1], None, fx=zs, fy=zs, interpolation=cv2.INTER_CUBIC)
                        sc = draw_guides(cv2.cvtColor(sc, cv2.COLOR_GRAY2BGR), [(st, clef)], sa, xa, zs, steps=16)
                        cv2.imwrite(fn.replace(".png", f"_{role}_guided.png"), sc, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                print(f"{fn}: page x {xa}-{xb}, y {ya}-{yb}, {big.shape[1]}x{big.shape[0]} px at {z}x")
            print(f"{key} system {sysno}: piano staves {u}/{l} ({method}); barlines at x = {edges} ({n_bars} bars)")
        geo[key] = entry
    with open(args.geometry, "w", encoding="utf-8") as f:
        json.dump(geo, f, indent=1)
    print("geometry ->", args.geometry)


if __name__ == "__main__":
    main()
