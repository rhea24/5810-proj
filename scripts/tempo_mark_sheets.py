"""Contact sheets of the band above the first staff of every system, for typing the printed tempo marks' truth."""
import argparse
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_pages(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--pages", default="1-40")
    ap.add_argument("--out-dir", default="output/t1/sheets")
    ap.add_argument("--geometry", default="output/t1/systems.json")
    ap.add_argument("--per-sheet", type=int, default=8)
    ap.add_argument("--above", type=float, default=6.0, help="spacings above the first staff")
    args = ap.parse_args()
    from omr.inference.page import PagePipeline
    pp = PagePipeline(None)
    os.makedirs(os.path.join(ROOT, args.out_dir), exist_ok=True)
    bands, geom = [], {}
    for p in parse_pages(args.pages):
        fn = os.path.join(ROOT, "data", "scores", "rach2", "pages", f"p{p:03d}.png")
        img = cv2.imread(fn, cv2.IMREAD_GRAYSCALE)
        res = pp.analyze(img)
        norm = res.image
        systems = {}
        for i, s in enumerate(res.staves):
            systems.setdefault(s.system, []).append(i)
        order = sorted(systems, key=lambda k: min(res.staves[i].top for i in systems[k]))
        geom[f"p{p:03d}"] = []
        for k, sy in enumerate(order):
            first = min(systems[sy], key=lambda i: res.staves[i].top)
            s = res.staves[first]
            sp = s.spacing
            y0, y1 = int(max(0, s.top - args.above * sp)), int(min(norm.shape[0], s.top + 1 * sp))
            geom[f"p{p:03d}"].append({"system": k, "first_staff": first, "top": float(s.top), "spacing": float(sp),
                                      "x0": float(s.x0), "x1": float(s.x1), "band": [y0, y1], "n_staves": len(systems[sy])})
            band = cv2.cvtColor(norm[y0:y1], cv2.COLOR_GRAY2BGR)
            label = np.full((band.shape[0], 150, 3), 255, np.uint8)
            cv2.putText(label, f"p{p:03d} s{k}", (5, band.shape[0] // 2 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 200), 2)
            row = np.hstack([label, band])
            row = np.vstack([row, np.full((4, row.shape[1], 3), (200, 120, 0), np.uint8)])
            bands.append(row)
        print(f"page {p}: {len(order)} systems", flush=True)
    w = max(b.shape[1] for b in bands)
    for i in range(0, len(bands), args.per_sheet):
        chunk = [np.hstack([b, np.full((b.shape[0], w - b.shape[1], 3), 255, np.uint8)]) for b in bands[i:i + args.per_sheet]]
        cv2.imwrite(os.path.join(ROOT, args.out_dir, f"sheet_{i // args.per_sheet:02d}.png"), np.vstack(chunk))
    json.dump(geom, open(os.path.join(ROOT, args.geometry), "w", encoding="utf-8"), indent=1)
    print(f"{len(bands)} bands -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
