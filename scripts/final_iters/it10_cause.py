"""Iteration 10: per clean P2 page, the skew estimate and the staves whose strip starts right of the staff's true start.

    python scripts/final_iters/it10_cause.py [meta] [n] [out]
"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import cv2  # noqa: E402

from omr.inference.page import PagePipeline  # noqa: E402

meta_path = sys.argv[1] if len(sys.argv) > 1 else "data/corpus_pages/meta.json"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
out = sys.argv[3] if len(sys.argv) > 3 else "output/final_iters/it10/cause_p2.json"
meta = json.load(open(meta_path, encoding="utf-8"))[:n]
base = os.path.dirname(meta_path)
pipe = PagePipeline(None)


def cut_staves(page, gts):
    k = 0
    for s in page.staves:
        g = min(gts, key=lambda g: sum(abs(a - b) for a, b in zip(g["lines"], [y / page.scale for y in s.lines])))
        if sum(abs(a - b) for a, b in zip(g["lines"], [y / page.scale for y in s.lines])) / 5 < 0.5 * g["spacing"]:
            k += int((s.crop_box[0] / page.scale - g["x0"]) / g["spacing"] >= 2.5)
    return k


rows = []
for e in meta:
    img = cv2.imread(os.path.join(base, e["file"]), cv2.IMREAD_GRAYSCALE)
    os.environ["OMR_PAGE_TRACK_EXTENT"] = "0"
    a = pipe.analyze(img, deskew=True)
    b = pipe.analyze(img, deskew=False)
    os.environ["OMR_PAGE_TRACK_EXTENT"] = "1"
    c = pipe.analyze(img, deskew=True)
    os.environ["OMR_PAGE_TRACK_EXTENT"] = "0"
    rows.append({"file": e["file"], "staves": len(e["staves"]), "skew_estimate_deg": round(float(a.angle), 3),
                 "cut_default": cut_staves(a, e["staves"]), "cut_without_rotation": cut_staves(b, e["staves"]),
                 "cut_with_extent_tracking": cut_staves(c, e["staves"])})
res = {"meta": meta_path, "pages": len(rows), "pages_rotated": sum(1 for r in rows if abs(r["skew_estimate_deg"]) > 0.05),
       "skew_estimates": {str(v): sum(1 for r in rows if r["skew_estimate_deg"] == v) for v in sorted({r["skew_estimate_deg"] for r in rows})},
       "cut_staves": {k: sum(r[k] for r in rows) for k in ("cut_default", "cut_without_rotation", "cut_with_extent_tracking")},
       "pages_with_cut_staves": {k: sum(1 for r in rows if r[k]) for k in ("cut_default", "cut_without_rotation", "cut_with_extent_tracking")},
       "rows": rows}
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print({k: v for k, v in res.items() if k != "rows"})
