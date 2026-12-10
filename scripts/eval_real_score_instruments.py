"""R1 (instruments) - the roster read from the first page of a real engraved orchestral score, no reader involved.

    python scripts/eval_real_score_instruments.py --page 1 --out output/real_score_pages/instruments_before.json
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--truth", default=os.path.join(ROOT, "assets", "benchmarks", "real_score_pages.json"))
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "real_score_pages", "instruments.json"))
    args = ap.parse_args()
    import cv2
    from omr.inference.page import PagePipeline
    from omr.inference.instruments import identify_instruments
    from omr.inference.full import OMRSystem

    truth = json.load(open(args.truth, encoding="utf-8"))
    entry = truth["pages"][str(args.page)]
    want = entry["instruments"]
    fn = os.path.join(ROOT, truth["pages_dir"], truth["file_pattern"].format(page=args.page))
    img = cv2.imread(fn, cv2.IMREAD_GRAYSCALE)
    t0 = time.time()
    page = PagePipeline(None).analyze(img, deskew=True, page_crop=True)
    by_sys = {}
    for i, s in enumerate(page.staves):
        by_sys.setdefault(s.system, []).append(i)
    sy = max(sorted(by_sys), key=lambda k: len(by_sys[k]))
    roster_ids = sorted(by_sys[sy], key=lambda i: page.staves[i].top)
    instruments = identify_instruments(page.image, page.staves, [[i] for i in roster_ids],
                                       first_tokens=[page.staves[i].tokens for i in roster_ids])
    OMRSystem._apply_braces(page, instruments)
    rows = []
    for k, i in enumerate(roster_ids):
        g = instruments[k] if k < len(instruments) else None
        w = want[k] if k < len(want) else None
        ok = (g is not None and w is not None and g.name == w)
        rows.append({"staff": i, "top": int(page.staves[i].top), "truth": w, "found": g.name if g else None,
                     "source": g.source if g else None, "ocr": getattr(g, "text", "") if g else "",
                     "transpose": g.transpose if g else None, "group": g.group if g else None, "ok": ok})
    n_ok = sum(r["ok"] for r in rows)
    out = {"page": args.page, "file": os.path.relpath(fn, ROOT).replace("\\", "/"), "roster_staves": len(roster_ids), "truth_staves": len(want),
           "correct": n_ok, "correct_frac": n_ok / max(1, len(want)), "braces": page.braces, "systems_on_page": len(by_sys),
           "rows": rows, "seconds": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for r in rows:
        print(f"  staff {r['staff']:2d}: truth {str(r['truth']):11s} found {str(r['found']):11s} ({r['source']}, ocr {r['ocr']!r}) {'OK' if r['ok'] else 'WRONG'}")
    print(f"page {args.page}: {n_ok} of {len(want)} instrument names right; roster staves {len(roster_ids)}; braces {page.braces} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
