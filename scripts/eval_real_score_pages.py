"""R1 - page analysis on pages of a real engraved orchestral score (no reader involved, CPU only).

    python scripts/eval_real_score_pages.py --out output/real_score_pages/rach2_before.json
    python scripts/eval_real_score_pages.py --truth assets/benchmarks/real_score_pages.json --pages 1-8
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_pages(spec, available):
    if not spec:
        return list(available)
    want = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            want.update(range(int(a), int(b) + 1))
        elif part:
            want.add(int(part))
    return [p for p in available if p in want]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--truth", default=os.path.join(ROOT, "assets", "benchmarks", "real_score_pages.json"))
    ap.add_argument("--pages", default="", help="page numbers / ranges to evaluate (default: every labelled page)")
    ap.add_argument("--out", default=os.path.join(ROOT, "output", "real_score_pages", "rach2.json"))
    ap.add_argument("--no-deskew", action="store_true")
    args = ap.parse_args()
    import cv2
    from omr.inference.page import PagePipeline

    truth = json.load(open(args.truth, encoding="utf-8"))
    pages_dir = os.path.join(ROOT, truth["pages_dir"])
    labelled = {int(k): v for k, v in truth["pages"].items()}
    pages = parse_pages(args.pages, sorted(labelled))
    pp = PagePipeline(None)
    rows = []
    t0 = time.time()
    for p in pages:
        fn = os.path.join(pages_dir, truth["file_pattern"].format(page=p))
        img = cv2.imread(fn, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"page {p}: missing image {fn}", file=sys.stderr)
            continue
        res = pp.analyze(img, deskew=not args.no_deskew, page_crop=True)
        by_sys = {}
        for s in res.staves:
            by_sys.setdefault(s.system, 0)
            by_sys[s.system] += 1
        found = [by_sys[k] for k in sorted(by_sys)]
        want = list(labelled[p]["systems"])
        row = {"page": p, "file": os.path.relpath(fn, ROOT).replace("\\", "/"), "truth_systems": want, "found_systems": found,
               "truth_staves": sum(want), "found_staves": sum(found),
               "systems_exact": len(found) == len(want), "staves_exact": sum(found) == sum(want), "layout_exact": found == want,
               "angle": float(getattr(res, "angle", 0.0) or 0.0)}
        rows.append(row)
        print(f"page {p:3d}: truth {want} found {found}  {'OK' if row['layout_exact'] else 'DIFF'}")
    n = len(rows)
    summary = {"truth": os.path.relpath(args.truth, ROOT).replace("\\", "/"), "n_pages": n,
               "systems_exact": sum(r["systems_exact"] for r in rows), "staves_exact": sum(r["staves_exact"] for r in rows),
               "layout_exact": sum(r["layout_exact"] for r in rows),
               "systems_exact_frac": (sum(r["systems_exact"] for r in rows) / n) if n else None,
               "layout_exact_frac": (sum(r["layout_exact"] for r in rows) / n) if n else None,
               "spurious_staves": sum(max(0, r["found_staves"] - r["truth_staves"]) for r in rows),
               "missing_staves": sum(max(0, r["truth_staves"] - r["found_staves"]) for r in rows),
               "seconds": round(time.time() - t0, 1), "pages": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"{n} pages: systems exact {summary['systems_exact']}, layout exact {summary['layout_exact']}, "
          f"spurious staves {summary['spurious_staves']}, missing {summary['missing_staves']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
