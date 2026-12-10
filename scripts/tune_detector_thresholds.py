"""Per-class confidence thresholds for the marking detector, tuned on development pages and scored on the benchmark.

    python -m omr.eval.evaluate_detector --start 40 --n 12 --conf 0.05 --dump dev.json
    python scripts/tune_detector_thresholds.py --dev output/eval_detector_thr/dev_*.json \
        --test output/eval_detector_thr/test_*.json --out assets/detector/class_conf_v1.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.eval.evaluate_detector import iou  # noqa: E402

GRID = [round(0.05 * k, 2) for k in range(1, 20)]


def load_dumps(patterns, ignore=()):
    pages = []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            d = json.load(open(p))
            for pg in d["pages"]:
                pg = dict(pg)
                pg["source"] = os.path.basename(p)
                if ignore:
                    pg["gts"] = [g for g in pg["gts"] if g[0] not in ignore]
                    pg["dets"] = [x for x in pg["dets"] if x[0] not in ignore]
                pages.append(pg)
    return pages


def score(pages, thr, default, iou_thr=0.4):
    """Same matching as omr.eval.evaluate_detector: greedy by confidence, same class, IoU >= iou_thr."""
    per = defaultdict(lambda: [0, 0, 0])
    for pg in pages:
        gts = pg["gts"]
        dets = [d for d in pg["dets"] if d[1] >= thr.get(d[0], default)]
        used = set()
        for d in sorted(dets, key=lambda d: -d[1]):
            best, bi = 0.0, None
            for gi, (c, b) in enumerate(gts):
                if gi in used or c != d[0]:
                    continue
                v = iou(b, d[2])
                if v > best:
                    best, bi = v, gi
            if bi is not None and best >= iou_thr:
                used.add(bi); per[d[0]][0] += 1
            else:
                per[d[0]][1] += 1
        for gi, (c, b) in enumerate(gts):
            if gi not in used:
                per[c][2] += 1
    return per


def prf(v):
    tp, fp, fn = v
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    f = 2 * p * r / max(p + r, 1e-9)
    return p, r, f


def totals(per):
    tp = sum(v[0] for v in per.values()); fp = sum(v[1] for v in per.values()); fn = sum(v[2] for v in per.values())
    return [tp, fp, fn]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", nargs="+", required=True, help="dump files of the development pages")
    ap.add_argument("--test", nargs="*", default=[], help="dump files of the benchmark pages (scored, never tuned on)")
    ap.add_argument("--default", type=float, default=0.3, help="the threshold every class had before")
    ap.add_argument("--min-instances", type=int, default=20, help="classes with fewer development instances keep the default")
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--ignore-classes", default="", help="classes left out of the score (not annotated in the benchmark)")
    ap.add_argument("--out", default="", help="write the tuned table here (JSON)")
    ap.add_argument("--report", default="", help="write the before/after report here (JSON)")
    args = ap.parse_args(argv)

    ignore = {c for c in args.ignore_classes.split(",") if c}
    dev = load_dumps(args.dev, ignore)
    test = load_dumps(args.test, ignore) if args.test else []
    n_dev = defaultdict(int)
    for pg in dev:
        for c, _ in pg["gts"]:
            n_dev[c] += 1
    # classes are independent under same-class matching, so one sweep per class suffices
    base = score(dev, {}, args.default, args.iou)
    table, sweep = {}, {}
    for c, n in sorted(n_dev.items()):
        if n < args.min_instances:
            continue
        rows = []
        for t in GRID:
            per = score([{"gts": [g for g in pg["gts"] if g[0] == c], "dets": [d for d in pg["dets"] if d[0] == c]} for pg in dev],
                        {c: t}, args.default, args.iou)
            p, r, f = prf(per[c])
            rows.append((t, p, r, f, per[c]))
        best_f = max(r[3] for r in rows)
        cands = [r for r in rows if abs(r[3] - best_f) < 1e-9]
        pick = min(cands, key=lambda r: abs(r[0] - args.default))
        sweep[c] = {"n_dev": n, "rows": [{"thr": t, "precision": p, "recall": r, "f1": f, "tp": v[0], "fp": v[1], "fn": v[2]} for t, p, r, f, v in rows],
                    "picked": pick[0], "default_f1": next(r[3] for r in rows if abs(r[0] - args.default) < 1e-9), "picked_f1": pick[3]}
        if abs(pick[0] - args.default) > 1e-9:
            table[c] = pick[0]
    tuned = score(dev, table, args.default, args.iou)
    rep = {"default": args.default, "min_instances": args.min_instances, "dev_pages": len(dev), "test_pages": len(test), "ignore_classes": sorted(ignore),
           "thresholds": table, "sweep": sweep,
           "dev": {"before": totals(base), "after": totals(tuned),
                   "per_class": {c: {"before": base[c], "after": tuned[c]} for c in sorted(set(base) | set(tuned))}}}
    if test:
        tb = score(test, {}, args.default, args.iou)
        ta = score(test, table, args.default, args.iou)
        rep["test"] = {"before": totals(tb), "after": totals(ta),
                       "per_class": {c: {"before": tb[c], "after": ta[c]} for c in sorted(set(tb) | set(ta))},
                       "per_source": {}}
        for src in sorted({pg["source"] for pg in test}):
            sub = [pg for pg in test if pg["source"] == src]
            rep["test"]["per_source"][src] = {"before": totals(score(sub, {}, args.default, args.iou)),
                                              "after": totals(score(sub, table, args.default, args.iou))}

    def line(name, v):
        p, r, f = prf(v)
        print(f"  {name:28s} tp={v[0]:5d} fp={v[1]:4d} fn={v[2]:4d}  P={p*100:.2f}% R={r*100:.2f}% F1={f*100:.2f}%")

    print(f"tuned thresholds ({len(table)} classes moved, {len(sweep)} eligible of {len(n_dev)} seen on {len(dev)} dev pages):")
    for c, t in sorted(table.items()):
        s = sweep[c]
        print(f"  {c:20s} {args.default:.2f} -> {t:.2f}   dev F1 {s['default_f1']*100:.1f} -> {s['picked_f1']*100:.1f}  (n={s['n_dev']})")
    print("development pages:"); line("global threshold", rep["dev"]["before"]); line("per-class table", rep["dev"]["after"])
    if test:
        print("benchmark pages (never tuned on):"); line("global threshold", rep["test"]["before"]); line("per-class table", rep["test"]["after"])
        for src, v in rep["test"]["per_source"].items():
            line(f"  {src} before", v["before"]); line(f"  {src} after", v["after"])
        changed = [c for c in rep["test"]["per_class"] if rep["test"]["per_class"][c]["before"] != rep["test"]["per_class"][c]["after"]]
        for c in changed:
            line(f"    {c} before", rep["test"]["per_class"][c]["before"]); line(f"    {c} after", rep["test"]["per_class"][c]["after"])
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"default": args.default, "thresholds": table, "tuned_on": sorted({pg["source"] for pg in dev}),
                   "min_instances": args.min_instances, "dev_pages": len(dev)}, open(args.out, "w"), indent=1)
        print("wrote", args.out)
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        json.dump(rep, open(args.report, "w"), indent=1)
        print("wrote", args.report)


if __name__ == "__main__":
    main()
