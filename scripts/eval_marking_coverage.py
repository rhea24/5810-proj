"""Coverage of the association layer: how many markings on the synthetic pages reach the token stream (a count only).

    python scripts/eval_marking_coverage.py --ckpt runs/crnn_v3/best.pt --n 40 --out output/addons/marking_coverage_clean.json
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

GROUPS = {
    "dynamic words": (lambda c: c.startswith("dyn_"), lambda t: t.startswith("dynamic-")),
    "hairpins": (lambda c: c.endswith("Hairpin"), lambda t: t in ("cresc-start", "dim-start")),
    "articulations": (lambda c: c in ("staccato", "tenuto", "staccatissimo", "marcato", "accent"), lambda t: t.startswith("artic-")),
    "slurs": (lambda c: c == "slur", lambda t: t == "slur-start"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/synth_pages_test/meta.json")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--ckpt", default="runs/crnn_v3/best.pt")
    ap.add_argument("--detector", default="runs/detect/runs/yolo_dyn_v2/weights/best.pt")
    ap.add_argument("--photo", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="output/addons/marking_coverage.json")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    from omr.eval.evaluate_pages import _photo
    from omr.inference.full import OMRSystem

    meta = json.load(open(args.meta))[: args.n]
    system = OMRSystem(args.ckpt, args.detector)
    rng = random.Random(args.seed)
    totals = {g: Counter() for g in GROUPS}
    seen_tokens: Counter = Counter()
    pairs = Counter()
    rows = []
    t0 = time.time()
    for pg in meta:
        img = cv2.imread(os.path.join(os.path.dirname(args.meta), pg["file"]), cv2.IMREAD_GRAYSCALE)
        if args.photo > 0:
            img = _photo(img, args.photo, rng)
        tr = system.transcribe([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)], use_markings=True, detect_tempo_marks=False)
        toks = [t for s in tr.pages[0].staves for t in s.tokens]
        for t in toks:
            if t.startswith(("dynamic-", "cresc-", "dim-", "artic-", "slur-", "tuplet-", "ottava-", "pedal-")):
                seen_tokens[t.split("-")[0]] += 1
        pairs["cresc-start"] += toks.count("cresc-start"); pairs["cresc-end"] += toks.count("cresc-end")
        pairs["dim-start"] += toks.count("dim-start"); pairs["dim-end"] += toks.count("dim-end")
        pairs["slur-start"] += toks.count("slur-start"); pairs["slur-end"] += toks.count("slur-end")
        row = {"file": pg["file"], "staves_found": len(tr.pages[0].staves), "staves_gt": len(pg["staves"])}
        for g, (is_gt, is_tok) in GROUPS.items():
            gt = sum(1 for b in pg["boxes"] if is_gt(b["cls"]))
            out = sum(1 for t in toks if is_tok(t))
            totals[g]["gt"] += gt; totals[g]["out"] += out
            totals[g]["covered"] += min(gt, out); totals[g]["extra"] += max(out - gt, 0)
            row[g] = {"gt": gt, "out": out}
        rows.append(row)
        print(pg["file"], {g: (row[g]["gt"], row[g]["out"]) for g in GROUPS}, flush=True)
    summary = {g: {**c, "coverage": c["covered"] / max(1, c["gt"]), "extras": c["extra"] / max(1, c["gt"])} for g, c in totals.items()}
    res = {"meta": args.meta, "n": len(rows), "ckpt": args.ckpt, "detector": args.detector, "photo": args.photo, "seed": args.seed,
           "seconds": round(time.time() - t0, 1), "groups": summary, "pairs": dict(pairs), "token_kinds": dict(seen_tokens), "pages": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    for g, s in summary.items():
        print(f"{g:14s} truth {s['gt']:5d} inserted {s['out']:5d} coverage {100 * s['coverage']:.1f} % extras {100 * s['extras']:.1f} %")
    print("pairs", dict(pairs), "| token kinds", dict(seen_tokens))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
