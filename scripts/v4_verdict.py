"""Verdict for recognizer v4 against v3 on the S1 grace-note error and symbol error rate."""
from __future__ import annotations

import argparse
import json
import os


def cat_error(d, cat):
    c = d["categories"][cat]
    return (c["sub"] + c["del"] + c["ins"]) / max(1, c["total"]), c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", default="output/eval_v3_tie/primus_test.json")
    ap.add_argument("--v4", default="output/eval_v4/primus_test.json")
    ap.add_argument("--max-ser-rise", type=float, default=0.0002, help="0.02 points, as pre-declared")
    ap.add_argument("--out", default="output/eval_v4/verdict.json")
    args = ap.parse_args(argv)
    a, b = json.load(open(args.v3)), json.load(open(args.v4))
    g3, c3 = cat_error(a, "gracenote")
    g4, c4 = cat_error(b, "gracenote")
    t3, _ = cat_error(a, "tie")
    t4, _ = cat_error(b, "tie")
    s3, s4 = a["metrics"]["SER"], b["metrics"]["SER"]
    adopt = (g4 < g3) and (s4 <= s3 + args.max_ser_rise)
    rep = {"rule": "adopt only if S1 grace-note error falls and S1 SER rises by <= 0.02 points (tie thresholds re-tuned on validation first)",
           "v3": {"grace_error": g3, "grace_counts": c3, "tie_error": t3, "SER": s3, "staff_level": a.get("staff_level"), "source": args.v3},
           "v4": {"grace_error": g4, "grace_counts": c4, "tie_error": t4, "SER": s4, "staff_level": b.get("staff_level"), "source": args.v4},
           "grace_error_fell": g4 < g3, "ser_within_rule": s4 <= s3 + args.max_ser_rise, "adopted": bool(adopt)}
    print(f"grace error {g3*100:.1f} -> {g4*100:.1f} %   SER {s3*100:.3f} -> {s4*100:.3f} %   tie error {t3*100:.1f} -> {t4*100:.1f} %   "
          f"staves exact {a.get('staff_level', {}).get('frac_exact', 0)*100:.1f} -> {b.get('staff_level', {}).get('frac_exact', 0)*100:.1f} %")
    print("VERDICT:", "ADOPT v4" if adopt else "KEEP v3 (rule not met)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
