"""Review queue: can the recognizer's own confidence tell a human which staves to check?

    python scripts/eval_confidence.py --calibrate output/postproc/v3_primus_val_ties.json \
        --apply output/postproc/v3_primus_test_ties.json --load 0.10 --out output/addons/review_queue_v3.json
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import os


def staff_rows(path):
    d = json.load(open(path))
    rows = []
    for it in d["items"]:
        conf = it.get("conf") or []
        rows.append({"id": it["id"], "min_conf": min(conf) if conf else 0.0,
                     "mean_log_conf": sum(math.log(max(c, 1e-6)) for c in conf) / max(len(conf), 1),
                     "wrong": it["pred"] != it["gt"]})
    return rows


def auc_lower_is_wrong(rows, key):
    pos = [r[key] for r in rows if r["wrong"]]
    neg = sorted(r[key] for r in rows if not r["wrong"])
    if not pos or not neg:
        return None
    s = 0.0
    for p in pos:
        lo, hi = bisect.bisect_left(neg, p), bisect.bisect_right(neg, p)
        s += lo + 0.5 * (hi - lo)
    return 1.0 - s / (len(pos) * len(neg))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", required=True, help="dump of the validation staves (threshold chosen here)")
    ap.add_argument("--apply", required=True, help="dump of the held-out staves (reported)")
    ap.add_argument("--load", type=float, nargs="*", default=[0.05, 0.10, 0.20], help="review loads to calibrate")
    ap.add_argument("--signal", default="min_conf", choices=["min_conf", "mean_log_conf"])
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    val, test = staff_rows(args.calibrate), staff_rows(args.apply)
    rep = {"signal": args.signal, "calibrated_on": args.calibrate, "applied_to": args.apply,
           "validation": {"n": len(val), "wrong": sum(r["wrong"] for r in val)},
           "test": {"n": len(test), "wrong": sum(r["wrong"] for r in test),
                    "auc": {k: auc_lower_is_wrong(test, k) for k in ("min_conf", "mean_log_conf")}},
           "operating_points": []}
    print(f"test: {len(test)} staves, {rep['test']['wrong']} with an error; AUC min_conf {rep['test']['auc']['min_conf']:.3f}, "
          f"mean_log_conf {rep['test']['auc']['mean_log_conf']:.3f}")
    vs = sorted(r[args.signal] for r in val)
    for load in args.load:
        thr = vs[max(0, int(load * len(vs)) - 1)]
        flagged = [r for r in test if r[args.signal] <= thr]
        caught = sum(r["wrong"] for r in flagged)
        op = {"load": load, "threshold": thr, "flagged": len(flagged), "flagged_frac": len(flagged) / max(len(test), 1),
              "caught": caught, "caught_frac": caught / max(rep["test"]["wrong"], 1),
              "precision": caught / max(len(flagged), 1)}
        rep["operating_points"].append(op)
        print(f"  load {load*100:.0f}% (threshold {thr:.3f} from validation): flags {len(flagged)} test staves ({op['flagged_frac']*100:.1f}%), "
              f"catches {caught} of {rep['test']['wrong']} wrong staves ({op['caught_frac']*100:.1f}%), {op['precision']*100:.1f}% of flagged are wrong")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(rep, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
