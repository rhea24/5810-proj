"""Verdict for recognizer v5 against v4: page SER on P1 and P2, with S1 and E1 as guards."""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from omr.eval.metrics import evaluate_sequences  # noqa: E402


def ser_final_aside(path):
    d = json.load(open(path))["items"]
    strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
    return evaluate_sequences([strip(it["pred"]) for it in d], [strip(it["gt"]) for it in d])["SER"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4-p1", default="output/eval_v4/pages_clean.json")
    ap.add_argument("--v4-p2", default="output/eval_v4/corpus_clean.json")
    ap.add_argument("--v5-p1", default="output/eval_v5/pages_clean.json")
    ap.add_argument("--v5-p2", default="output/eval_v5/corpus_clean.json")
    ap.add_argument("--v4-preds", default="output/eval_v5/v4_primus_test_preds.json")
    ap.add_argument("--v5-preds", default="output/eval_v5/primus_test_preds.json")
    ap.add_argument("--v4", default="output/eval_v4/primus_test.json")
    ap.add_argument("--v5", default="output/eval_v5/primus_test.json")
    ap.add_argument("--e1", default="output/addons/symphony_final_versions/v5.json")
    ap.add_argument("--out", default="output/eval_v5/verdict.json")
    args = ap.parse_args(argv)
    J = lambda p: json.load(open(p))
    p1a, p1b = J(args.v4_p1)["staff_level"]["SER"], J(args.v5_p1)["staff_level"]["SER"]
    p2a, p2b = J(args.v4_p2)["staff_level"]["SER"], J(args.v5_p2)["staff_level"]["SER"]
    sa, sb = ser_final_aside(args.v4_preds), ser_final_aside(args.v5_preds)
    e1 = J(args.e1)["symphony"] if os.path.exists(args.e1) else None
    ok_a = p1b <= 0.8 * p1a
    ok_b = p2b <= p2a - 0.003
    ok_c = sb <= sa + 0.0002
    ok_d = e1 is not None and e1["parts_ending_on_time"] == e1["parts_gt"]
    a, b = J(args.v4), J(args.v5)
    cat = lambda d, k: d["categories"][k]["sub"] + d["categories"][k]["del"] + d["categories"][k]["ins"]
    rep = {"rule": "adopt only if P1 clean staff SER falls >= 20 % vs v4, P2 real clean staff SER falls >= 0.3 points, "
                   "S1 SER (final barline set aside) rises <= 0.02 points, and E1 keeps 48 of 48 parts on time (rule 8)",
           "v4": {"P1": p1a, "P2": p2a, "S1_SER_final_barline_set_aside": sa, "S1_SER": a["metrics"]["SER"],
                  "S1_errors": {k: cat(a, k) for k in ("note", "gracenote", "barline", "tie")}},
           "v5": {"P1": p1b, "P2": p2b, "S1_SER_final_barline_set_aside": sb, "S1_SER": b["metrics"]["SER"],
                  "S1_errors": {k: cat(b, k) for k in ("note", "gracenote", "barline", "tie")}, "e1": e1},
           "a_P1_min_effect": ok_a, "b_P2_min_effect": ok_b, "c_S1_guard": ok_c, "d_E1_guard": ok_d,
           "adopted": bool(ok_a and ok_b and ok_c and ok_d)}
    print(f"P1 {100 * p1a:.2f} -> {100 * p1b:.2f} % (need <= {80 * p1a:.2f})   P2 {100 * p2a:.2f} -> {100 * p2b:.2f} % (need <= {100 * p2a - 0.3:.2f})   "
          f"S1 SER (final barline aside) {100 * sa:.3f} -> {100 * sb:.3f} %   E1 {e1['parts_ending_on_time'] if e1 else '?'} of 48")
    print("VERDICT:", "ADOPT v5" if rep["adopted"] else "KEEP v4 (rule not met)")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
