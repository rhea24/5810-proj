"""Staff-level success (no error / audible error / tie only / notation only) on archived prediction dumps."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.eval.metrics import staff_level_summary  # noqa: E402

DUMPS = {
    "S1 PRIMUS test · v3 greedy": ("output/postproc/v3_primus_test_ties.json", False),
    "S1 PRIMUS test · v3 + tie rescoring": ("output/postproc/v3_primus_test_ties.json", True),
    "S2 Camera-PrIMuS test · v3 greedy": ("output/postproc/v3_camera_test_ties.json", False),
    "S2 Camera-PrIMuS test · v3 + tie rescoring": ("output/postproc/v3_camera_test_ties.json", True),
    "S3 synthetic incipits · v3 greedy": ("output/postproc/v3_synth_incipits_ties.json", False),
    "S3 synthetic incipits · v3 + tie rescoring": ("output/postproc/v3_synth_incipits_ties.json", True),
    "S4 continuation staves · v3 greedy": ("output/postproc/v3_synth_incipits_cont_ties.json", False),
    "S4 continuation staves · v3 + tie rescoring": ("output/postproc/v3_synth_incipits_cont_ties.json", True),
}


def load_items(path):
    d = json.load(open(path))
    items = d["items"]
    ignore = set(d.get("ignore") or [])
    if ignore:
        for it in items:
            it["pred"] = [t for t in it["pred"] if t not in ignore]
            it["gt"] = [t for t in it["gt"] if t not in ignore]
    return items


def review_catch(items, preds, threshold):
    from omr.eval.metrics import error_kinds, AUDIBLE_KINDS
    out = {"threshold": threshold, "flagged": 0, "wrong": 0, "wrong_caught": 0, "audible": 0, "audible_caught": 0,
           "inaudible": 0, "inaudible_caught": 0}
    for it, p in zip(items, preds):
        conf = it.get("conf") or []
        flagged = bool(conf) and min(conf) < threshold
        out["flagged"] += flagged
        if p == it["gt"]:
            continue
        out["wrong"] += 1
        out["wrong_caught"] += flagged
        aud = bool(error_kinds(p, it["gt"]) & set(AUDIBLE_KINDS))
        out["audible" if aud else "inaudible"] += 1
        out[("audible" if aud else "inaudible") + "_caught"] += flagged
    n = len(items)
    out["flagged_frac"] = out["flagged"] / max(n, 1)
    out["wrong_caught_frac"] = out["wrong_caught"] / max(out["wrong"], 1)
    out["audible_caught_frac"] = out["audible_caught"] / max(out["audible"], 1)
    out["inaudible_caught_frac"] = out["inaudible_caught"] / max(out["inaudible"], 1)
    out["precision_audible"] = out["audible_caught"] / max(out["flagged"], 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/postproc/staff_level.json")
    ap.add_argument("--tie-params", default="assets/recognizer/tie_rescoring_v3.json")
    ap.add_argument("--review", default="output/addons/review_queue_v3.json",
                    help="review-queue artifact; its 10 %% load threshold is applied to the S1 rows")
    args = ap.parse_args(argv)
    from omr.inference.postprocess import load_tie_params, rescore_ties
    params = load_tie_params(args.tie_params)
    thr = None
    if os.path.exists(args.review):
        ops = json.load(open(args.review)).get("operating_points", [])
        thr = next((o["threshold"] for o in ops if abs(o["load"] - 0.1) < 1e-9), None)
    rows = {}
    for label, (path, tie) in DUMPS.items():
        if not os.path.exists(path):
            print("missing", path)
            continue
        items = load_items(path)
        preds = [rescore_ties(it["pred"], it["conf"], it["tie_gap"], **params) if tie else it["pred"] for it in items]
        s = staff_level_summary(preds, [it["gt"] for it in items])
        s["source"] = path
        s["tie_rescoring"] = bool(tie)
        if thr is not None and label.startswith("S1"):
            s["review_queue"] = review_catch(items, preds, thr)
        rows[label] = s
        print(f"{label}: n={s['n']} exact {s['frac_exact']*100:.1f}%  audible {s['frac_audible']*100:.1f}%  "
              f"tie only {s['frac_tie_only']*100:.1f}%  notation only {s['frac_notation_only']*100:.1f}%"
              + (f"  | review 10% load: catches {s['review_queue']['audible_caught_frac']*100:.1f}% of audible, "
                 f"{s['review_queue']['inaudible_caught_frac']*100:.1f}% of inaudible" if "review_queue" in s else ""))
    archived = {}
    for p in sorted(glob.glob("output/postproc/v*_test.json")):
        d = json.load(open(p))
        if "staff_level" in d:
            archived[os.path.basename(p)] = {"staff_level": d["staff_level"], "SER": d["metrics"]["SER"], "SeqER": d["metrics"]["SeqER"]}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"tie_params": params, "review_threshold": thr, "rows": rows, "archived": archived}, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
