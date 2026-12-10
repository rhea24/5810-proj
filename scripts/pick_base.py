"""Pick the base reader for recognizer v7: v6 if output/eval_v6/verdict.json says adopted, otherwise v5.

    eval "$(python scripts/pick_base.py --sh)"
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

V6_VERDICT = "output/eval_v6/verdict.json"
PC5, PC6 = "data/page_crops_v5/index.json", "data/page_crops_v6/index.json"
SYNTH = ["data/synth_incipits_v3/index.json", "data/synth_incipits_v4/index.json"]
CHAIN_EXTRA_ALL = {"v5": SYNTH + [PC5, PC5, PC5], "v6": SYNTH + [PC5, PC5, PC6, PC6]}
KEYS = ("BASE", "CK", "TIE", "EVAL", "PREDS", "VAL_TIES", "TEST_TIES", "E1", "EXTRA_ALL", "BASE_REASON")


def base_artifacts(base: str, root: str = ROOT) -> dict:
    args_json = f"runs/crnn_{base}/args.json"
    try:
        extra = list(json.load(open(os.path.join(root, args_json)))["extra_all"])
        src = args_json
    except Exception:
        extra, src = list(CHAIN_EXTRA_ALL[base]), f"scripts/run_{base}_chain.sh ({args_json} unreadable)"
    return {"BASE": base, "CK": f"runs/crnn_{base}/best.pt", "TIE": f"assets/recognizer/tie_rescoring_{base}.json",
            "EVAL": f"output/eval_{base}", "PREDS": f"output/eval_{base}/primus_test_preds.json",
            "VAL_TIES": f"output/postproc/{base}_primus_val_ties.json",
            "TEST_TIES": f"output/postproc/{base}_primus_test_ties.json",
            "E1": f"output/addons/symphony_final_versions/{base}.json",
            "EXTRA_ALL": extra, "EXTRA_ALL_SOURCE": src}


def pick_base(v6_verdict: str = V6_VERDICT, require_ckpt: bool = True, root: str = ROOT) -> dict:
    path = os.path.join(root, v6_verdict)
    reasons = []
    adopted = False
    if os.path.exists(path):
        try:
            adopted = bool(json.load(open(path)).get("adopted", False))
            reasons.append(f"{v6_verdict}: adopted {'true' if adopted else 'false'}")
        except Exception as e:
            reasons.append(f"{v6_verdict} unreadable ({e.__class__.__name__})")
    else:
        reasons.append(f"{v6_verdict} missing")
    base = "v6" if adopted else "v5"
    if base == "v6" and require_ckpt and not os.path.exists(os.path.join(root, "runs/crnn_v6/best.pt")):
        reasons.append("runs/crnn_v6/best.pt missing")
        base = "v5"
    reasons.append(f"-> base {base}")
    out = base_artifacts(base, root)
    out["BASE_REASON"] = "; ".join(reasons)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Print the base reader for recognizer v7 (D30): v6 if output/eval_v6/verdict.json "
                                             "says adopted, else v5, with its checkpoint, tie thresholds, eval dir, dumps and extra-all list.")
    ap.add_argument("--v6-verdict", default=V6_VERDICT)
    ap.add_argument("--no-require-ckpt", action="store_true", help="trust the verdict file even if runs/crnn_v6/best.pt is absent")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sh", action="store_true", help="shell assignments, for eval")
    g.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    b = pick_base(args.v6_verdict, require_ckpt=not args.no_require_ckpt)
    if b["EXTRA_ALL"] != CHAIN_EXTRA_ALL[b["BASE"]]:
        print(f"warning: {b['EXTRA_ALL_SOURCE']} lists {b['EXTRA_ALL']}, not the {b['BASE']} chain's "
              f"{CHAIN_EXTRA_ALL[b['BASE']]}", file=sys.stderr)
    if args.json:
        print(json.dumps(b, indent=1))
    elif args.sh:
        for k in KEYS:
            v = " ".join(f"--extra-all {p}" for p in b[k]) if k == "EXTRA_ALL" else str(b[k])
            print(f"{k}={shlex.quote(v)}")
    else:
        for k in KEYS:
            print(f"{k:11s} {' '.join(b[k]) if isinstance(b[k], list) else b[k]}")


if __name__ == "__main__":
    main()
