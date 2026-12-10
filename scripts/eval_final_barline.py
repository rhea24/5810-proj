"""How much of the S1 error is the staff's final barline, and how much of that is the label's fault?

    python scripts/eval_final_barline.py --split test --out output/final_barline/test.json
"""
import argparse
import json
import os
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.eval.metrics import evaluate_sequences, per_category_errors  # noqa: E402
from omr.inference.final_barline import final_barline_drawn  # noqa: E402
from omr.inference.postprocess import load_tie_params, rescore_ties  # noqa: E402

VERSIONS = {
    "test": [("v1", "output/postproc/v1_primus_test_preds.json", None),
             ("v2", "output/postproc/v2_primus_test_preds.json", None),
             ("v3 (iteration 1)", "output/postproc/v3_primus_test_preds.json", None),
             ("v3 + tie rescoring", "output/postproc/v3_primus_test_ties.json", "assets/recognizer/tie_rescoring_v3.json"),
             ("v4 + tie rescoring (iteration 2)", "output/postproc/v4_primus_test_ties.json", "assets/recognizer/tie_rescoring_v4.json")],
    "val": [("v3 (iteration 1)", "output/postproc/v3_primus_val_preds.json", None),
            ("v4 + tie rescoring (iteration 2)", "output/postproc/v4_primus_val_ties.json", "assets/recognizer/tie_rescoring_v4.json")],
}


def strip_final(seq):
    return list(seq[:-1]) if seq and seq[-1] == "barline" else list(seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=sorted(VERSIONS))
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    idx = {e["id"]: e for e in json.load(open("data/primus_index.json"))}
    drawn, t0 = {}, time.time()
    res = {"split": args.split, "versions": []}
    for name, path, tie_json in VERSIONS[args.split]:
        d = json.load(open(path))["items"]
        tp = load_tie_params(tie_json) if tie_json else None
        preds, gts = [], []
        for it in d:
            p = it["pred"]
            if tp and "conf" in it and "tie_gap" in it:
                p = rescore_ties(p, it["conf"], it["tie_gap"], **tp)
            preds.append(p)
            gts.append(it["gt"])
            if it["id"] not in drawn:
                drawn[it["id"]] = final_barline_drawn(cv2.imread(os.path.join("data", idx[it["id"]]["image"]), cv2.IMREAD_GRAYSCALE))
        m = evaluate_sequences(preds, gts)
        m2 = evaluate_sequences([strip_final(p) for p in preds], [strip_final(g) for g in gts])
        cats = per_category_errors(preds, gts)
        split = {"label_noise": 0, "reading_error": 0, "unknown": 0}
        for it, p, g in zip(d, preds, gts):
            pf, gf = bool(p) and p[-1] == "barline", bool(g) and g[-1] == "barline"
            if pf == gf:
                continue
            dr = drawn[it["id"]]
            split["unknown" if dr is None else ("label_noise" if dr == pf else "reading_error")] += 1
        row = {"version": name, "n": len(gts), "SER": m["SER"], "SER_final_barline_set_aside": m2["SER"],
               "SeqER": m["SeqER"], "SeqER_final_barline_set_aside": m2["SeqER"],
               "barline_errors": cats["barline"]["sub"] + cats["barline"]["del"] + cats["barline"]["ins"],
               "final_barline_disagreements": split}
        res["versions"].append(row)
        print(json.dumps(row))
    res["seconds"] = round(time.time() - t0, 1)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
