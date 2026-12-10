"""Tune the tie rescoring thresholds on PRIMUS validation staves, from the recognizer's dumped posteriors.

    python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v3/best.pt --split val --dump-tie-scores val.json
    python scripts/tune_tie_rescoring.py --tune val.json --apply test.json camera.json ... --out assets/recognizer/tie_rescoring_v3.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.eval.metrics import evaluate_sequences, per_category_errors  # noqa: E402
from omr.inference.postprocess import rescore_ties  # noqa: E402

GRID_INS = [None, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
GRID_DEL = [None, 0.3, 0.5, 0.7, 0.9]


def affected(it) -> bool:
    if "tie" in it["pred"] or "tie" in it["gt"]:
        return True
    p = it["pred"]
    for i, t in enumerate(p[:-1]):
        if not t.startswith("note-"):
            continue
        j = i + 2 if p[i + 1] == "barline" and i + 2 < len(p) else i + 1
        if p[j].startswith("note-") and p[j].split("_", 1)[0] == t.split("_", 1)[0] and max(it["tie_gap"][i + 1: j + 1], default=0) >= min(x for x in GRID_INS if x):
            return True
    return False


def apply(items, params, ignore):
    preds, gts = [], []
    for it in items:
        p = rescore_ties(it["pred"], it["conf"], it["tie_gap"], **params)
        preds.append([t for t in p if t not in ignore])
        gts.append([t for t in it["gt"] if t not in ignore])
    return preds, gts


def tie_errors(preds, gts):
    c = per_category_errors(preds, gts).get("tie", {"total": 0, "sub": 0, "del": 0, "ins": 0})
    return c["sub"] + c["del"] + c["ins"], c


def summarize(items, params, ignore):
    preds, gts = apply(items, params, ignore)
    m = evaluate_sequences(preds, gts)
    e, c = tie_errors(preds, gts)
    return {"SER": m["SER"], "NLA": m["NLA"], "tie_errors": e, "tie_total": c["total"], "tie": c, "n": len(gts)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True, help="tie-score dump of the validation staves")
    ap.add_argument("--apply", nargs="*", default=[], help="tie-score dumps of the held-out benchmarks")
    ap.add_argument("--out", default="", help="write the chosen thresholds here (JSON)")
    ap.add_argument("--report", default="")
    args = ap.parse_args(argv)
    d = json.load(open(args.tune))
    ignore = set(d.get("ignore", []))
    items = d["items"]
    none = {"t_ins": None, "t_del": None, "t_del_same": None}
    base = summarize(items, none, ignore)
    print(f"validation ({args.tune}, n={base['n']}): SER {base['SER']*100:.3f}%  tie errors {base['tie_errors']} of {base['tie_total']}")
    sub = [it for it in items if affected(it)]
    sub_base = summarize(sub, none, ignore)
    print(f"  staves the rules can touch: {len(sub)} (tie errors there {sub_base['tie_errors']}, SER {sub_base['SER']*100:.3f}%)")
    rows = []
    for t_ins, t_del, t_del_same in itertools.product(GRID_INS, GRID_DEL, GRID_DEL):
        params = {"t_ins": t_ins, "t_del": t_del, "t_del_same": t_del_same}
        s = summarize(sub, params, ignore)
        rows.append((s["tie_errors"], s["SER"], params, s))
    ok = [r for r in rows if r[1] <= sub_base["SER"] + 1e-12]
    best = min(ok, key=lambda r: (r[0], r[1]))
    full = summarize(items, best[2], ignore)
    print(f"chosen {best[2]}: validation tie errors {base['tie_errors']} -> {full['tie_errors']}  SER {base['SER']*100:.3f} -> {full['SER']*100:.3f}%")
    best = (full["tie_errors"], full["SER"], best[2], full)
    print("  top 8 settings:")
    for e, ser, params, s in sorted(ok, key=lambda r: (r[0], r[1]))[:8]:
        print(f"    {params}  tie {e:4d}  SER {ser*100:.3f}%  (ins {s['tie']['ins']} del {s['tie']['del']})")
    rep = {"tune": args.tune, "validation_before": base, "validation_after": best[3], "params": best[2], "applied": {}}
    for path in args.apply:
        dd = json.load(open(path))
        ign = set(dd.get("ignore", []))
        b = summarize(dd["items"], none, ign)
        a = summarize(dd["items"], best[2], ign)
        rep["applied"][os.path.basename(path)] = {"before": b, "after": a}
        print(f"{os.path.basename(path):36s} n={b['n']:5d}  SER {b['SER']*100:.3f} -> {a['SER']*100:.3f}%  NLA {b['NLA']*100:.2f} -> {a['NLA']*100:.2f}%  "
              f"tie errors {b['tie_errors']:4d} -> {a['tie_errors']:4d} of {b['tie_total']} (ins {b['tie']['ins']}->{a['tie']['ins']}, del {b['tie']['del']}->{a['tie']['del']})")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"params": best[2], "tuned_on": args.tune, "validation_tie_errors": [base["tie_errors"], best[0]]}, open(args.out, "w"), indent=1)
        print("wrote", args.out)
    if args.report:
        os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
        json.dump(rep, open(args.report, "w"), indent=1)
        print("wrote", args.report)


if __name__ == "__main__":
    main()
