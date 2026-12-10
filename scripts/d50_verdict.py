"""D50 verdict - a part's staves found whole: staves the analysis missed and staff ends cut short. Rule written and committed
before the test pages are read (they are read once, in the same run as D49).

Why. The T2-V typists found that the page analysis loses music on single-staff parts: on Mendelssohn's page 13 two of
eleven staves were never found and three staves stopped 200-400 px before their last barline; on Tchaikovsky Op. 35's
pages a staff's detected extent cut off the first or the last bar of most systems. The reader never sees those bars. A
staff's extent is the longest ink run of one of its line rows, and on a scan whose lines drift a row or two that run
stops early; the two missed staves are recovered by OMR_PAGE_TILT (D46's band re-read on a thickened copy).

The change (opt-in). OMR_PAGE_TRACK_EXTENT=1 (omr/inference/page.py track_extents): each staff's ends followed outward
along its five lines (three inked, each line re-centred on its ink within 2 rows at every step, gaps up to 1.5 spacings),
with OMR_PAGE_TILT=1. Development (Mendelssohn 13, Tchaikovsky 51 / 69 / 71): the cut staves reach their barlines.

The rule. Adopt OMR_PAGE_TILT=1 with OMR_PAGE_TRACK_EXTENT=1 for single-staff parts (the --part layout) only if, on the
D49 test pages (Tchaikovsky Op. 35, 52 / 61 / 70, frozen truth), with reader v8:
  (a) note recall (typed notes paired with a read note) at least the default analysis's + 0.03, and strict note F1 at
      least the default's + 0.02;
  (b) no test page's strict note F1 lower than with the default analysis;
  (c) guards, analysis only: P1 and P2 (80 pages, seed 0) clean and photo 0.8 staff recall and precision at least the
      default's; R1 (the concerto's pages 1-8) layout exact 8 of 8.

    python scripts/d50_verdict.py --out output/violin_eval/d50_verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/violin_eval")
    ap.add_argument("--out", default="output/violin_eval/d50_verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"base": f"{d}/test_v8.json", "new": f"{d}/test_v8_d50.json", "r1": f"{d}/r1_d50.json"}
    for k in ("p1", "p2"):
        for ph in ("clean", "photo"):
            need[f"{k}_{ph}_base"] = f"{d}/d50_{k}_{ph}_base.json"
            need[f"{k}_{ph}_new"] = f"{d}/d50_{k}_{ph}_switches.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    ba, na = D["base"]["all"], D["new"]["all"]
    ca = {"recall": [ba["recall"], na["recall"]], "note_f1": [ba["note_f1"], na["note_f1"]]}
    ca["ok"] = (na["recall"] or 0) >= (ba["recall"] or 0) + 0.03 and na["note_f1"] >= ba["note_f1"] + 0.02
    pages = {k: [D["base"]["pages"][k]["note_f1"], D["new"]["pages"][k]["note_f1"]] for k in D["base"]["pages"]}
    cb = {"pages": pages, "ok": all(v[1] >= v[0] for v in pages.values())}
    P = {}
    for k in ("p1", "p2"):
        for ph in ("clean", "photo"):
            b, n = D[f"{k}_{ph}_base"], D[f"{k}_{ph}_new"]
            P[f"{k}_{ph}"] = {"recall": [b["staff_recall"], n["staff_recall"]], "precision": [b["staff_precision"], n["staff_precision"]],
                              "ok": n["staff_recall"] >= b["staff_recall"] and n["staff_precision"] >= b["staff_precision"]}
    cc = {"P": P, "R1_layout_exact": D["r1"]["layout_exact"]}
    cc["ok"] = all(v["ok"] for v in P.values()) and D["r1"]["layout_exact"] == 8
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D50", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_recall_f1": ca, "b_every_page": cb, "c_guards": cc}, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in out["clauses"].items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    print("VERDICT:", "ADOPT OMR_PAGE_TILT + OMR_PAGE_TRACK_EXTENT for single-staff parts" if adopted else "KEEP them opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
