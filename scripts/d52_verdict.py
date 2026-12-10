"""D52 verdict - every bar checked against its time signature, and a bar that fails repaired by its cheapest
explanation. Rule written and committed before the test pages are read.

Why. A bar of 4/4 must hold four quarters' worth of notes, and when it does not, the
system should find what was misread and fix it. omr/music/bar_check.py checks every bar of a part (tuplets at their ratio;
pickups, closing bars, whole-bar and multi-bar rests exempt). On Mendelssohn's violin part, read by the D49 stack, 62 % of
the bars passed (v8, the default reader: 18 %). Set against the typed pages (scripts/bar_check_diag.py), the failing bars
were triplets printed without their "3" (78 of 207), values misread (37 + 4), notes missed (31) or added (10), barlines
missed or added (20), and the music itself (cue staves, a cadenza: 27); v8 also reads 2/4, 3/4 or 6/8 in the middle of a
4/4 or 2/2 page, after which every bar looks wrong.

The change (opt-in until this verdict, OMR_BAR_REPAIR=1; omr/music/bar_repair.py, applied per part in the page pipeline
after the markings, the metre carried from page to page): (1) a time signature read inside a part is dropped when the
bars after it fill the metre already in force more often than its own; (2) a bar exactly k bars long is split where its
notes reach each bar's length; (3) a bar too long takes the fewest groups of three equal values, each starting on a
multiple of its span, that make it fill (tuplet-start-3 ... tuplet-end); (4) otherwise the cheapest set of at most three
written-value changes, scored by the reader's own distribution over values (OMR_READ_ALTS, omr/inference/recognize.py), at
a loss of at most 5 nats; (5) anything else is left as read and reported. Two short bars are never merged (barlines are
read more reliably than values). The threshold 5 and the steps were chosen on the development pages only: Mendelssohn's
typed pages and the spent D49 test pages (Tchaikovsky 52 / 61 / 70), page by page from the metre in force
(assets/benchmarks/violin_metres.json), scripts/bar_repair_eval.py. Development, onsets right (a typed note paired with a
read note, in the same bar at the same beat) without -> with the repair: v8 Mendelssohn 0.517 -> 0.576, v8 Tchaikovsky
0.387 -> 0.544, stack Mendelssohn 0.598 -> 0.910, stack Tchaikovsky 0.494 -> 0.709; no page lower; strict note F1 up on all
four; written values fixed / broken 88 / 26, 9 / 1, 19 / 3, 6 / 4.

The rule. Adopt OMR_BAR_REPAIR=1 as the default only if, on the D52 test pages (Tchaikovsky Op. 35, solo violin part,
pages 55, 59, 66, 73 - two independent T2-V typings adjudicated against the page, frozen by
assets/benchmarks/tchaik35_t2_test2.sha256 before any recognizer read the pages), each read page by page from the metre in
force at its top (violin_metres.json, tchaik35_test2), with BOTH readers - v8 with the default crop, and the violin stack
(v12v, OMR_CROP_TALL, OMR_PAGE_TILT, OMR_PAGE_TRACK_EXTENT, OMR_KEY_SMOOTH, OMR_ACCIDENTAL_CARRY):
  (a) onsets right with the repair at least the share without it + 0.05;
  (b) strict note F1 with the repair at least without it;
  (c) the written values the repair changes: fixed at least twice broken (paired typed notes);
  (d) no test page's onsets right lower than without the repair by more than 0.01;
  (e) guards, v8: P1 clean and P2 clean (80 pages, seed 0; keySignature-CM, tuplet-start-3, tuplet-end ignored in both
      arms) staff-level SER with the repair at most without it + 0.1 points; E1 (16 measures) 48 of 48 parts on time and mean
      onset F1 at least without it - 0.005.
Reported, not judged: the bar check's pass rate before / after, the repairs by kind, the bars left unrepaired.

    python scripts/d52_verdict.py --out output/bar_check/test/verdict.json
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
    ap.add_argument("--dir", default="output/bar_check/test")
    ap.add_argument("--out", default="output/bar_check/test/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {f"{r}_{a}": f"{d}/{r}_{a}.json" for r in ("v8", "stack") for a in ("base", "repair")}
    need.update({f"{g}_{a}": f"{d}/{g}_{a}.json" for g in ("p1", "p2", "e1") for a in ("base", "repair")})
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    cl = {}
    for r in ("v8", "stack"):
        b, n = D[f"{r}_base"], D[f"{r}_repair"]
        ca = {"onsets": [b["all"]["onset_acc"], n["all"]["onset_acc"]]}
        ca["ok"] = n["all"]["onset_acc"] >= b["all"]["onset_acc"] + 0.05
        cb = {"note_f1": [b["all"]["note_f1"], n["all"]["note_f1"]], "ok": n["all"]["note_f1"] >= b["all"]["note_f1"]}
        fx, br = n["all"]["values_fixed_broken"]
        cc = {"values_fixed_broken": [fx, br], "ok": fx >= 2 * br}
        pages = {k: [b["pages"][k]["onset_acc"], n["pages"][k]["onset_acc"]] for k in b["pages"]}
        cd = {"pages": pages, "ok": all((y or 0) >= (x or 0) - 0.01 for x, y in pages.values())}
        cl[f"a_onsets_{r}"], cl[f"b_f1_{r}"], cl[f"c_values_{r}"], cl[f"d_pages_{r}"] = ca, cb, cc, cd
    P = {}
    for g in ("p1", "p2"):
        sb, sn = D[f"{g}_base"]["staff_level"]["SER"], D[f"{g}_repair"]["staff_level"]["SER"]
        P[g] = {"SER": [round(sb, 6), round(sn, 6)], "ok": sn <= sb + 0.001}
    eb, en = D["e1_base"]["symphony"], D["e1_repair"]["symphony"]
    e1 = {"on_time": [en["parts_ending_on_time"], en["parts_gt"]], "onset_f1": [eb["mean_onset_f1"], en["mean_onset_f1"]]}
    e1["ok"] = en["parts_ending_on_time"] == en["parts_gt"] and en["mean_onset_f1"] >= eb["mean_onset_f1"] - 0.005
    cl["e_guards"] = {"P": P, "E1": e1, "ok": all(v["ok"] for v in P.values()) and e1["ok"]}
    adopted = all(c["ok"] for c in cl.values())
    reported = {r: {"bar_check": D[f"{r}_repair"]["bar_check"],
                    "repairs": {k: v.get("counts") for k, v in D[f"{r}_repair"]["repairs"].items()}} for r in ("v8", "stack")}
    out = {"design_iteration": "D52", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": cl, "reported": reported, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in cl.items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    print("VERDICT:", "ADOPT OMR_BAR_REPAIR as the default" if adopted else "KEEP it opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
