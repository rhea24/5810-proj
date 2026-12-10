"""D52b verdict - the bar repair with its explanations weighed on one cost, for part sheets. Rule written and committed
before the test pages are typed or read.

Why. D52 (kept opt-in, output/bar_check/test/verdict.json) tried its explanations in a fixed order - triplets, then
written values. After its verdict, by step: the triplets carried the violin parts' timing and cost E1 (onset F1 0.9215 ->
0.9027, a part late), the value step carried E1 (0.9509) and fixed as many violin values as it broke. Two causes were
found: the order (each step is right on one kind of page), and the value step's guesses - a bar short by an eighth can be
filled by lengthening any of several notes, and the cheapest is often not the misread one. E1's late part has a third
cause, outside the repair: the multi-part bar synchroniser (omr/music/sync.py) sums a bar at face value, so a bar the
repair has marked as triplets still looks long to it and is trimmed; a part sheet never meets the synchroniser.

The change (omr/music/bar_repair.py, OMR_BAR_REPAIR=1; the defaults now): time signatures the bars contradict dropped
(D52); then triplet groups and written-value changes weighed on one cost - a group costs 1 nat, a value change the
reader's own loss - the cheapest set that makes the bar fill taken (at most 5 nats and 3 changes of values); a value change
is kept only when every repair without it costs more than 2 nats extra, else the bar keeps a repair without value changes
(or none); no barline split. Chosen on the development pages only - Mendelssohn's typed pages and the spent D49 and D52 test
pages, six sets, v8 and the violin stack (scripts/d52b_dev_grid*.sh, scripts/d52b_grid_table.py): onsets right base ->
D52b 0.517 -> 0.580, 0.387 -> 0.546, 0.541 -> 0.684 (v8), 0.598 -> 0.889, 0.494 -> 0.699, 0.553 -> 0.699 (the stack);
values fixed / broken 115 / 33 over the six sets, every set at least 2:1; strict note F1 down in one set by one note
(-0.0009, values there 0.9377 -> 0.9406). D52's 2:1 clause on the values is kept; the F1 clause allows two notes in a
thousand, since a value fixed on a note whose pitch is wrong cannot raise strict F1 while one broken on a right pitch lowers
it.

The rule. Adopt the bar repair (these settings) as the default for part sheets (the --part layout; the score layout keeps it
opt-in until the synchroniser counts tuplets at their ratio) only if, on the D52b test pages (Tchaikovsky Op. 35, solo violin
part, pages 54, 62, 65, 74 - two independent T2-V typings adjudicated against the page, frozen by
assets/benchmarks/tchaik35_t2_test3.sha256 before any recognizer read the pages), each read page by page from the metre in
force at its top (assets/benchmarks/violin_metres.json, tchaik35_test3), with BOTH readers (v8 with the default crop; the
violin stack: v12v, OMR_CROP_TALL, OMR_PAGE_TILT, OMR_PAGE_TRACK_EXTENT, OMR_KEY_SMOOTH, OMR_ACCIDENTAL_CARRY):
  (a) onsets right with the repair at least the share without it + 0.05;
  (b) written values right (paired notes) at least without it, and strict note F1 at least without it - 0.002;
  (c) the written values the repair changes: fixed at least twice broken;
  (d) no test page's onsets right lower than without the repair by more than 0.01;
  (e) guards, v8: P1 clean and P2 clean (80 pages, seed 0; keySignature-CM, tuplet-start-3, tuplet-end ignored in both
      arms) staff-level SER with the repair at most without it + 0.1 points.
Reported, not judged: E1 (16 measures, seed 61) with and without the repair (the score layout stays opt-in either way), the
bar check's pass rates, the repairs by kind.

    python scripts/d52b_verdict.py --out output/bar_check/test52b/verdict.json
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
    ap.add_argument("--dir", default="output/bar_check/test52b")
    ap.add_argument("--out", default="output/bar_check/test52b/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {f"{r}_{a}": f"{d}/{r}_{a}.json" for r in ("v8", "stack") for a in ("base", "repair")}
    need.update({f"{g}_{a}": f"{d}/{g}_{a}.json" for g in ("p1", "p2") for a in ("base", "repair")})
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
        cb = {"values": [b["all"]["dur_acc"], n["all"]["dur_acc"]], "note_f1": [b["all"]["note_f1"], n["all"]["note_f1"]]}
        cb["ok"] = n["all"]["dur_acc"] >= b["all"]["dur_acc"] and n["all"]["note_f1"] >= b["all"]["note_f1"] - 0.002
        fx, br = n["all"]["values_fixed_broken"]
        cc = {"values_fixed_broken": [fx, br], "ok": fx >= 2 * br}
        pages = {k: [b["pages"][k]["onset_acc"], n["pages"][k]["onset_acc"]] for k in b["pages"]}
        cd = {"pages": pages, "ok": all((y or 0) >= (x or 0) - 0.01 for x, y in pages.values())}
        cl[f"a_onsets_{r}"], cl[f"b_values_f1_{r}"], cl[f"c_precision_{r}"], cl[f"d_pages_{r}"] = ca, cb, cc, cd
    P = {}
    for g in ("p1", "p2"):
        sb, sn = D[f"{g}_base"]["staff_level"]["SER"], D[f"{g}_repair"]["staff_level"]["SER"]
        P[g] = {"SER": [round(sb, 6), round(sn, 6)], "ok": sn <= sb + 0.001}
    cl["e_guards"] = {"P": P, "ok": all(v["ok"] for v in P.values())}
    adopted = all(c["ok"] for c in cl.values())
    reported = {r: {"bar_check": D[f"{r}_repair"]["bar_check"],
                    "repairs": {k: v.get("counts") for k, v in D[f"{r}_repair"]["repairs"].items()}} for r in ("v8", "stack")}
    e1 = {a: J(f"{d}/e1_{a}.json") for a in ("base", "repair")}
    if all(e1.values()):
        reported["E1"] = {a: {"on_time": [v["symphony"]["parts_ending_on_time"], v["symphony"]["parts_gt"]],
                              "onset_f1": v["symphony"]["mean_onset_f1"]} for a, v in e1.items()}
    out = {"design_iteration": "D52b", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": cl, "reported": reported, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in cl.items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    if "E1" in reported:
        print("E1 (reported):", reported["E1"])
    print("VERDICT:", "ADOPT the bar repair as the default for part sheets" if adopted else "KEEP it opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
