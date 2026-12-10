"""D46 verdict - per-instrument timelines for condensed orchestral scores. Rule written and committed before the held-out
run.

Why. Tchaikovsky 5 (Breitkopf, IMSLP #791971) read by the default pipeline put 38 % of its staves on the right instrument
(development pages 1-8, T5-S): the condensed alignment maps every system onto the first system's roster, which was itself
misread, did not know the German abbreviations, could not grow when later systems split horns and trombones over two
staves (17 staves against a 15-staff roster: two staves on one instrument, one dropped); and the page analysis split two
systems and missed three locally tilted staves.

The change. (1) OMR_PAGE_TILT=1 (omr/inference/page.py _add_tilted_staves): bands with no staff are read again on a copy
thickened by a few rows, where a locally tilted line is one run; only the staves formed there are added. (2)
OMR_PAGE_TRUE_LEFT=1 (_true_left in _joined): a staff whose detected left end is cut by its brace is followed leftward
along its lines, so the join test reaches the system line. (3) OMR_SLOTS=1 (omr/inference/slots.py): the parts are the
used slots of an orchestral template (desks in score order); each system's staves are aligned to it by label family,
clef, register, desk order, braces and continuity; one timeline per slot, rests where it is not printed, no staff
dropped. Development (pages 1-8): layouts 6 -> 8 of 8, instrument family right 0.379 -> 1.000, slot right 0.993.

The rule. Adopt the three switches as the default only if:
  (a) T5-S held-out pages 9-16 (typed before any code read them, 402f35d), with the three switches: every system's staff
      count right on at least 7 of the 8 pages;
  (b) the same read: the instrument family right for at least 0.95 of the truth's staves, the slot right for at least
      0.90, and the family share above the default pipeline's on the same pages;
  (c) guards: R1 (the concerto's pages 1-8, scripts/eval_real_score_pages.py) layout exact 8 of 8 with the page switches;
      P1 and P2 clean (80 pages each, --analysis-only) staff recall and precision with the page switches at least the
      default's; E1 (scripts/eval_symphony.py, 16 measures) with the three switches: 48 of 48 parts on time, mean onset
      F1 and staff -> instrument accuracy each at least the default's - 0.01.

    python scripts/d46_verdict.py --out output/d46/verdict.json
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
    ap.add_argument("--dir", default="output/d46")
    ap.add_argument("--out", default="output/d46/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"held_slots": f"{d}/heldout_slots.json", "held_base": f"{d}/heldout_base.json", "r1": f"{d}/r1_switches.json",
            "p1_base": f"{d}/p1_base.json", "p1_sw": f"{d}/p1_switches.json", "p2_base": f"{d}/p2_base.json",
            "p2_sw": f"{d}/p2_switches.json", "e1_base": f"{d}/e1_base.json", "e1_sw": f"{d}/e1_switches.json"}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    hs, hb = D["held_slots"], D["held_base"]
    ca = {"layout_exact_pages": hs["layout_exact_pages"], "need_at_least": 7, "base": hb["layout_exact_pages"]}
    ca["ok"] = hs["layout_exact_pages"] >= 7
    cb = {"family": {"base": hb["family_frac"], "slots": hs["family_frac"]}, "slot": hs["slot_frac"], "staves": hs["staves"]}
    cb["ok"] = hs["family_frac"] >= 0.95 and hs["slot_frac"] >= 0.90 and hs["family_frac"] > hb["family_frac"]
    r1 = D["r1"]
    p_rows = {}
    for k in ("p1", "p2"):
        b, s = D[f"{k}_base"], D[f"{k}_sw"]
        p_rows[k] = {"recall": [b["staff_recall"], s["staff_recall"]], "precision": [b["staff_precision"], s["staff_precision"]],
                     "ok": s["staff_recall"] >= b["staff_recall"] and s["staff_precision"] >= b["staff_precision"]}
    eb, es = D["e1_base"]["symphony"], D["e1_sw"]["symphony"]
    e1 = {"on_time": [es["parts_ending_on_time"], es["parts_gt"]], "onset_f1": [eb["mean_onset_f1"], es["mean_onset_f1"]],
          "assign_acc": [eb.get("assign_acc"), es.get("assign_acc")]}
    e1["ok"] = (es["parts_ending_on_time"] == es["parts_gt"] and es["mean_onset_f1"] >= eb["mean_onset_f1"] - 0.01
                and (es.get("assign_acc") or 0) >= (eb.get("assign_acc") or 0) - 0.01)
    cc = {"R1_layout_exact": r1["layout_exact"], "P": p_rows, "E1": e1}
    cc["ok"] = r1["layout_exact"] == 8 and all(v["ok"] for v in p_rows.values()) and e1["ok"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D46", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_heldout_layout": ca, "b_heldout_assignment": cb, "c_guards": cc}, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D46 verdict: (a) held-out layouts exact {hs['layout_exact_pages']} of 8 (base {hb['layout_exact_pages']}) {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) family right {hb['family_frac']:.3f} -> {hs['family_frac']:.3f}, slot right {hs['slot_frac']:.3f} of {hs['staves']} {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) R1 layout {r1['layout_exact']}/8; P1 {p_rows['p1']}; P2 {p_rows['p2']}; E1 {e1}  {'PASS' if cc['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT the three switches" if adopted else "KEEP them opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
