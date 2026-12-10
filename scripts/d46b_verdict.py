"""D46b verdict - per-instrument timelines for condensed orchestral scores, second round. Rule written and committed
before the held-out run.

Why. D46 (KEEP opt-in, output/d46/verdict.json) read the held-out T5-S pages 9-16 with 6 of 8 layouts exact and the
instrument family right for 0.671 of the staves; E1 fell from 1.000 to 0.414 staff -> instrument accuracy. The causes,
found on those pages (now development): (1) the horns of pages 11-16 are named once, "Hr." between their two staves, and the
instrument table the group label went through has no "Hr."; read alone, the pages never name a horn, so the unnamed
penalty pushed both horn staves onto bassoon and trumpet desks; (2) page 9's deskew angle was a quarter of a degree off
(the 800-px estimate, pulled by a dense tutti), every staff line drifted 7 rows across the page and 11 of 15 staves were
lost; (3) page 10's system split where label letters merged into the staves' line runs, so the system-line window
missed the system line; (4) E1's "Trumpet in Bb" and "Bassoon" were not in the slot patterns, so the trumpet took the
second horn desk and every later part shifted by one.

The change (all opt-in). omr/inference/slots.py (under OMR_SLOTS=1): the gap between two staves is read line by line and
parsed with the slot patterns (group labels); families named by group labels count as named; a label's first roman
numeral points to the desk of that numeral; English names and OCR variants (Trumpet, Bassoon, Double bass, Vln/Vin, Vla/Via,
Ve.). omr/inference/page.py: OMR_SKEW_REFINE=1 (refine_skew: the residual angle searched at full resolution on long
horizontal ink only) and OMR_PAGE_BODY_LEFT=1 (_body_left: the join window reaches where at least four of a staff's five
lines are inked); slot instruments skip the key-signature transposition guess (it renamed a misread flute "Flute I (in
F)" and transposed it). Development (T5-S pages 1-16, now all development): layouts 16 of 16 exact (were 14); pages 1-8
family 1.000, slot 0.993; pages 9-16 family 0.973, slot 0.966 (D46: 0.678 / 0.658 on the cached pages); E1 with the five
switches 48 of 48, onset F1 0.9215, assignment 1.000 (the default's numbers); P1 / P2 clean and photo staff recall and
precision unchanged by the page switches (output/d46b/devguard).

The rule. The four page switches (OMR_PAGE_TILT, OMR_PAGE_TRUE_LEFT, OMR_SKEW_REFINE, OMR_PAGE_BODY_LEFT) become the
default only if (a) and (c) pass; OMR_SLOTS becomes the default only if the page switches do and (b) and (d) pass:
  (a) T5-S2 (Tchaikovsky 5 PDF pages 17-24, typed twice before any code read them, d3f9a22), with the five switches: every
      system's staff count right on at least 7 of the 8 pages;
  (b) the same read: the instrument family right for at least 0.95 of the truth's 143 staves, the slot right for at least
      0.90, and the family share above the default pipeline's on the same pages;
  (c) page guards, with the four page switches: R1 (the concerto's pages 1-8) layout exact 8 of 8; P1 and P2 (80 pages
      each, --analysis-only, seed 0), clean and photo 0.8, staff recall and precision each at least the default's; E1 (16
      measures): 48 of 48 parts on time, mean onset F1 and staff -> instrument accuracy each at least the default's - 0.01;
  (d) E1 with the five switches: 48 of 48 parts on time, mean onset F1 and staff -> instrument accuracy each at least the
      default's - 0.01.

    python scripts/d46b_verdict.py --out output/d46b/verdict.json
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
    ap.add_argument("--dir", default="output/d46b")
    ap.add_argument("--out", default="output/d46b/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"held_sw": f"{d}/heldout_switches.json", "held_base": f"{d}/heldout_base.json", "r1": f"{d}/r1_switches.json",
            "e1_base": f"{d}/e1_base.json", "e1_pages": f"{d}/e1_page_switches.json", "e1_sw": f"{d}/e1_switches.json"}
    for k in ("p1", "p2"):
        for ph in ("clean", "photo"):
            need[f"{k}_{ph}_base"] = f"{d}/{k}_{ph}_base.json"
            need[f"{k}_{ph}_sw"] = f"{d}/{k}_{ph}_switches.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    hs, hb = D["held_sw"], D["held_base"]
    ca = {"layout_exact_pages": hs["layout_exact_pages"], "need_at_least": 7, "base": hb["layout_exact_pages"]}
    ca["ok"] = hs["layout_exact_pages"] >= 7
    cb = {"family": {"base": hb["family_frac"], "switches": hs["family_frac"]}, "slot": hs["slot_frac"], "staves": hs["staves"]}
    cb["ok"] = hs["family_frac"] >= 0.95 and hs["slot_frac"] >= 0.90 and hs["family_frac"] > hb["family_frac"]
    r1 = D["r1"]
    p_rows = {}
    for k in ("p1", "p2"):
        for ph in ("clean", "photo"):
            b, s = D[f"{k}_{ph}_base"], D[f"{k}_{ph}_sw"]
            p_rows[f"{k}_{ph}"] = {"recall": [b["staff_recall"], s["staff_recall"]],
                                   "precision": [b["staff_precision"], s["staff_precision"]],
                                   "ok": s["staff_recall"] >= b["staff_recall"] and s["staff_precision"] >= b["staff_precision"]}
    eb = D["e1_base"]["symphony"]

    def e1_row(es):
        r = {"on_time": [es["parts_ending_on_time"], es["parts_gt"]], "onset_f1": [eb["mean_onset_f1"], es["mean_onset_f1"]],
             "assign_acc": [eb.get("assign_acc"), es.get("assign_acc")]}
        r["ok"] = (es["parts_ending_on_time"] == es["parts_gt"] and es["mean_onset_f1"] >= eb["mean_onset_f1"] - 0.01
                   and (es.get("assign_acc") or 0) >= (eb.get("assign_acc") or 0) - 0.01)
        return r
    e1p, e1 = e1_row(D["e1_pages"]["symphony"]), e1_row(D["e1_sw"]["symphony"])
    cc = {"R1_layout_exact": r1["layout_exact"], "P": p_rows, "E1_page_switches": e1p}
    cc["ok"] = r1["layout_exact"] == 8 and all(v["ok"] for v in p_rows.values()) and e1p["ok"]
    cd = {"E1_five_switches": e1, "ok": e1["ok"]}
    adopted_pages = ca["ok"] and cc["ok"]
    adopted_slots = adopted_pages and cb["ok"] and cd["ok"]
    out = {"design_iteration": "D46b", "created": dt.date.today().isoformat(), "rule": RULE,
           "adopted": {"page_switches": adopted_pages, "slots": adopted_slots},
           "clauses": {"a_heldout_layout": ca, "b_heldout_assignment": cb, "c_page_guards": cc, "d_e1_slots": cd},
           "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D46b verdict: (a) held-out layouts exact {hs['layout_exact_pages']} of 8 (base {hb['layout_exact_pages']}) "
          f"{'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) family right {hb['family_frac']:.3f} -> {hs['family_frac']:.3f}, slot right {hs['slot_frac']:.3f} of "
          f"{hs['staves']} {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) R1 layout {r1['layout_exact']}/8; P {p_rows}; E1 page switches {e1p}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" (d) E1 five switches {e1}  {'PASS' if cd['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT all five switches" if adopted_slots else
          ("ADOPT the four page switches, OMR_SLOTS stays opt-in" if adopted_pages else "KEEP them opt-in"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
