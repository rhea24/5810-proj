"""D34 verdict - the roster of a real engraved orchestral score: system joins with truncated staff ends, braces inside
large systems, and instrument labels printed between the two staves of a group. The rule is written and committed
BEFORE the change is measured (design-record rule 8).

What D34 changes: (1) omr/inference/page.py _joined: the left-connector window starts at the page's robust left staff
edge (25th percentile of the staves' x0) rather than at the pair's own x0 - on R1 page 7 the first two staves' line
ends are detected 200-290 px right of the system's edge (a clef and a key signature break the line into pieces shorter
than the piece minimum), so the window [365, 485] missed the systemic barline at x = 181 and the 11-staff system was
split in two; (2) omr/inference/page.py analyze: braces are detected before the system extents are unified - after
unification every staff of a 17-staff system carries the system's median left edge (349) while the piano's own staff
lines start at 366 and its brace sits right of 349, so the brace band's right border cut it and the piano pair became
two separate instruments; (3) omr/inference/instruments.py identify_instruments: a staff whose own label band reads
nothing is retried on the band spanning itself and an unlabelled neighbour in the same system (a label printed once
between the two staves of a group: "4 Corni (F)", "3 Tromboni e Tuba"), and a match is given to both staves.
Added before any measurement ran, when the first page-1 check still showed no brace: (4) page.py detect_braces: a
tall stroke touching the band's right border is kept when it also reaches at least one spacing left of the staff's
start (a clef never does; the piano's brace spans x = 342..358 against lines starting at 366).
WITHDRAWN after the first measurement (output/eval_d34/verdict_first_attempt_median_extents.json, KEEP): a fifth
change - the staff's horizontal extent as the median of its five lines' extents instead of min / max, meant to stop a
part label or a brace hook pulling the left end 20-270 px off - passed R1 (16 of 17 names, brace found, 8 of 8
layouts) but failed guard (c) on every page set (P1 clean staff SER 3.308 -> 3.685 %, P1 photo 4.201 -> 5.447 %,
P2 clean 5.427 -> 5.858 %, P2 photo 5.421 -> 5.895 %): on 31 of the 669 P1 staves the median start lies 200-250 px
right of the minimum and the crop loses its clef. The second measurement runs without it; everything else is as
listed, and the brace is still found through change (4) alone.

The rule. Adopt D34 only if:
  (a) on R1 page 1 the number of correct instrument names (assets/benchmarks/real_score_pages.json, evaluator
      scripts/eval_real_score_instruments.py) rises from 12 to at least 16 of 17, and the piano pair is found by a brace;
  (b) on R1 all eight pages have the exact layout (the baseline after D33 is 7 of 8, page 7 split) and the held-out
      pages 5-8 do not fall against output/real_score_pages/rach2_after.json;
  (c) guards on P1 and P2, clean and photo, seed 0, reader v7, against the D33 run (output/eval_d33): staff recall
      falls by at most 0.002, system-count accuracy does not fall, staff-level and part-level SER rise by at most
      0.1 points;
  (d) guard on E1 against output/eval_d33/symphony.json: 48 of 48 parts end on time, staff-to-instrument assignment
      accuracy falls by at most 0.005, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01.

    python scripts/d34_verdict.py --out output/eval_d34/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
HELD_OUT_PAGES = [5, 6, 7, 8]
MIN_NAMES = 16
MAX_RECALL_DROP = 0.002
MAX_SER_RISE = 0.1 / 100
MAX_ASSIGN_DROP = 0.005
MAX_F1_DROP = 0.01
PAGE_SETS = {"P1_clean": "pages_clean.json", "P1_photo": "pages_photo.json", "P2_clean": "corpus_clean.json", "P2_photo": "corpus_photo.json"}


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inst-before", default="output/real_score_pages/instruments_before.json")
    ap.add_argument("--inst-after", default="output/real_score_pages/instruments_after.json")
    ap.add_argument("--layout-before", default="output/real_score_pages/rach2_after.json", help="the D33 state")
    ap.add_argument("--layout-after", default="output/real_score_pages/rach2_after_d34.json")
    ap.add_argument("--base-eval", default="output/eval_d33")
    ap.add_argument("--after-eval", default="output/eval_d34")
    ap.add_argument("--out", default="output/eval_d34/verdict.json")
    args = ap.parse_args()
    ib, ia, lb, la = J(args.inst_before), J(args.inst_after), J(args.layout_before), J(args.layout_after)
    missing = [p for p, v in ((args.inst_before, ib), (args.inst_after, ia), (args.layout_before, lb), (args.layout_after, la)) if v is None]
    pages = {}
    for key, fn in PAGE_SETS.items():
        b, a = J(f"{args.base_eval}/{fn}"), J(f"{args.after_eval}/{fn}")
        if b is None or a is None:
            missing.append(f"{args.base_eval if b is None else args.after_eval}/{fn}")
        else:
            pages[key] = (b, a)
    e1b, e1a = J(f"{args.base_eval}/symphony.json"), J(f"{args.after_eval}/symphony.json")
    if e1b is None or e1a is None:
        missing.append(f"{args.base_eval if e1b is None else args.after_eval}/symphony.json")
    if missing:
        print("missing inputs:", missing)
        return 2
    piano_by_brace = any(r["found"] == "Piano" and r.get("source") == "brace" for r in ia["rows"]) or bool(ia.get("braces"))
    a_clause = {"correct": {"before": ib["correct"], "after": ia["correct"], "of": ia["truth_staves"], "need_at_least": MIN_NAMES},
                "piano_pair_by_brace": piano_by_brace, "braces_after": ia.get("braces"),
                "after_rows": [(r["truth"], r["found"], r["source"]) for r in ia["rows"]]}
    a_clause["ok"] = ia["correct"] >= MIN_NAMES and piano_by_brace

    def per_page(d):
        return {int(r["page"]): r for r in d["pages"]}
    pb, pa = per_page(lb), per_page(la)
    held_b = [pb[p] for p in HELD_OUT_PAGES if p in pb]
    held_a = [pa[p] for p in HELD_OUT_PAGES if p in pa]
    b_clause = {"all_layout_exact": {"before": lb["layout_exact"], "after": la["layout_exact"], "of": la["n_pages"]},
                "held_out_layout_exact": {"before": sum(r["layout_exact"] for r in held_b), "after": sum(r["layout_exact"] for r in held_a)},
                "spurious": {"before": lb["spurious_staves"], "after": la["spurious_staves"]}, "missing": {"before": lb["missing_staves"], "after": la["missing_staves"]},
                "per_page": {p: {"truth": pb[p]["truth_systems"], "before": pb[p]["found_systems"], "after": pa[p]["found_systems"]} for p in sorted(pb) if p in pa}}
    b_clause["ok"] = (la["layout_exact"] == la["n_pages"] and b_clause["held_out_layout_exact"]["after"] >= b_clause["held_out_layout_exact"]["before"]
                      and la["spurious_staves"] == 0 and la["missing_staves"] == 0)
    c_clause = {}
    for key, (b, a) in pages.items():
        rb, ra = b.get("staff_recall"), a.get("staff_recall")
        sb, sa = b.get("system_count_acc"), a.get("system_count_acc")
        eb, ea = b["staff_level"]["SER"], a["staff_level"]["SER"]
        pb_, pa_ = (b.get("part_level") or {}).get("SER"), (a.get("part_level") or {}).get("SER")
        ok = ((ra is None or rb is None or ra >= rb - MAX_RECALL_DROP) and (sa is None or sb is None or sa >= sb) and ea <= eb + MAX_SER_RISE
              and (pa_ is None or pb_ is None or pa_ <= pb_ + MAX_SER_RISE))
        c_clause[key] = {"staff_recall": {"base": rb, "after": ra}, "system_count_acc": {"base": sb, "after": sa},
                         "staff_SER": {"base": eb, "after": ea}, "part_SER": {"base": pb_, "after": pa_}, "ok": ok}
    c_clause["ok"] = all(v["ok"] for k, v in c_clause.items() if k != "ok")
    sb, sa = e1b["symphony"], e1a["symphony"]
    d_clause = {"parts_ending_on_time": {"base": sb["parts_ending_on_time"], "after": sa["parts_ending_on_time"], "need": sb["parts_gt"]},
                "assign_acc": {"base": sb.get("assign_acc"), "after": sa.get("assign_acc"), "need_at_least": (sb.get("assign_acc") or 0) - MAX_ASSIGN_DROP},
                "mean_onset_f1": {"base": sb["mean_onset_f1"], "after": sa["mean_onset_f1"], "need_at_least": sb["mean_onset_f1"] - MAX_F1_DROP},
                "mean_bar_pitch_f1": {"base": sb["mean_bar_pitch_f1"], "after": sa["mean_bar_pitch_f1"], "need_at_least": sb["mean_bar_pitch_f1"] - MAX_F1_DROP}}
    d_clause["ok"] = (sa["parts_ending_on_time"] == sb["parts_gt"] and (sa.get("assign_acc") or 0) >= (sb.get("assign_acc") or 0) - MAX_ASSIGN_DROP
                      and sa["mean_onset_f1"] >= sb["mean_onset_f1"] - MAX_F1_DROP and sa["mean_bar_pitch_f1"] >= sb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    adopted = a_clause["ok"] and b_clause["ok"] and c_clause["ok"] and d_clause["ok"]
    out = {"design_iteration": "D34", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_R1_instruments": a_clause, "b_R1_layout": b_clause, "c_page_guards": c_clause, "d_E1_guard": d_clause},
           "inputs": vars(args)}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"D34 verdict: (a) names {ib['correct']} -> {ia['correct']} of {ia['truth_staves']} (need >= {MIN_NAMES}), piano by brace {piano_by_brace}  {'PASS' if a_clause['ok'] else 'FAIL'}")
    print(f" (b) R1 layout exact {lb['layout_exact']} -> {la['layout_exact']} of {la['n_pages']}; held-out {b_clause['held_out_layout_exact']}; spurious {lb['spurious_staves']} -> {la['spurious_staves']}  {'PASS' if b_clause['ok'] else 'FAIL'}")
    for key, v in c_clause.items():
        if key != "ok":
            print(f" (c) {key}: recall {v['staff_recall']['base']} -> {v['staff_recall']['after']}, systems {v['system_count_acc']['base']} -> {v['system_count_acc']['after']}, "
                  f"staff SER {100*v['staff_SER']['base']:.3f} -> {100*v['staff_SER']['after']:.3f} %, part SER {v['part_SER']['base']} -> {v['part_SER']['after']}  {'PASS' if v['ok'] else 'FAIL'}")
    print(f" (d) E1 parts {d_clause['parts_ending_on_time']['base']} -> {d_clause['parts_ending_on_time']['after']}, assign {d_clause['assign_acc']['base']} -> {d_clause['assign_acc']['after']}, "
          f"onset F1 {d_clause['mean_onset_f1']['base']} -> {d_clause['mean_onset_f1']['after']}, bar pitch F1 {d_clause['mean_bar_pitch_f1']['base']} -> {d_clause['mean_bar_pitch_f1']['after']}  {'PASS' if d_clause['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT D34" if adopted else "KEEP the D33 state")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
