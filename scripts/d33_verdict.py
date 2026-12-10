"""D33 verdict - page analysis on real engraved orchestral scores: the rule, written and committed BEFORE the change is
measured on the held-out pages (design-record rule 8: a pre-declared minimum effect with guards, each held-out
benchmark read once).

What D33 changes (omr/inference/page.py): (1) two staves joined by a continuous connector at their left edge (the
systemic barline) belong to one system even when the gap between them exceeds 12 staff spacings - up to 24; the
diagnosis on R1 page 1 showed every other cue present and the 12-spacing cap alone splitting the 17-staff system
into three (piano grand staves are set apart from their neighbours in concerto scores); (2) candidate staves are
scored by how much of each of their five lines is inked over the staff's own extent, overlapping candidates are
resolved in favour of the better-inked one, and a candidate with fewer than three well-inked lines is dropped - the
diagnosis on R1 pages 2-4 showed spurious staves built from slur and hairpin rows whose two or three top "lines"
carried 3-39 % ink against 97-100 % for staff lines (output/real_score_pages/fill_study2.json, development pages:
synthetic pages 80-139 clean and photo-degraded, where no true staff has more than one line below 45 %, and R1
pages 1-4).

The rule. Adopt D33 only if:
  (a) on R1 pages 5-8 (labelled before the change ran on them; assets/benchmarks/real_score_pages.json) the number of
      pages with the exact system count and the number with the exact layout do not fall against the baseline
      (output/real_score_pages/rach2_before.json), and on all eight R1 pages the exact-layout count rises from 4 to at
      least 7 with zero spurious and zero missing staves;
  (b) guards on the page benchmarks, seed 0, the same reader (v7): on P1 and P2, clean and photo, staff recall falls
      by at most 0.002, the system-count accuracy does not fall, and the staff-level SER rises by at most 0.1 points;
  (c) guard on E1: 48 of 48 parts end on time, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01.
Also reported, not part of the rule: the R1 per-page layouts before and after, and the Rachmaninoff excerpt's roster.

    python scripts/d33_verdict.py --out output/eval_d33/verdict.json
Inputs: output/real_score_pages/rach2_before.json, rach2_after.json; output/eval_v7/{pages,corpus}_{clean,photo}.json
(base) and output/eval_d33/{pages,corpus}_{clean,photo}.json (after); output/addons/symphony_final_versions/v7.json
(base) and output/eval_d33/symphony.json (after). Exit 0 whether adopted or not; 2 if an input is missing.
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RULE = __doc__.split("The rule.")[1].split("Also reported")[0].strip()
HELD_OUT_PAGES = [5, 6, 7, 8]
MIN_LAYOUT_EXACT_ALL = 7
MAX_RECALL_DROP = 0.002
MAX_STAFF_SER_RISE = 0.1 / 100
MAX_F1_DROP = 0.01
PAGE_SETS = {"P1_clean": "pages_clean.json", "P1_photo": "pages_photo.json", "P2_clean": "corpus_clean.json", "P2_photo": "corpus_photo.json"}


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", default="output/real_score_pages/rach2_before.json")
    ap.add_argument("--after", default="output/real_score_pages/rach2_after.json")
    ap.add_argument("--base-eval", default="output/eval_v7")
    ap.add_argument("--after-eval", default="output/eval_d33")
    ap.add_argument("--base-e1", default="output/addons/symphony_final_versions/v7.json")
    ap.add_argument("--after-e1", default="output/eval_d33/symphony.json")
    ap.add_argument("--out", default="output/eval_d33/verdict.json")
    args = ap.parse_args()
    before, after = J(args.before), J(args.after)
    missing = [p for p, v in ((args.before, before), (args.after, after)) if v is None]
    pages = {}
    for key, fn in PAGE_SETS.items():
        b, a = J(f"{args.base_eval}/{fn}"), J(f"{args.after_eval}/{fn}")
        if b is None or a is None:
            missing.append(f"{args.base_eval if b is None else args.after_eval}/{fn}")
            continue
        pages[key] = (b, a)
    e1b, e1a = J(args.base_e1), J(args.after_e1)
    if e1b is None or e1a is None:
        missing.append(args.base_e1 if e1b is None else args.after_e1)
    if missing:
        print("missing inputs:", missing)
        return 2

    def per_page(d):
        return {int(r["page"]): r for r in d["pages"]}
    pb, pa = per_page(before), per_page(after)
    held_b = [pb[p] for p in HELD_OUT_PAGES if p in pb]
    held_a = [pa[p] for p in HELD_OUT_PAGES if p in pa]
    a_clause = {
        "held_out_pages": HELD_OUT_PAGES,
        "held_out_systems_exact": {"before": sum(r["systems_exact"] for r in held_b), "after": sum(r["systems_exact"] for r in held_a)},
        "held_out_layout_exact": {"before": sum(r["layout_exact"] for r in held_b), "after": sum(r["layout_exact"] for r in held_a)},
        "all_layout_exact": {"before": before["layout_exact"], "after": after["layout_exact"], "need_at_least": MIN_LAYOUT_EXACT_ALL},
        "all_spurious_staves": {"before": before["spurious_staves"], "after": after["spurious_staves"]},
        "all_missing_staves": {"before": before["missing_staves"], "after": after["missing_staves"]},
        "per_page": {p: {"truth": pb[p]["truth_systems"], "before": pb[p]["found_systems"], "after": pa[p]["found_systems"]} for p in sorted(pb) if p in pa},
    }
    a_clause["ok"] = (a_clause["held_out_systems_exact"]["after"] >= a_clause["held_out_systems_exact"]["before"]
                      and a_clause["held_out_layout_exact"]["after"] >= a_clause["held_out_layout_exact"]["before"]
                      and after["layout_exact"] >= MIN_LAYOUT_EXACT_ALL and after["spurious_staves"] == 0 and after["missing_staves"] == 0)
    b_clause = {}
    for key, (b, a) in pages.items():
        rb, ra = b.get("staff_recall"), a.get("staff_recall")
        sb, sa = b.get("system_count_acc"), a.get("system_count_acc")
        eb, ea = b["staff_level"]["SER"], a["staff_level"]["SER"]
        ok = (ra is None or rb is None or ra >= rb - MAX_RECALL_DROP) and (sa is None or sb is None or sa >= sb) and ea <= eb + MAX_STAFF_SER_RISE
        b_clause[key] = {"staff_recall": {"base": rb, "after": ra, "need_at_least": None if rb is None else rb - MAX_RECALL_DROP},
                         "system_count_acc": {"base": sb, "after": sa}, "staff_SER": {"base": eb, "after": ea, "need_at_most": eb + MAX_STAFF_SER_RISE}, "ok": ok}
    b_clause["ok"] = all(v["ok"] for k, v in b_clause.items() if k != "ok")
    sb, sa = e1b["symphony"], e1a["symphony"]
    c_clause = {"parts_ending_on_time": {"base": sb["parts_ending_on_time"], "after": sa["parts_ending_on_time"], "need": sb["parts_gt"]},
                "mean_onset_f1": {"base": sb["mean_onset_f1"], "after": sa["mean_onset_f1"], "need_at_least": sb["mean_onset_f1"] - MAX_F1_DROP},
                "mean_bar_pitch_f1": {"base": sb["mean_bar_pitch_f1"], "after": sa["mean_bar_pitch_f1"], "need_at_least": sb["mean_bar_pitch_f1"] - MAX_F1_DROP}}
    c_clause["ok"] = (sa["parts_ending_on_time"] == sb["parts_gt"] and sa["mean_onset_f1"] >= sb["mean_onset_f1"] - MAX_F1_DROP
                      and sa["mean_bar_pitch_f1"] >= sb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    adopted = a_clause["ok"] and b_clause["ok"] and c_clause["ok"]
    out = {"design_iteration": "D33", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_R1": a_clause, "b_page_guards": b_clause, "c_E1_guard": c_clause},
           "inputs": {"before": args.before, "after": args.after, "base_eval": args.base_eval, "after_eval": args.after_eval, "base_e1": args.base_e1, "after_e1": args.after_e1}}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"D33 verdict: (a) R1 held-out systems exact {a_clause['held_out_systems_exact']} layout exact {a_clause['held_out_layout_exact']}; "
          f"all pages layout exact {before['layout_exact']} -> {after['layout_exact']} (need >= {MIN_LAYOUT_EXACT_ALL}), spurious {before['spurious_staves']} -> {after['spurious_staves']}, "
          f"missing {before['missing_staves']} -> {after['missing_staves']}  {'PASS' if a_clause['ok'] else 'FAIL'}")
    for key, v in b_clause.items():
        if key == "ok":
            continue
        print(f" (b) {key}: recall {v['staff_recall']['base']} -> {v['staff_recall']['after']}, systems {v['system_count_acc']['base']} -> {v['system_count_acc']['after']}, "
              f"staff SER {100 * v['staff_SER']['base']:.3f} -> {100 * v['staff_SER']['after']:.3f} %  {'PASS' if v['ok'] else 'FAIL'}")
    print(f" (c) E1 parts {c_clause['parts_ending_on_time']['base']} -> {c_clause['parts_ending_on_time']['after']}, onset F1 {c_clause['mean_onset_f1']['base']} -> {c_clause['mean_onset_f1']['after']}, "
          f"bar pitch F1 {c_clause['mean_bar_pitch_f1']['base']} -> {c_clause['mean_bar_pitch_f1']['after']}  {'PASS' if c_clause['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT D33" if adopted else "KEEP the previous page analysis")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
