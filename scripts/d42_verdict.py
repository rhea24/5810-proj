"""D42 verdict - a figure read at a later system's start is a tempo only with a mark's evidence. Rule written and committed
before the run.

The defect. Under D41c the concerto plays at its printed tempo, but a figure read at a later system's start with nothing
of a mark around it still becomes a tempo: page 13's '41' (no metronome mark is printed there) took pages 13-16 of every
16-page read to quarter = 82 (the demo read output/demo_d41c), and T1 counts three more such false readings - the page
numbers of pages 50 and 52 and a garbled '71' on page 69. D40 / D40b dropped bare figures by the OCR text alone and were
kept: they also dropped page 21's garbled 'Piu vivo (half = 80)' ('i Vivods60 = =').

The change (omr/inference/tempo.py has_mark_syntax / later_system_tempo_ok; symphony.py drops the reading and reports it
in summary.symphony.tempo_figures_dropped; OMR_TEMPO_D42=0 restores the D41c reading): a metronome reading at a later
system's start is kept when the mark's own note glyph is found (D41c), the OCR names a note letter, or '=' / ':' stands
beside the figure; a word is always kept; the heading is unchanged.

The rule. Adopt D42 only if, with T1 (assets/benchmarks/rach2_tempo_marks.json) run by scripts/eval_tempo_marks.py on
pages 1-100 once with OMR_TEMPO_D42=0 (the base: D41c) and once with the default:
  (a) the defect, development pages 1-80: false absolute events fewer than the base's, and no development mark the base
      hits lost;
  (b) held-out pages 81-100 (typed after D41c's verdict, read by no code before this run): marks hit not fewer than the
      base's and no mark the base hits lost; wrong-bpm readings and false absolute events not more than the base's;
  (c) guard: the synthetic tempo headings (scripts/check_tempo_ocr.py, seed 21, --glyph-unit, the D42 code against
      OMR_TEMPO_D42=0) correct clean and photo each identical (D42 does not touch a heading).
Reported: the readings D42 drops on every page, the words.

    python scripts/d42_verdict.py --out output/eval_d42/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def hits(split):
    return {(r["page"], r["system"], r["text"]) for r in split["mark_rows"] if r["hit"]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t1-base", default="output/eval_d42/t1_base.json")
    ap.add_argument("--t1-d42", default="output/eval_d42/t1_d42.json")
    ap.add_argument("--guard-base", default="output/eval_d42/tempo_ocr_base.json")
    ap.add_argument("--guard-d42", default="output/eval_d42/tempo_ocr_d42.json")
    ap.add_argument("--out", default="output/eval_d42/verdict.json")
    args = ap.parse_args()
    need = {"t1_base": args.t1_base, "t1_d42": args.t1_d42, "guard_base": args.guard_base, "guard_d42": args.guard_d42}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    db, dd = D["t1_base"]["splits"]["d42_development"], D["t1_d42"]["splits"]["d42_development"]
    hb, hd = D["t1_base"]["splits"]["d42_held_out"], D["t1_d42"]["splits"]["d42_held_out"]
    dev_lost = sorted(hits(db) - hits(dd))
    ca = {"false_absolute": {"base": db["false_absolute"], "d42": dd["false_absolute"]}, "marks_hit": {"base": db["marks_hit"], "d42": dd["marks_hit"]},
          "marks_lost": dev_lost, "false_d42": dd["false_absolute_events"]}
    ca["ok"] = dd["false_absolute"] < db["false_absolute"] and not dev_lost
    ho_lost = sorted(hits(hb) - hits(hd))
    cb = {"marks": hd["marks"], "hit": {"base": hb["marks_hit"], "d42": hd["marks_hit"]}, "marks_lost": ho_lost,
          "wrong_bpm": {"base": hb["marks_read_wrong_bpm"], "d42": hd["marks_read_wrong_bpm"]},
          "false_absolute": {"base": hb["false_absolute"], "d42": hd["false_absolute"]},
          "rows_d42": hd["mark_rows"], "false_d42": hd["false_absolute_events"], "false_base": hb["false_absolute_events"]}
    cb["ok"] = (hd["marks_hit"] >= hb["marks_hit"] and not ho_lost and hd["marks_read_wrong_bpm"] <= hb["marks_read_wrong_bpm"]
                and hd["false_absolute"] <= hb["false_absolute"])
    gb, gd = D["guard_base"], D["guard_d42"]
    cc = {"clean_correct": {"base": gb["clean_correct"], "d42": gd["clean_correct"]}, "photo_correct": {"base": gb["photo_correct"], "d42": gd["photo_correct"]}}
    cc["ok"] = gd["clean_correct"] == gb["clean_correct"] and gd["photo_correct"] == gb["photo_correct"]
    dropped = [e for e in D["t1_d42"]["events"] if e.get("kind") == "dropped"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D42", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_development_false_readings": ca, "b_T1_held_out_81_100": cb, "c_synthetic_headings_unchanged": cc},
           "also_reported": {"dropped_readings": dropped}, "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"D42 verdict: (a) development pages 1-80: false absolute {db['false_absolute']} -> {dd['false_absolute']}, marks {db['marks_hit']} -> {dd['marks_hit']}, lost {dev_lost}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 81-100: marks hit {hb['marks_hit']} -> {hd['marks_hit']} of {hd['marks']}, lost {ho_lost}, wrong {hb['marks_read_wrong_bpm']} -> {hd['marks_read_wrong_bpm']}, "
          f"false {hb['false_absolute']} -> {hd['false_absolute']}  {'PASS' if cb['ok'] else 'FAIL'}")
    for r in hd["mark_rows"]:
        print(f"     p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']}")
    for f in hd["false_absolute_events"]:
        print(f"     false: {f}")
    print(f" (c) synthetic headings: clean {gb['clean_correct']} -> {gd['clean_correct']}, photo {gb['photo_correct']} -> {gd['photo_correct']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" dropped readings: {[(e['page'], e['system'], e['figure'], e['ocr']) for e in dropped]}")
    print("VERDICT:", "ADOPT D42" if adopted else "KEEP the D41c reading")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
