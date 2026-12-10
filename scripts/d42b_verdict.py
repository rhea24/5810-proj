"""D42b verdict - D42's change measured again: a figure at a later system's start is a tempo only with a mark's evidence.
Rule written and committed before the run.

Why. D42 (output/eval_d42/verdict.json, kept) did what it was for - T1's false absolute readings 6 -> 2 on pages 1-80 and
5 -> 3 on its held-out pages 81-100, no mark lost, page 13's bare '41' (which slowed pages 13-16 of the demo to 82) gone -
but failed its guard: the synthetic headings, which D42 cannot touch (it acts on later systems only; the heading path is
unchanged), read photo 37 -> 36. The clean readings were identical row for row; two photo rows differed in both directions.
The guard's photo degradation (scripts/check_tempo_ocr.py: PhotoAugment without a seed) was unseeded: the same heading
code gave photo 37, 35 and 37 in the base runs of D41, D41b and D41c. scripts/check_tempo_ocr.py now takes --photo-seed.

The change is D42's, unchanged (omr/inference/tempo.py later_system_tempo_ok; OMR_TEMPO_D42=1, default off since D42's
verdict). Disclosed: clause (a) below is known from D42's run (the same code on the same pages).

The rule. Adopt D42b (= D42's change as the default) only if, with T1 (assets/benchmarks/rach2_tempo_marks.json) run by
scripts/eval_tempo_marks.py on pages 1-114 once with OMR_TEMPO_D42=0 (the base: D41c) and once with OMR_TEMPO_D42=1:
  (a) development pages 1-100: false absolute events fewer than the base's, no mark the base hits lost;
  (b) held-out pages 101-114 (typed after D42's verdict, the score's last pages, read by no code before this run): marks
      hit not fewer than the base's and no mark the base hits lost; wrong-bpm readings and false absolute events not more;
  (c) guard: the synthetic tempo headings (scripts/check_tempo_ocr.py, seed 21, --glyph-unit, --photo-seed 21) read with
      OMR_TEMPO_D42=0 and =1: correct clean and photo each identical.
Reported: the readings dropped, the words.

    python scripts/d42b_verdict.py --out output/eval_d42b/verdict.json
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
    ap.add_argument("--t1-base", default="output/eval_d42b/t1_base.json")
    ap.add_argument("--t1-d42", default="output/eval_d42b/t1_d42.json")
    ap.add_argument("--guard-base", default="output/eval_d42b/tempo_ocr_base.json")
    ap.add_argument("--guard-d42", default="output/eval_d42b/tempo_ocr_d42.json")
    ap.add_argument("--out", default="output/eval_d42b/verdict.json")
    args = ap.parse_args()
    need = {"t1_base": args.t1_base, "t1_d42": args.t1_d42, "guard_base": args.guard_base, "guard_d42": args.guard_d42}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    db, dd = D["t1_base"]["splits"]["d42b_development"], D["t1_d42"]["splits"]["d42b_development"]
    hb, hd = D["t1_base"]["splits"]["d42b_held_out"], D["t1_d42"]["splits"]["d42b_held_out"]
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
    out = {"design_iteration": "D42b", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_development_false_readings": ca, "b_T1_held_out_101_114": cb, "c_synthetic_headings_unchanged": cc},
           "also_reported": {"dropped_readings": dropped}, "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"D42b verdict: (a) development pages 1-100: false absolute {db['false_absolute']} -> {dd['false_absolute']}, marks {db['marks_hit']} -> {dd['marks_hit']}, lost {dev_lost}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 101-114: marks hit {hb['marks_hit']} -> {hd['marks_hit']} of {hd['marks']}, lost {ho_lost}, wrong {hb['marks_read_wrong_bpm']} -> {hd['marks_read_wrong_bpm']}, "
          f"false {hb['false_absolute']} -> {hd['false_absolute']}  {'PASS' if cb['ok'] else 'FAIL'}")
    for r in hd["mark_rows"]:
        print(f"     p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']}")
    for f in hd["false_absolute_events"]:
        print(f"     false: {f}")
    print(f" (c) synthetic headings: clean {gb['clean_correct']} -> {gd['clean_correct']}, photo {gb['photo_correct']} -> {gd['photo_correct']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" dropped readings: {[(e['page'], e['system'], e['figure'], e['ocr']) for e in dropped]}")
    print("VERDICT:", "ADOPT D42b" if adopted else "KEEP the D41c reading")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
