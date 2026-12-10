"""D41c verdict - the note value of a metronome mark from its printed glyph, the LOCAL convention from the glyphs nearest
to it. Rule written and committed before the run.

Why. D41b (output/eval_d41b/verdict.json, kept) read the glyphs right - all seven first-movement marks half notes, the
second movement's heading a quarter - but its score-wide convention needed three quarters of the glyphs of pages 1-60 to
agree; across two movements only 7 of 10 did, so the concerto's cut heading (no glyph of its own) kept quarter = 66.

The change (omr/inference/tempo.py local_convention; TEMPO_D41C; the glyph reading of D41b otherwise unchanged; applied to
the heading in full.py and to later system starts in symphony.py; OMR_TEMPO_D41C=0 restores the earlier reading, D41b's
score-wide variant is OMR_TEMPO_D41B=1): a figure without its own glyph takes the note value of the most recent glyph at
or before its page in the read, and, with none before it (the score's heading), of the first one after it. Development
(pages 1-60, all seen by D41 / D41b): the heading takes page 14's half (66 -> 132), the end of the first movement a half,
the second movement's pages a quarter right after its heading (a majority of the last three glyphs lagged a page behind
it, hence one glyph).

The rule. Adopt D41c only if, with T1 (assets/benchmarks/rach2_tempo_marks.json) run by scripts/eval_tempo_marks.py on
pages 1-80 once with OMR_TEMPO_D41C=0 (the base: the earlier reading) and once with the default:
  (a) the defect: the score's heading (page 1, system 0) reads 132;
  (b) held-out pages 61-80 (typed after D41b's verdict, read by no code before this run; page 66 opens the third movement
      with a HALF-note mark after the second movement's quarter-note marks): D41c's marks hit at least the base's plus
      every held-out half mark the base reads at its place with the printed figure taken as a quarter; D41c's wrong-bpm
      readings and false absolute events not more than the base's;
  (c) guard: the synthetic tempo headings (scripts/check_tempo_ocr.py, seed 21, 40 pages, with --glyph-unit and without):
      correct clean and photo each at most 2 pages below the run without.
Reported: pages 1-60 (development), the glyph evidence, the words.

    python scripts/d41c_verdict.py --out output/eval_d41c/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MAX_GUARD_DROP = 2


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--t1-base", default="output/eval_d41c/t1_base.json")
    ap.add_argument("--t1-d41b", default="output/eval_d41c/t1_d41c.json")
    ap.add_argument("--guard-base", default="output/eval_d41c/tempo_ocr_base.json")
    ap.add_argument("--guard-d41b", default="output/eval_d41c/tempo_ocr_d41c.json")
    ap.add_argument("--truth", default="assets/benchmarks/rach2_tempo_marks.json")
    ap.add_argument("--out", default="output/eval_d41c/verdict.json")
    args = ap.parse_args()
    need = {"t1_base": args.t1_base, "t1_d41b": args.t1_d41b, "guard_base": args.guard_base, "guard_d41b": args.guard_d41b, "truth": args.truth}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    heading = [e["bpm"] for e in D["t1_d41b"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    heading_b = [e["bpm"] for e in D["t1_base"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    ca = {"heading_bpm": {"base": heading_b, "d41c": heading, "need": 132}, "ok": 132 in heading}
    hb, hd = D["t1_base"]["splits"]["d41c_held_out"], D["t1_d41b"]["splits"]["d41c_held_out"]
    truth_marks = {(m["page"], m["system"], m["text"]): m for m in D["truth"]["marks"]}
    unit_lost = 0
    for r in hb["mark_rows"]:
        m = truth_marks.get((r["page"], r["system"], r["text"]))
        if m and m["note_value"] == "half" and any(b == m["figure"] for b, _, _ in r["read"]):
            unit_lost += 1
    cb = {"marks": hd["marks"], "hit": {"base": hb["marks_hit"], "d41c": hd["marks_hit"], "need_at_least": hb["marks_hit"] + unit_lost},
          "base_unit_lost_readings": unit_lost,
          "wrong_bpm": {"base": hb["marks_read_wrong_bpm"], "d41c": hd["marks_read_wrong_bpm"]},
          "false_absolute": {"base": hb["false_absolute"], "d41c": hd["false_absolute"]},
          "rows_d41b": hd["mark_rows"], "rows_base": hb["mark_rows"], "false_d41b": hd["false_absolute_events"], "false_base": hb["false_absolute_events"]}
    cb["ok"] = (hd["marks_hit"] >= hb["marks_hit"] + unit_lost and hd["marks_read_wrong_bpm"] <= hb["marks_read_wrong_bpm"]
                and hd["false_absolute"] <= hb["false_absolute"])
    gb, gd = D["guard_base"], D["guard_d41b"]
    cc = {"clean_correct": {"base": gb["clean_correct"], "d41c": gd["clean_correct"], "need_at_least": gb["clean_correct"] - MAX_GUARD_DROP},
          "photo_correct": {"base": gb["photo_correct"], "d41c": gd["photo_correct"], "need_at_least": gb["photo_correct"] - MAX_GUARD_DROP},
          "n": gd["n"], "changed_rows": [{"text": a["text"], "meter": a.get("meter"), "expected": a["expected"], "base": a["clean"]["bpm"], "d41c": b["clean"]["bpm"]}
                                         for a, b in zip(gb["rows"], gd["rows"]) if a["clean"]["bpm"] != b["clean"]["bpm"]]}
    cc["ok"] = gd["clean_correct"] >= gb["clean_correct"] - MAX_GUARD_DROP and gd["photo_correct"] >= gb["photo_correct"] - MAX_GUARD_DROP
    dev_b, dev_d = D["t1_base"]["splits"]["d41c_development"], D["t1_d41b"]["splits"]["d41c_development"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    keys = ("marks", "marks_hit", "marks_read_wrong_bpm", "false_absolute", "words_hit", "words")
    out = {"design_iteration": "D41c", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_heading": ca, "b_T1_held_out_61_80": cb, "c_synthetic_headings_guard": cc},
           "also_reported": {"development_1_60": {"base": {k: dev_b[k] for k in keys}, "d41c": {k: dev_d[k] for k in keys},
                                                  "rows_d41b": dev_d["mark_rows"], "false_d41b": dev_d["false_absolute_events"]},
                             "glyphs": D["t1_d41b"].get("glyphs")},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"D41c verdict: (a) heading {heading_b} -> {heading} (need 132)  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 61-80: marks hit {cb['hit']['base']} -> {cb['hit']['d41c']} of {cb['marks']} (need >= {cb['hit']['need_at_least']}; base unit-lost {unit_lost}), "
          f"wrong bpm {cb['wrong_bpm']['base']} -> {cb['wrong_bpm']['d41c']}, false absolute {cb['false_absolute']['base']} -> {cb['false_absolute']['d41c']}  {'PASS' if cb['ok'] else 'FAIL'}")
    for r in hd["mark_rows"]:
        print(f"     p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']}")
    for f in hd["false_absolute_events"]:
        print(f"     false: {f}")
    print(f" (c) synthetic headings: clean {cc['clean_correct']['base']} -> {cc['clean_correct']['d41c']}, photo {cc['photo_correct']['base']} -> {cc['photo_correct']['d41c']} of {cc['n']} "
          f"(at most -{MAX_GUARD_DROP}); changed rows {len(cc['changed_rows'])}  {'PASS' if cc['ok'] else 'FAIL'}")
    g = D["t1_d41b"].get("glyphs") or {}
    print(f" glyph convention {g.get('convention')} from {len(g.get('evidence') or [])} glyphs; development 1-60: marks {dev_b['marks_hit']} -> {dev_d['marks_hit']} of {dev_d['marks']}, "
          f"wrong {dev_b['marks_read_wrong_bpm']} -> {dev_d['marks_read_wrong_bpm']}, false {dev_b['false_absolute']} -> {dev_d['false_absolute']}")
    print("VERDICT:", "ADOPT D41c" if adopted else "KEEP the previous tempo unit")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
