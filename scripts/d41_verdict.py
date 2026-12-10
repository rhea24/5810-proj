"""D41 verdict - a metronome figure without a readable note value counts in the beat of the metre. Rule written and
committed before the run.

The defect. The concerto's heading prints "Moderato (half = 66)" over cut time (C/); OCR reads "...=66" and loses the
half-note glyph, parse_tempo_text takes the figure as a quarter, and every read of the score so far played at quarter =
66 - half the printed tempo (the 16-page read lasted 664.7 s). Every later metronome mark of pages 1-40 is a half-note
mark too (assets/benchmarks/rach2_tempo_marks.json, T1: eight marks, typed from the page images; pages 25-40 read by no
code when it was typed).

The change (omr/inference/tempo.py metronome_in_quarters, applied in omr/inference/full.py to the heading and in
omr/inference/symphony.py to every later system-start reading once the system's metre is decided): a metronome reading
whose OCR text names no note value ('= 66', 'M.M. 72', a bare figure) is counted in the beat of the metre in force - the
half note in C/, 2/2, 3/2, 4/2, the dotted quarter in 6/8, 9/8, 12/8, the quarter otherwise. An explicit 'q = 112' is
untouched. OMR_TEMPO_D41=0 restores the earlier reading. Nothing else moves; mid-system marks stay unread (their old-style
figures are below what the OCR reads at 200 dpi: the D41 development notes).

The rule. Adopt D41 only if, with T1 run by scripts/eval_tempo_marks.py on pages 1-40 with the metre the truth names, once
with OMR_TEMPO_D41=0 (the base) and once without:
  (a) the defect: the score's heading (page 1, system 0) reads 132 (the printed half = 66) - page 1 is where the defect
      was found and is disclosed as such;
  (b) held-out pages 25-40, read once: D41's marks hit at least the base's PLUS every held-out mark the base reads at
      its place with the printed figure taken as a quarter (bpm equal to the figure); D41's wrong-bpm readings and false
      absolute events not more than the base's;
  (c) guard: the synthetic tempo headings of scripts/check_tempo_ocr.py (seed 21, 40 pages, the archived protocol), read
      with --meter-unit (the piece's metre applied as the pipeline would) and without: correct clean and photo each at
      most 2 pages below the run without (the generator's marks are quarter marks; a cut-time or 6/8 page whose 'q' is lost
      comes out wrong - the cost the rule bounds).
Reported, not part of the rule: the development pages 2-24 (p21's garbled 'Piu vivo (half = 80)' read 60 -> 120; p13's
bare '41' -> 82), the words, and the playing time of the demo read once the GPU is free.

    python scripts/d41_verdict.py --out output/eval_d41/verdict.json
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
    ap.add_argument("--t1-base", default="output/eval_d41/t1_base.json")
    ap.add_argument("--t1-d41", default="output/eval_d41/t1_d41.json")
    ap.add_argument("--guard-base", default="output/eval_d41/tempo_ocr_base.json")
    ap.add_argument("--guard-d41", default="output/eval_d41/tempo_ocr_d41.json")
    ap.add_argument("--out", default="output/eval_d41/verdict.json")
    args = ap.parse_args()
    need = {"t1_base": args.t1_base, "t1_d41": args.t1_d41, "guard_base": args.guard_base, "guard_d41": args.guard_d41}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    heading = [e for e in D["t1_d41"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    heading_b = [e for e in D["t1_base"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    ca = {"heading_bpm": {"base": [e["bpm"] for e in heading_b], "d41": [e["bpm"] for e in heading], "need": 132},
          "ok": any(e["bpm"] == 132 for e in heading)}
    hb, hd = D["t1_base"]["splits"]["held_out"], D["t1_d41"]["splits"]["held_out"]
    unit_lost = 0
    for r in hb["mark_rows"]:
        fig = r["truth_quarter_bpm"] // 2
        unit_lost += any(b == fig for b, _, _ in r["read"])
    cb = {"marks": hd["marks"], "hit": {"base": hb["marks_hit"], "d41": hd["marks_hit"], "need_at_least": hb["marks_hit"] + unit_lost},
          "base_unit_lost_readings": unit_lost,
          "wrong_bpm": {"base": hb["marks_read_wrong_bpm"], "d41": hd["marks_read_wrong_bpm"]},
          "false_absolute": {"base": hb["false_absolute"], "d41": hd["false_absolute"]},
          "rows_d41": hd["mark_rows"], "false_d41": hd["false_absolute_events"], "rows_base": hb["mark_rows"], "false_base": hb["false_absolute_events"]}
    cb["ok"] = (hd["marks_hit"] >= hb["marks_hit"] + unit_lost and hd["marks_read_wrong_bpm"] <= hb["marks_read_wrong_bpm"]
                and hd["false_absolute"] <= hb["false_absolute"])
    gb, gd = D["guard_base"], D["guard_d41"]
    cc = {"clean_correct": {"base": gb["clean_correct"], "d41": gd["clean_correct"], "need_at_least": gb["clean_correct"] - MAX_GUARD_DROP},
          "photo_correct": {"base": gb["photo_correct"], "d41": gd["photo_correct"], "need_at_least": gb["photo_correct"] - MAX_GUARD_DROP},
          "n": gd["n"], "meter_unit": {"base": gb.get("meter_unit"), "d41": gd.get("meter_unit")},
          "changed_rows": [{"text": a["text"], "meter": a.get("meter"), "expected": a["expected"], "base": a["clean"]["bpm"], "d41": b["clean"]["bpm"]}
                           for a, b in zip(gb["rows"], gd["rows"]) if a["clean"]["bpm"] != b["clean"]["bpm"]]}
    cc["ok"] = gd["clean_correct"] >= gb["clean_correct"] - MAX_GUARD_DROP and gd["photo_correct"] >= gb["photo_correct"] - MAX_GUARD_DROP
    dev_b, dev_d = D["t1_base"]["splits"]["development"], D["t1_d41"]["splits"]["development"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D41", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_heading": ca, "b_T1_held_out": cb, "c_synthetic_headings_guard": cc},
           "also_reported": {"T1_development": {"base": {k: dev_b[k] for k in ("marks", "marks_hit", "marks_read_wrong_bpm", "false_absolute", "words_hit", "words")},
                                                "d41": {k: dev_d[k] for k in ("marks", "marks_hit", "marks_read_wrong_bpm", "false_absolute", "words_hit", "words")},
                                                "rows_d41": dev_d["mark_rows"], "false_d41": dev_d["false_absolute_events"]}},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"D41 verdict: (a) heading {ca['heading_bpm']['base']} -> {ca['heading_bpm']['d41']} (need 132)  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 25-40: marks hit {cb['hit']['base']} -> {cb['hit']['d41']} of {cb['marks']} (need >= {cb['hit']['need_at_least']}; base unit-lost readings {unit_lost}), "
          f"wrong bpm {cb['wrong_bpm']['base']} -> {cb['wrong_bpm']['d41']}, false absolute {cb['false_absolute']['base']} -> {cb['false_absolute']['d41']}  {'PASS' if cb['ok'] else 'FAIL'}")
    for r in hd["mark_rows"]:
        print(f"     p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']}")
    print(f" (c) synthetic headings: clean {cc['clean_correct']['base']} -> {cc['clean_correct']['d41']}, photo {cc['photo_correct']['base']} -> {cc['photo_correct']['d41']} of {cc['n']} "
          f"(at most -{MAX_GUARD_DROP}); changed rows {len(cc['changed_rows'])}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" development pages 1-24 (reported): marks {dev_b['marks_hit']} -> {dev_d['marks_hit']} of {dev_d['marks']}, wrong bpm {dev_b['marks_read_wrong_bpm']} -> {dev_d['marks_read_wrong_bpm']}, "
          f"false {dev_b['false_absolute']} -> {dev_d['false_absolute']}")
    print("VERDICT:", "ADOPT D41" if adopted else "KEEP the previous tempo unit")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
