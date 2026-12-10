"""D41b verdict - the note value of a metronome mark from its printed glyph, the score's convention from the glyphs it
prints. Rule written and committed before the run.

Why. D41 (output/eval_d41/verdict.json, kept) counted a figure without a readable note value in the beat of the metre:
right for the concerto (its heading "Moderato (half = 66)" over C/ was played at quarter = 66, half the printed tempo;
page 38's "Moderato (half = 69)" read 69 -> 138), wrong for the synthetic headings, whose quarter marks it doubled in cut
time and 6/8 (37 -> 29 of 40). The metre is the wrong evidence; the printed glyph is the right one.

The change (omr/inference/tempo.py metronome_glyphs, score_glyph_convention, mark_glyph, metronome_value; applied to the
heading in full.py and to every later system-start reading in symphony.py; OMR_TEMPO_D41B=0 restores the earlier reading;
D41's metre rule stays opt-in): a stemmed note glyph is a component of the band 9 spacings above a system's first staff
2.6-4.0 spacings tall, at most 1.5 wide, with a head 0.6-1.3 wide at its foot and a stem at most 0.35 wide; its head is
hollow (a half note) when it has a hole or inks at most 0.70 of its own box (the rows at least half its width), filled
(a quarter) otherwise. A metronome
reading is the figure times the note value of the glyph in the reading's own tempo region, else the one the OCR text
names, else the score's CONVENTION - the value at least three quarters of all the glyphs above the first staves of the
read pages agree on - else a quarter. The concerto's heading is cut in half by the scan (no glyph there), so its 66 takes
the convention of the later marks. Development on pages 1-40 (seen by D41): the heading 66 -> 132, page 38's 69 -> 138,
page 21's garbled "Piu vivo (half = 80)" 60 -> 120, page 13's bare 41 -> 82; page 28's faint half-note head was first
classed filled (its hole closes in the scan), hence the fill test: hollow heads 0.63-0.70, a drawn solid head 0.79.

The rule. Adopt D41b only if, with T1 (assets/benchmarks/rach2_tempo_marks.json) run by scripts/eval_tempo_marks.py on
pages 1-60 once with OMR_TEMPO_D41B=0 (the base) and once without:
  (a) the defect: the score's heading (page 1, system 0) reads 132;
  (b) held-out pages 41-60 (typed after D41's verdict, read by no code before this run; page 46 opens the second movement
      with a QUARTER-note mark): D41b's marks hit at least the base's plus every held-out mark the base reads at its place
      with the printed figure as a quarter while the printed note value is a half; D41b's wrong-bpm readings and false
      absolute events not more than the base's;
  (c) guard: the synthetic tempo headings (scripts/check_tempo_ocr.py, seed 21, 40 pages, read with --glyph-unit and
      without): correct clean and photo each at most 2 pages below the run without.
Reported: pages 1-40 (development), the glyph evidence and the convention, the words.

    python scripts/d41b_verdict.py --out output/eval_d41b/verdict.json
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
    ap.add_argument("--t1-base", default="output/eval_d41b/t1_base.json")
    ap.add_argument("--t1-d41b", default="output/eval_d41b/t1_d41b.json")
    ap.add_argument("--guard-base", default="output/eval_d41b/tempo_ocr_base.json")
    ap.add_argument("--guard-d41b", default="output/eval_d41b/tempo_ocr_d41b.json")
    ap.add_argument("--truth", default="assets/benchmarks/rach2_tempo_marks.json")
    ap.add_argument("--out", default="output/eval_d41b/verdict.json")
    args = ap.parse_args()
    need = {"t1_base": args.t1_base, "t1_d41b": args.t1_d41b, "guard_base": args.guard_base, "guard_d41b": args.guard_d41b, "truth": args.truth}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    heading = [e["bpm"] for e in D["t1_d41b"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    heading_b = [e["bpm"] for e in D["t1_base"]["events"] if e["page"] == 1 and e["system"] == 0 and e.get("path") == "heading"]
    ca = {"heading_bpm": {"base": heading_b, "d41b": heading, "need": 132}, "ok": 132 in heading}
    hb, hd = D["t1_base"]["splits"]["d41b_held_out"], D["t1_d41b"]["splits"]["d41b_held_out"]
    truth_marks = {(m["page"], m["system"], m["text"]): m for m in D["truth"]["marks"]}
    unit_lost = 0
    for r in hb["mark_rows"]:
        m = truth_marks.get((r["page"], r["system"], r["text"]))
        if m and m["note_value"] == "half" and any(b == m["figure"] for b, _, _ in r["read"]):
            unit_lost += 1
    cb = {"marks": hd["marks"], "hit": {"base": hb["marks_hit"], "d41b": hd["marks_hit"], "need_at_least": hb["marks_hit"] + unit_lost},
          "base_unit_lost_readings": unit_lost,
          "wrong_bpm": {"base": hb["marks_read_wrong_bpm"], "d41b": hd["marks_read_wrong_bpm"]},
          "false_absolute": {"base": hb["false_absolute"], "d41b": hd["false_absolute"]},
          "rows_d41b": hd["mark_rows"], "rows_base": hb["mark_rows"], "false_d41b": hd["false_absolute_events"], "false_base": hb["false_absolute_events"]}
    cb["ok"] = (hd["marks_hit"] >= hb["marks_hit"] + unit_lost and hd["marks_read_wrong_bpm"] <= hb["marks_read_wrong_bpm"]
                and hd["false_absolute"] <= hb["false_absolute"])
    gb, gd = D["guard_base"], D["guard_d41b"]
    cc = {"clean_correct": {"base": gb["clean_correct"], "d41b": gd["clean_correct"], "need_at_least": gb["clean_correct"] - MAX_GUARD_DROP},
          "photo_correct": {"base": gb["photo_correct"], "d41b": gd["photo_correct"], "need_at_least": gb["photo_correct"] - MAX_GUARD_DROP},
          "n": gd["n"], "changed_rows": [{"text": a["text"], "meter": a.get("meter"), "expected": a["expected"], "base": a["clean"]["bpm"], "d41b": b["clean"]["bpm"]}
                                         for a, b in zip(gb["rows"], gd["rows"]) if a["clean"]["bpm"] != b["clean"]["bpm"]]}
    cc["ok"] = gd["clean_correct"] >= gb["clean_correct"] - MAX_GUARD_DROP and gd["photo_correct"] >= gb["photo_correct"] - MAX_GUARD_DROP
    dev_b, dev_d = D["t1_base"]["splits"]["d41b_development"], D["t1_d41b"]["splits"]["d41b_development"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    keys = ("marks", "marks_hit", "marks_read_wrong_bpm", "false_absolute", "words_hit", "words")
    out = {"design_iteration": "D41b", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_heading": ca, "b_T1_held_out_41_60": cb, "c_synthetic_headings_guard": cc},
           "also_reported": {"development_1_40": {"base": {k: dev_b[k] for k in keys}, "d41b": {k: dev_d[k] for k in keys},
                                                  "rows_d41b": dev_d["mark_rows"], "false_d41b": dev_d["false_absolute_events"]},
                             "glyphs": D["t1_d41b"].get("glyphs")},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"D41b verdict: (a) heading {heading_b} -> {heading} (need 132)  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 41-60: marks hit {cb['hit']['base']} -> {cb['hit']['d41b']} of {cb['marks']} (need >= {cb['hit']['need_at_least']}; base unit-lost {unit_lost}), "
          f"wrong bpm {cb['wrong_bpm']['base']} -> {cb['wrong_bpm']['d41b']}, false absolute {cb['false_absolute']['base']} -> {cb['false_absolute']['d41b']}  {'PASS' if cb['ok'] else 'FAIL'}")
    for r in hd["mark_rows"]:
        print(f"     p{r['page']} s{r['system']} {r['text']}: truth {r['truth_quarter_bpm']} read {r['read']}")
    for f in hd["false_absolute_events"]:
        print(f"     false: {f}")
    print(f" (c) synthetic headings: clean {cc['clean_correct']['base']} -> {cc['clean_correct']['d41b']}, photo {cc['photo_correct']['base']} -> {cc['photo_correct']['d41b']} of {cc['n']} "
          f"(at most -{MAX_GUARD_DROP}); changed rows {len(cc['changed_rows'])}  {'PASS' if cc['ok'] else 'FAIL'}")
    g = D["t1_d41b"].get("glyphs") or {}
    print(f" glyph convention {g.get('convention')} from {len(g.get('evidence') or [])} glyphs; development 1-40: marks {dev_b['marks_hit']} -> {dev_d['marks_hit']} of {dev_d['marks']}, "
          f"wrong {dev_b['marks_read_wrong_bpm']} -> {dev_d['marks_read_wrong_bpm']}, false {dev_b['false_absolute']} -> {dev_d['false_absolute']}")
    print("VERDICT:", "ADOPT D41b" if adopted else "KEEP the previous tempo unit")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
