"""D40 verdict - a bare number above a later system is not a tempo change. Rule written and committed before the run.

What D39's chain reported under its clause (f) (output/eval_d39/rach2_d39/smoothness.json, score.json): the 16-page read of
the concerto spent 34.3 % of its 665 s below 0.8x the base tempo, with 11 tempo changes, and the cause is one entry of
summary.symphony.tempo_changes - a metronome reading of 41 at page 13's first system (source "metronome", OCR text "41"),
where the page prints no metronome mark; from there to the end the ensemble played at 41 instead of 66. The parser's last
resort, "a lone 2-3 digit number in the tempo band is a metronome mark whose note glyph OCR could not read", is right on
the score's tempo heading (D15's tempo OCR, 35 of 40) and wrong on a later system, where such a figure is a rehearsal or bar
number. The tempo words read on the way (rit. and a tempo at bars 7-8, 87-88, 100-101, 112) are the printed ones.

The change: parse_tempo_text and detect_tempo take bare_number (default True, the tempo heading's behaviour); the
condensed-score loop passes False for every later system, so a later tempo change needs a note glyph or "=" before the
number, "M.M.", or a tempo word. Nothing else moves: the token stream, the alignment and the performance profile are D39's.

The rule. Adopt D40 only if, on pages 1-16 re-read with reader v8, tie_rescoring_v8.json, --tempo 66 --condensed on (the read
of output/eval_d39/rach2_d39 repeated with the D40 code):
  (a) the share of the playing time below 0.8x the base tempo falls from 34.3 % to at most 2 %, tempo changes from 11 to at
      most 10, and no entry of summary.symphony.tempo_changes has source "metronome" without "=" or a glyph letter in its OCR
      text (the tempo words are reported);
  (b) the read is otherwise D39's: the staff -> instrument assignments identical (R1-A 264 of 265 on the 28 scored systems)
      and the exported part_tokens identical once tempo-N tokens are set aside;
  (c) guard on E1 (base output/addons/symphony_final_versions/v8.json; its printed marks are "q = N" and tempo words): 48 of
      48 parts end on time, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01.

    python scripts/d40_verdict.py --out output/eval_d40/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MAX_SLOW_SHARE, MAX_TEMPO_CHANGES, MAX_F1_DROP = 0.02, 10, 0.01


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def strip_tempo(tokens):
    return [t for t in tokens if not t.startswith("tempo-")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--after-json", default="output/eval_d40/rach2/score.json")
    ap.add_argument("--base-json", default="output/eval_d39/rach2_d39/score.json")
    ap.add_argument("--smooth-after", default="output/eval_d40/rach2/smoothness.json")
    ap.add_argument("--smooth-base", default="output/eval_d39/rach2_d39/smoothness.json")
    ap.add_argument("--assign-after", default="output/eval_d40/assign_after.json")
    ap.add_argument("--assign-base", default="output/eval_d39/assign_d39.json")
    ap.add_argument("--e1-after", default="output/eval_d40/symphony.json")
    ap.add_argument("--e1-base", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--out", default="output/eval_d40/verdict.json")
    args = ap.parse_args()
    need = {"after_json": args.after_json, "base_json": args.base_json, "smooth_after": args.smooth_after, "smooth_base": args.smooth_base,
            "assign_after": args.assign_after, "assign_base": args.assign_base, "e1_after": args.e1_after, "e1_base": args.e1_base}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    sa, sb = D["smooth_after"], D["smooth_base"]
    changes = (D["after_json"].get("summary") or {}).get("symphony", {}).get("tempo_changes") or []
    bare = [c for c in changes if c.get("source") == "metronome" and not re.search(r"[=:]|[qhe]\s*\.?\s*\d|m\.?\s*m", str(c.get("ocr", "")).lower())]
    ca = {"share_below_0_8x": {"base": sb["tempo"]["share_below_slow_factor"], "after": sa["tempo"]["share_below_slow_factor"], "need_at_most": MAX_SLOW_SHARE},
          "tempo_changes": {"base": sb["tempo"]["changes"], "after": sa["tempo"]["changes"], "need_at_most": MAX_TEMPO_CHANGES},
          "metronome_changes_after": changes, "bare_number_changes_after": bare,
          "tempo_words_after": [(w.get("page"), w.get("bar"), w.get("word")) for w in (D["after_json"].get("summary") or {}).get("symphony", {}).get("tempo_words") or []],
          "duration_s": {"base": sb.get("duration_s"), "after": sa.get("duration_s")}}
    ca["ok"] = sa["tempo"]["share_below_slow_factor"] <= MAX_SLOW_SHARE and sa["tempo"]["changes"] <= MAX_TEMPO_CHANGES and not bare
    aa, ab = D["assign_after"], D["assign_base"]
    asg_a = [(a["page"], a["system"], a["roster"]) for a in (D["after_json"].get("summary") or {}).get("symphony", {}).get("assignments", [])]
    asg_b = [(a["page"], a["system"], a["roster"]) for a in (D["base_json"].get("summary") or {}).get("symphony", {}).get("assignments", [])]
    ta = [strip_tempo(p) for p in D["after_json"].get("part_tokens") or []]
    tb = [strip_tempo(p) for p in D["base_json"].get("part_tokens") or []]
    cb = {"assignments_identical": asg_a == asg_b, "R1A": {"base": aa["totals"].get("correct"), "after": ab["totals"].get("correct"), "of": ab["totals"].get("staves")},
          "part_tokens_identical_without_tempo": ta == tb,
          "tempo_tokens": {"base": sum(1 for p in D["base_json"].get("part_tokens") or [] for t in p if t.startswith("tempo-")),
                           "after": sum(1 for p in D["after_json"].get("part_tokens") or [] for t in p if t.startswith("tempo-"))}}
    cb["ok"] = bool(cb["assignments_identical"] and cb["part_tokens_identical_without_tempo"])
    eb, ea = D["e1_base"]["symphony"], D["e1_after"]["symphony"]
    cc = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "after": ea["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "after": ea["mean_onset_f1"], "need_at_least": round(eb["mean_onset_f1"] - MAX_F1_DROP, 4)},
          "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "after": ea["mean_bar_pitch_f1"], "need_at_least": round(eb["mean_bar_pitch_f1"] - MAX_F1_DROP, 4)},
          "assign_acc": {"base": eb["assign_acc"], "after": ea["assign_acc"]}}
    cc["ok"] = (ea["parts_ending_on_time"] == eb["parts_gt"] and ea["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_F1_DROP
                and ea["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D40", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_tempo": ca, "b_otherwise_D39": cb, "c_E1_guard": cc},
           "also_reported": {"repairs": {"base": sb["continuity"]["system_repairs"], "after": sa["continuity"]["system_repairs"]},
                             "global_silences": {"base": sb["continuity"]["global_silences_ge_0_5s"], "after": sa["continuity"]["global_silences_ge_0_5s"]},
                             "fermatas": {"base": (D["base_json"].get("summary") or {}).get("fermatas"), "after": (D["after_json"].get("summary") or {}).get("fermatas")}},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D40 verdict: (a) slow share {100*ca['share_below_0_8x']['base']:.1f} -> {100*ca['share_below_0_8x']['after']:.1f} % (<= 2), tempo changes {ca['tempo_changes']['base']} -> {ca['tempo_changes']['after']} (<= 10), "
          f"bare-number metronome changes after: {len(bare)}; tempo words {ca['tempo_words_after']}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) assignments identical {cb['assignments_identical']}, R1-A {cb['R1A']}, tokens identical without tempo {cb['part_tokens_identical_without_tempo']}, tempo tokens {cb['tempo_tokens']}  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) E1 parts {cc['parts_ending_on_time']['base']} -> {cc['parts_ending_on_time']['after']}, onset F1 {cc['mean_onset_f1']['base']} -> {cc['mean_onset_f1']['after']}, bar pitch {cc['mean_bar_pitch_f1']['base']} -> {cc['mean_bar_pitch_f1']['after']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" also: duration {ca['duration_s']}, repairs {out['also_reported']['repairs']}, silences {out['also_reported']['global_silences']}")
    print("VERDICT:", "ADOPT D40" if adopted else "KEEP the previous tempo reading")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
