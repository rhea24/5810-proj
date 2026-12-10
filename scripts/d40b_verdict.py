"""D40b verdict - D40's change measured again on eight unread pages, its no-collateral guard stated on the music. Rule written
and committed before the run.

Why a second measurement. D40 (output/eval_d40/verdict.json) met its tempo clause - the 16-page read's share of time below
0.8x the base tempo 34.2 -> 0.8 %, tempo changes 11 -> 10, no bare-number metronome change left - and its E1 guard, but
failed clause (b), "the exported tokens identical once tempo-N tokens are set aside", on one token: the oboe's part lost a
re-stated keySignature-EbM whose value was already in force. The removed tempo-41 token had sat in front of that staff's
clef and key, and merge_part_tokens only drops an unchanged clef / key / time signature at the head of a continuation
staff, so the tempo token had kept the redundant key. The music is the same: with tempo tokens set aside and every state
token that repeats the state in force dropped, the 17 parts of the two reads are identical, and so are their parsed
notes, rests and durations (checked after D40's measurement, on pages 1-16).

DISCLOSED: clause (b) below is restated after D40's measurement, knowing that pages 1-16 pass it. The new evidence is
pages 17-24 of the concerto, which no code has read before this chain; both reads cover pages 1-24, so the comparison on
pages 17-24 is the part not known in advance. D40's KEEP stands in the record; D40b is the adoption decision.

The code is D40's (4552477) with an ablation switch: OMR_SYMPHONY_ABLATION=later_bare_number restores the earlier reading
of a bare figure above a later system. The chain reads pages 1-24 twice, with the D40 code (the default) and with the
switch (the base).

The rule. Adopt D40b (= D40's change) only if, on pages 1-24 read with reader v8, tie_rescoring_v8.json, --tempo 66
--condensed on:
  (a) the D40b read has no bare-number metronome change (a tempo change of source "metronome" whose OCR text has no "=",
      ":", note-glyph letter or M.M.); every tempo change of the base read that the D40b read lacks is such a bare-number
      reading; the share of the playing time below 0.8x the base tempo is not larger than the base read's (the tempo words
      and both shares reported);
  (b) the read is otherwise the base's: the staff -> instrument assignments identical on all 24 pages, and per part the
      canonical token stream - tempo-N tokens set aside, a clef / key / time-signature token dropped when it repeats the
      value in force - identical;
  (c) guard on E1: D40's measurement with the same code path (output/eval_d40/symphony.json against
      output/addons/symphony_final_versions/v8.json: 48 of 48, onset and bar-level pitch F1 within 0.01) - cited, not re-run.

    python scripts/d40b_verdict.py --out output/eval_d40b/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MAX_F1_DROP = 0.01
STATE = ("clef-", "keySignature-", "timeSignature-")


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def canon(tokens):
    out, state = [], {}
    for t in tokens:
        if t.startswith("tempo-"):
            continue
        k = next((p for p in STATE if t.startswith(p)), None)
        if k:
            if state.get(k) == t:
                continue
            state[k] = t
        out.append(t)
    return out


def is_bare(change):
    return change.get("source") == "metronome" and not re.search(r"[=:]|[qhe]\s*\.?\s*\d|m\.?\s*m", str(change.get("ocr", "")).lower())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--after-json", default="output/eval_d40b/rach2_d40/score.json")
    ap.add_argument("--base-json", default="output/eval_d40b/rach2_base/score.json")
    ap.add_argument("--smooth-after", default="output/eval_d40b/rach2_d40/smoothness.json")
    ap.add_argument("--smooth-base", default="output/eval_d40b/rach2_base/smoothness.json")
    ap.add_argument("--e1-after", default="output/eval_d40/symphony.json")
    ap.add_argument("--e1-base", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--out", default="output/eval_d40b/verdict.json")
    args = ap.parse_args()
    need = {"after_json": args.after_json, "base_json": args.base_json, "smooth_after": args.smooth_after, "smooth_base": args.smooth_base,
            "e1_after": args.e1_after, "e1_base": args.e1_base}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    sym_a = (D["after_json"].get("summary") or {}).get("symphony", {})
    sym_b = (D["base_json"].get("summary") or {}).get("symphony", {})
    ch_a, ch_b = sym_a.get("tempo_changes") or [], sym_b.get("tempo_changes") or []
    key = lambda c: (c.get("page"), c.get("system"), c.get("bpm"))
    dropped = [c for c in ch_b if key(c) not in {key(x) for x in ch_a}]
    bare_after = [c for c in ch_a if is_bare(c)]
    sa, sb = D["smooth_after"], D["smooth_base"]
    ca = {"tempo_changes_base": ch_b, "tempo_changes_after": ch_a, "dropped": dropped, "dropped_all_bare": all(is_bare(c) for c in dropped),
          "bare_after": bare_after,
          "share_below_0_8x": {"base": sb["tempo"]["share_below_slow_factor"], "after": sa["tempo"]["share_below_slow_factor"]},
          "changes": {"base": sb["tempo"]["changes"], "after": sa["tempo"]["changes"]},
          "duration_s": {"base": sb.get("duration_s"), "after": sa.get("duration_s")},
          "tempo_words_after": [(w.get("page"), w.get("bar"), w.get("word")) for w in sym_a.get("tempo_words") or []]}
    ca["ok"] = (not bare_after) and ca["dropped_all_bare"] and sa["tempo"]["share_below_slow_factor"] <= sb["tempo"]["share_below_slow_factor"] + 1e-9
    asg_a = [(a["page"], a["system"], a["roster"]) for a in sym_a.get("assignments", [])]
    asg_b = [(a["page"], a["system"], a["roster"]) for a in sym_b.get("assignments", [])]
    pa, pb = D["after_json"].get("part_tokens") or [], D["base_json"].get("part_tokens") or []
    per_part = [canon(x) == canon(y) for x, y in zip(pa, pb)]
    raw_equal = [[t for t in x if not t.startswith("tempo-")] == [t for t in y if not t.startswith("tempo-")] for x, y in zip(pa, pb)]
    pages_a = len(D["after_json"].get("pages") or [])
    cb = {"pages": pages_a, "assignments_identical": asg_a == asg_b, "systems": len(asg_a),
          "canonical_streams_identical": all(per_part) and len(pa) == len(pb), "parts_identical": sum(per_part), "of": len(per_part),
          "raw_streams_identical_without_tempo": sum(raw_equal)}
    cb["ok"] = bool(cb["assignments_identical"] and cb["canonical_streams_identical"])
    eb, ea = D["e1_base"]["symphony"], D["e1_after"]["symphony"]
    cc = {"source": args.e1_after, "parts_ending_on_time": {"base": eb["parts_ending_on_time"], "after": ea["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "after": ea["mean_onset_f1"]}, "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "after": ea["mean_bar_pitch_f1"]}}
    cc["ok"] = (ea["parts_ending_on_time"] == eb["parts_gt"] and ea["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_F1_DROP
                and ea["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D40b", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_tempo": ca, "b_otherwise_base_on_the_music": cb, "c_E1_guard_cited": cc},
           "also_reported": {"repairs": {"base": sb["continuity"]["system_repairs"], "after": sa["continuity"]["system_repairs"]},
                             "global_silences": {"base": sb["continuity"]["global_silences_ge_0_5s"], "after": sa["continuity"]["global_silences_ge_0_5s"]},
                             "fermatas": {"base": (D["base_json"].get("summary") or {}).get("fermatas"), "after": (D["after_json"].get("summary") or {}).get("fermatas")}},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D40b verdict: (a) tempo changes base {[(c['page'], c['bpm'], c['source'], c.get('ocr')) for c in ch_b]} -> after {[(c['page'], c['bpm'], c['source'], c.get('ocr')) for c in ch_a]}; "
          f"dropped all bare {ca['dropped_all_bare']}, bare after {len(bare_after)}; slow share {100*ca['share_below_0_8x']['base']:.1f} -> {100*ca['share_below_0_8x']['after']:.1f} %; "
          f"changes {ca['changes']['base']} -> {ca['changes']['after']}; duration {ca['duration_s']}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) {pages_a} pages, {cb['systems']} systems: assignments identical {cb['assignments_identical']}; canonical streams identical {cb['parts_identical']} of {cb['of']} "
          f"(raw without tempo {cb['raw_streams_identical_without_tempo']})  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) E1 (cited {args.e1_after}): parts {cc['parts_ending_on_time']['base']} -> {cc['parts_ending_on_time']['after']}, onset F1 {cc['mean_onset_f1']['base']} -> {cc['mean_onset_f1']['after']}, "
          f"bar pitch {cc['mean_bar_pitch_f1']['base']} -> {cc['mean_bar_pitch_f1']['after']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" also: tempo words {ca['tempo_words_after']}; repairs {out['also_reported']['repairs']}; silences {out['also_reported']['global_silences']}")
    print("VERDICT:", "ADOPT D40b" if adopted else "KEEP the previous tempo reading")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
