"""D36b verdict - the D36 playback bundle WITHOUT the time-scaled bar repair. Rule written and committed before the run.

Why a second iteration. D36 (output/eval_d36/verdict.json) fixed the tempo - 25 tempo changes -> 3 and 17.7 % -> 0.0 % of
the time below 0.8 x the base tempo, every clause about tempo and tokens met - but failed its E1 guard: mean onset F1
0.8906 -> 0.8728 (bound 0.8806) while bar-level pitch F1 rose 0.9538 -> 0.9577. The one D36 change that moves onsets is
the time-scaled bar repair: stretching every event of a bar by target / d keeps all its notes (pitch F1 up) but moves
every onset after the misread one (onset F1 down at the 1/16 tolerance). It also barely reached what it was meant for
(piano gaps after the orchestra's entry 16 -> 14): the concerto's badly read piano bars are off by far more than a
quarter of the bar. The scaled repair is therefore OFF by default (omr/music/sync.py SCALE_REPAIRS = False, opt-in by
argument); a repair that corrects the one misread duration instead is the pre-named follow-up D36c.

D36b = D36 minus the scaled repair: fermata holds by majority of the sounding parts, printed tempo words above any staff,
the natural performance profile and the hall reverb for the demo WAV. The token stream is untouched.

The rule. Adopt D36b only if, on the Rachmaninoff pages 1-8 re-read with the baseline's reader, thresholds, page analysis
and flags (output/rach2/final_p1_8: runs/crnn_v7/best.pt, tie_rescoring_v7.json, --tempo 66 --condensed on):
  (a) tempo changes 25 -> at most 3 and the share of playing time below 0.8 x the base tempo 17.7 % -> at most 2 %;
  (b) continuity does not regress against the baseline (the repair policy is the baseline's): global silences of at
      least 0.5 s at most 10 and at most 26.7 s in all, part gaps of at least 1 s at most 122, piano gaps after the
      orchestra's first entry at most 16, the synchroniser's repairs at most 293 (all reported, none expected to move);
  (c) the exported part_tokens equal the baseline's token for token;
  (d) guard on E1 with the same reader and page analysis (base output/eval_d34/symphony.json): 48 of 48 parts end on
      time, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01;
  (e) guard on P1 and P2 clean (base output/eval_d34): staff-level SER identical, part-level SER rises by at most 0.1 pt.

    python scripts/d36b_verdict.py --out output/eval_d36b/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MAX_TEMPO_CHANGES, MAX_SLOW_SHARE = 3, 0.02
MAX_SILENCES, MAX_SILENCE_SECONDS, MAX_PART_GAPS, MAX_PIANO_GAPS_AFTER, MAX_REPAIRS = 10, 26.7, 122, 16, 293
MAX_F1_DROP, MAX_PART_SER_RISE = 0.01, 0.1 / 100


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", default="output/rach2/final_p1_8/smoothness_before.json")
    ap.add_argument("--after", default="output/eval_d36b/rach2/smoothness_after.json")
    ap.add_argument("--before-json", default="output/rach2/final_p1_8/score.json")
    ap.add_argument("--after-json", default="output/eval_d36b/rach2/score.json")
    ap.add_argument("--base-eval", default="output/eval_d34")
    ap.add_argument("--after-eval", default="output/eval_d36b")
    ap.add_argument("--out", default="output/eval_d36b/verdict.json")
    args = ap.parse_args()
    need = {"before": args.before, "after": args.after, "before_json": args.before_json, "after_json": args.after_json,
            "base_e1": f"{args.base_eval}/symphony.json", "after_e1": f"{args.after_eval}/symphony.json",
            "base_P1": f"{args.base_eval}/pages_clean.json", "after_P1": f"{args.after_eval}/pages_clean.json",
            "base_P2": f"{args.base_eval}/corpus_clean.json", "after_P2": f"{args.after_eval}/corpus_clean.json"}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    b, a = D["before"], D["after"]
    ca = {"tempo_changes": {"before": b["tempo"]["changes"], "after": a["tempo"]["changes"], "need_at_most": MAX_TEMPO_CHANGES},
          "share_below_0_8x": {"before": b["tempo"]["share_below_slow_factor"], "after": a["tempo"]["share_below_slow_factor"], "need_at_most": MAX_SLOW_SHARE},
          "fermatas": {"read": a["tempo"]["fermata_tokens_read"], "applied": ((D["after_json"].get("summary") or {}).get("fermatas") or {}).get("applied")}}
    ca["ok"] = a["tempo"]["changes"] <= MAX_TEMPO_CHANGES and a["tempo"]["share_below_slow_factor"] <= MAX_SLOW_SHARE
    aa = a.get("after_first_non_piano_onset") or {}
    cb = {"global_silences": {"before": b["continuity"]["global_silences_ge_0_5s"], "after": a["continuity"]["global_silences_ge_0_5s"], "need_at_most": MAX_SILENCES},
          "global_silence_seconds": {"before": b["continuity"]["global_silence_seconds"], "after": a["continuity"]["global_silence_seconds"], "need_at_most": MAX_SILENCE_SECONDS},
          "part_gaps_ge_1s": {"before": b["continuity"]["part_gaps_ge_1s_total"], "after": a["continuity"]["part_gaps_ge_1s_total"], "need_at_most": MAX_PART_GAPS},
          "piano_gaps_after_entry": {"before": (b.get("after_first_non_piano_onset") or {}).get("piano_part_gaps_ge_1s"), "after": aa.get("piano_part_gaps_ge_1s"), "need_at_most": MAX_PIANO_GAPS_AFTER},
          "system_repairs": {"before": b["continuity"]["system_repairs"], "after": a["continuity"]["system_repairs"], "need_at_most": MAX_REPAIRS}}
    cb["ok"] = (a["continuity"]["global_silences_ge_0_5s"] <= MAX_SILENCES and a["continuity"]["global_silence_seconds"] <= MAX_SILENCE_SECONDS
                and a["continuity"]["part_gaps_ge_1s_total"] <= MAX_PART_GAPS and (aa.get("piano_part_gaps_ge_1s") or 0) <= MAX_PIANO_GAPS_AFTER
                and (a["continuity"]["system_repairs"] or 0) <= MAX_REPAIRS)
    cc = {"part_tokens_identical": D["before_json"].get("part_tokens") == D["after_json"].get("part_tokens")}
    cc["ok"] = bool(cc["part_tokens_identical"])
    eb, ea = D["base_e1"]["symphony"], D["after_e1"]["symphony"]
    cd = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "after": ea["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "after": ea["mean_onset_f1"], "need_at_least": eb["mean_onset_f1"] - MAX_F1_DROP},
          "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "after": ea["mean_bar_pitch_f1"], "need_at_least": eb["mean_bar_pitch_f1"] - MAX_F1_DROP}}
    cd["ok"] = (ea["parts_ending_on_time"] == eb["parts_gt"] and ea["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_F1_DROP
                and ea["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    ce = {}
    for key in ("P1", "P2"):
        bb, aa2 = D[f"base_{key}"], D[f"after_{key}"]
        sb, sa = bb["staff_level"]["SER"], aa2["staff_level"]["SER"]
        pb, pa = (bb.get("part_level") or {}).get("SER"), (aa2.get("part_level") or {}).get("SER")
        ce[key] = {"staff_SER": {"base": sb, "after": sa}, "part_SER": {"base": pb, "after": pa}, "ok": abs(sa - sb) < 1e-12 and (pa is None or pb is None or pa <= pb + MAX_PART_SER_RISE)}
    ce["ok"] = all(v["ok"] for k, v in ce.items() if k != "ok")
    adopted = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"]
    out = {"design_iteration": "D36b", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_tempo": ca, "b_continuity_no_regression": cb, "c_tokens_untouched": cc, "d_E1_guard": cd, "e_page_guards": ce},
           "also_reported": {"performance_profile_wav": a.get("performance_profile"), "tempo_words": ((D["after_json"].get("summary") or {}).get("symphony") or {}).get("tempo_words"),
                             "articulation_short_share": {"before": b["articulation"]["share_notes_shorter_than_half_ioi"], "after": a["articulation"]["share_notes_shorter_than_half_ioi"]}},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D36b verdict: (a) tempo changes {ca['tempo_changes']['before']} -> {ca['tempo_changes']['after']} (<= 3); slow {100*ca['share_below_0_8x']['before']:.1f} -> {100*ca['share_below_0_8x']['after']:.1f} %; fermatas {ca['fermatas']}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) silences {cb['global_silences']['before']} -> {cb['global_silences']['after']}, {cb['global_silence_seconds']['before']} -> {cb['global_silence_seconds']['after']} s; part gaps {cb['part_gaps_ge_1s']['before']} -> {cb['part_gaps_ge_1s']['after']}; piano gaps after entry {cb['piano_gaps_after_entry']['before']} -> {cb['piano_gaps_after_entry']['after']}; repairs {cb['system_repairs']['before']} -> {cb['system_repairs']['after']}  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) tokens identical {cc['part_tokens_identical']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" (d) E1 parts {cd['parts_ending_on_time']['base']} -> {cd['parts_ending_on_time']['after']}, onset F1 {cd['mean_onset_f1']['base']} -> {cd['mean_onset_f1']['after']} (>= {cd['mean_onset_f1']['need_at_least']:.4f}), bar pitch {cd['mean_bar_pitch_f1']['base']} -> {cd['mean_bar_pitch_f1']['after']}  {'PASS' if cd['ok'] else 'FAIL'}")
    for key in ("P1", "P2"):
        v = ce[key]; print(f" (e) {key}: staff SER {100*v['staff_SER']['base']:.3f} -> {100*v['staff_SER']['after']:.3f} %, part SER {v['part_SER']['base']} -> {v['part_SER']['after']}  {'PASS' if v['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT D36b" if adopted else "KEEP the previous playback")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
