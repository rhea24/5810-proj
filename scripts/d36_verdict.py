"""D36 verdict - playback smoothness of a real orchestral score: the rule, written and committed BEFORE the change is
measured (design-record rule 8).

Where it comes from. The first listen to the Rachmaninoff read (output/rach2/final_p1_8, reader v7, D34 page
analysis) was judged lurching and choppy. scripts/playback_smoothness.py measured why (smoothness_before.json):
25 tempo changes between 66 and 36.7 bpm with 17.7 % of the playing time below 0.8 x the base tempo - every one a
fermata hold, from 19 fermata tokens the reader hallucinated on pages that print no fermata (one part's misread
fermata holds the whole ensemble, FERMATA_MULT 9/5); 293 bar repairs by the measure synchroniser (bars padded with
rests or trimmed when one misread duration makes a bar too short or too long), 10 stretches of at least 0.5 s where
no part sounds (26.2 s in all) and 122 gaps of at least 1 s inside parts; and a literal rendering (every note exactly
its written length, no pedal, no room).

The change (omr/music/timeline.py, sync.py, audio.py, studio.py / full.py): (1) in an ensemble a fermata holds the
shared tempo map only when at least half of the parts sounding at that onset carry one (a single part keeps its
own); (2) a bar whose length is off its target by at most a quarter of the target is time-scaled to the target
instead of padded or trimmed (the misread duration is absorbed, nothing is cut or silenced; larger deviations keep
the old repair); (3) printed tempo WORDS above any staff of a system (rit., rall., a tempo, piu / meno mosso) become
tempo changes, numbers only in the band above the first staff as before; (4) the demo rendering: the natural
performance profile and a concert-hall reverb for the WAV (evaluation paths render nothing). The token stream is
not touched.

The rule. Adopt D36 only if, on the Rachmaninoff pages 1-8 re-read with the SAME reader, tie thresholds, page
analysis and flags as the baseline run (output/rach2/final_p1_8: runs/crnn_v7/best.pt, tie_rescoring_v7.json,
--tempo 66 --condensed on), scored by scripts/playback_smoothness.py:
  (a) tempo changes 25 -> at most 3, and the share of playing time below 0.8 x the base tempo 17.7 % -> at most 2 %
      (these eight pages print no fermata);
  (b) stretches of at least 0.5 s with no part sounding 10 -> at most 4 and their total 26.2 s -> at most 8 s; gaps
      of at least 1 s inside parts 122 -> at most 61;
  (c) the exported part_tokens equal the baseline's token for token (the change is confined to timing and rendering);
  (d) guard on E1 with the same reader and page analysis (base output/eval_d34/symphony.json): 48 of 48 parts end on
      time, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01;
  (e) guard on P1 and P2 clean (base output/eval_d34): staff-level SER identical, part-level SER rises by at most
      0.1 points.
Also reported, not part of the rule: the synchroniser's repair counts, the fermata tokens read against the holds
applied, the printed tempo words found, and the performance profile and reverb used for the WAV.

AMENDMENT, written 2026-11-02 19:40 BEFORE the measurement was run (the implementation branch existed; nothing of it
had been measured on the eight pages). The baseline's own numbers show clause (b) measuring the wrong thing: all ten of
its global silences (26.2 s) lie inside the first 36.5 s, the piano introduction, where the reader produces almost no
notes because the bars are chords it cannot represent (a recogniser limit, D37's subject) - after the orchestra's first
entry the baseline has ZERO global silences - and the 122 part gaps count the genuine rests of winds and brass. No
timing change can fill unread bars, so (b) would fail for a cause outside this iteration. The amended clause:
  (b') after the first onset of a non-piano part (36.5 s in the baseline): global silences of at least 0.5 s stay at 0
       and the gaps of at least 1 s inside the PIANO parts (where misread durations make the synchroniser pad) fall
       from 16 to at most 8 (output/rach2/final_p1_8/smoothness_before.json, "after_first_non_piano_onset").
The verdict reports (b) as pre-registered AND (b'); D36 is adopted when (a), (b'), (c), (d) and (e) hold, and the
record states which of (b) / (b') carried the decision.

    python scripts/d36_verdict.py --out output/eval_d36/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("Also reported")[0].strip()
MAX_TEMPO_CHANGES = 3
MAX_SLOW_SHARE = 0.02
MAX_SILENCES = 4
MAX_SILENCE_SECONDS = 8.0
MAX_PART_GAPS = 61
MAX_SILENCES_AFTER_ENTRY = 0
MAX_PIANO_GAPS_AFTER_ENTRY = 8
MAX_F1_DROP = 0.01
MAX_PART_SER_RISE = 0.1 / 100


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--before", default="output/rach2/final_p1_8/smoothness_before.json")
    ap.add_argument("--after", default="output/eval_d36/rach2/smoothness_after.json")
    ap.add_argument("--before-json", default="output/rach2/final_p1_8/score.json")
    ap.add_argument("--after-json", default="output/eval_d36/rach2/score.json")
    ap.add_argument("--base-eval", default="output/eval_d34")
    ap.add_argument("--after-eval", default="output/eval_d36")
    ap.add_argument("--out", default="output/eval_d36/verdict.json")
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
          "fermata_tokens_read": {"before": b["tempo"]["fermata_tokens_read"], "after": a["tempo"]["fermata_tokens_read"]}}
    ca["ok"] = a["tempo"]["changes"] <= MAX_TEMPO_CHANGES and a["tempo"]["share_below_slow_factor"] <= MAX_SLOW_SHARE
    cb = {"global_silences": {"before": b["continuity"]["global_silences_ge_0_5s"], "after": a["continuity"]["global_silences_ge_0_5s"], "need_at_most": MAX_SILENCES},
          "global_silence_seconds": {"before": b["continuity"]["global_silence_seconds"], "after": a["continuity"]["global_silence_seconds"], "need_at_most": MAX_SILENCE_SECONDS},
          "part_gaps_ge_1s": {"before": b["continuity"]["part_gaps_ge_1s_total"], "after": a["continuity"]["part_gaps_ge_1s_total"], "need_at_most": MAX_PART_GAPS},
          "system_repairs_reported": {"before": b["continuity"]["system_repairs"], "after": a["continuity"]["system_repairs"]}}
    cb["ok"] = (a["continuity"]["global_silences_ge_0_5s"] <= MAX_SILENCES and a["continuity"]["global_silence_seconds"] <= MAX_SILENCE_SECONDS
                and a["continuity"]["part_gaps_ge_1s_total"] <= MAX_PART_GAPS)
    ab, aa = b.get("after_first_non_piano_onset") or {}, a.get("after_first_non_piano_onset") or {}
    cb2 = {"first_non_piano_onset_s": {"before": ab.get("first_non_piano_onset_s"), "after": aa.get("first_non_piano_onset_s")},
           "global_silences_after_entry": {"before": ab.get("global_silences_ge_0_5s"), "after": aa.get("global_silences_ge_0_5s"), "need_at_most": MAX_SILENCES_AFTER_ENTRY},
           "piano_part_gaps_after_entry": {"before": ab.get("piano_part_gaps_ge_1s"), "after": aa.get("piano_part_gaps_ge_1s"), "need_at_most": MAX_PIANO_GAPS_AFTER_ENTRY},
           "all_part_gaps_after_entry_reported": {"before": ab.get("part_gaps_ge_1s_total"), "after": aa.get("part_gaps_ge_1s_total")}}
    cb2["ok"] = (aa.get("global_silences_ge_0_5s") is not None and aa["global_silences_ge_0_5s"] <= MAX_SILENCES_AFTER_ENTRY
                 and aa.get("piano_part_gaps_ge_1s") is not None and aa["piano_part_gaps_ge_1s"] <= MAX_PIANO_GAPS_AFTER_ENTRY)
    tb, ta = D["before_json"].get("part_tokens"), D["after_json"].get("part_tokens")
    cc = {"part_tokens_identical": tb == ta, "parts": (len(tb or []), len(ta or []))}
    cc["ok"] = bool(cc["part_tokens_identical"])
    eb, ea = D["base_e1"]["symphony"], D["after_e1"]["symphony"]
    cd = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "after": ea["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "after": ea["mean_onset_f1"], "need_at_least": eb["mean_onset_f1"] - MAX_F1_DROP},
          "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "after": ea["mean_bar_pitch_f1"], "need_at_least": eb["mean_bar_pitch_f1"] - MAX_F1_DROP}}
    cd["ok"] = (ea["parts_ending_on_time"] == eb["parts_gt"] and ea["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_F1_DROP
                and ea["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    ce = {}
    for key in ("P1", "P2"):
        bb, aa = D[f"base_{key}"], D[f"after_{key}"]
        sb, sa = bb["staff_level"]["SER"], aa["staff_level"]["SER"]
        pb, pa = (bb.get("part_level") or {}).get("SER"), (aa.get("part_level") or {}).get("SER")
        ok = abs(sa - sb) < 1e-12 and (pa is None or pb is None or pa <= pb + MAX_PART_SER_RISE)
        ce[key] = {"staff_SER": {"base": sb, "after": sa}, "part_SER": {"base": pb, "after": pa, "need_at_most": None if pb is None else pb + MAX_PART_SER_RISE}, "ok": ok}
    ce["ok"] = all(v["ok"] for k, v in ce.items() if k != "ok")
    adopted_as_preregistered = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"]
    adopted = ca["ok"] and cb2["ok"] and cc["ok"] and cd["ok"] and ce["ok"]
    out = {"design_iteration": "D36", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "adopted_as_preregistered_clause_b": adopted_as_preregistered,
           "decision_carried_by": "b as pre-registered" if adopted_as_preregistered else ("b' (the amendment)" if adopted else "neither"),
           "clauses": {"a_tempo": ca, "b_continuity": cb, "b_prime_continuity_after_entry": cb2, "c_tokens_untouched": cc, "d_E1_guard": cd, "e_page_guards": ce},
           "also_reported": {"performance_profile": {"before": b.get("performance_profile"), "after": a.get("performance_profile")},
                             "articulation_short_share": {"before": b["articulation"]["share_notes_shorter_than_half_ioi"], "after": a["articulation"]["share_notes_shorter_than_half_ioi"]}},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D36 verdict: (a) tempo changes {ca['tempo_changes']['before']} -> {ca['tempo_changes']['after']} (<= {MAX_TEMPO_CHANGES}); slow share {100*ca['share_below_0_8x']['before']:.1f} -> {100*ca['share_below_0_8x']['after']:.1f} % (<= 2)  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) silences {cb['global_silences']['before']} -> {cb['global_silences']['after']} (<= {MAX_SILENCES}), {cb['global_silence_seconds']['before']} -> {cb['global_silence_seconds']['after']} s (<= {MAX_SILENCE_SECONDS}); part gaps {cb['part_gaps_ge_1s']['before']} -> {cb['part_gaps_ge_1s']['after']} (<= {MAX_PART_GAPS}); repairs {cb['system_repairs_reported']}  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (b') after the orchestra enters ({cb2['first_non_piano_onset_s']['before']} -> {cb2['first_non_piano_onset_s']['after']} s): silences {cb2['global_silences_after_entry']['before']} -> {cb2['global_silences_after_entry']['after']} (<= {MAX_SILENCES_AFTER_ENTRY}); piano gaps {cb2['piano_part_gaps_after_entry']['before']} -> {cb2['piano_part_gaps_after_entry']['after']} (<= {MAX_PIANO_GAPS_AFTER_ENTRY}); all gaps {cb2['all_part_gaps_after_entry_reported']}  {'PASS' if cb2['ok'] else 'FAIL'}")
    print(f" (c) part_tokens identical: {cc['part_tokens_identical']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" (d) E1 parts {cd['parts_ending_on_time']['base']} -> {cd['parts_ending_on_time']['after']}, onset F1 {cd['mean_onset_f1']['base']} -> {cd['mean_onset_f1']['after']}, bar pitch {cd['mean_bar_pitch_f1']['base']} -> {cd['mean_bar_pitch_f1']['after']}  {'PASS' if cd['ok'] else 'FAIL'}")
    for key in ("P1", "P2"):
        v = ce[key]
        print(f" (e) {key}: staff SER {100*v['staff_SER']['base']:.3f} -> {100*v['staff_SER']['after']:.3f} %, part SER {v['part_SER']['base']} -> {v['part_SER']['after']}  {'PASS' if v['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT D36" if adopted else "KEEP the previous playback", "| decision carried by:", out["decision_carried_by"],
          "| as pre-registered (clause b):", "ADOPT" if adopted_as_preregistered else "KEEP")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
