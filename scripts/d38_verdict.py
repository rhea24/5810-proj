"""D38 verdict - the condensed-score alignment learns the braces. Rule written and committed before the held-out run.

What went wrong. The v8 read of the concerto pages 1-8 (output/rach2/v8_d36b_p1_8) put the piano's two staves on the
trombone slots from page 2 on: the piano had 118 + 18 notes (the v7 read: 340 + 283) and the viola none. The staff ->
instrument alignment (omr/inference/symphony.py align_staves) scored a staff against a roster entry by clef, key and
register alone; v8 reads page 1's resting trombone and viola staves with a treble clef, the register of a resting staff
is unknown, and the one-sided register term let an entry with no register beat one whose register matched. The braces
the page analysis detects (13 of 15 systems) were never consulted. On the development pages 2-4 of the new benchmark
R1-A (assets/benchmarks/real_score_assignments.json, typed from the page images) the v8 read had 22 of 53 staves right
and the piano pair wrong in all six systems (output/eval_d38/assign_base.json).

The change (OMR_D38_BRACES / OMR_SYMPHONY_ABLATION switch each part off for the ablations):
  1. align_staves takes the system's brace pairs and the roster's grand-staff pairs (adjacent roster entries sharing
     the group tag that _apply_braces gives the roster page's braced staves): a braced pair placed exactly on a grand
     staff earns PAIR_BONUS 3.0, a braced pair split or placed elsewhere pays PAIR_BREAK 2.0 - soft, nothing forbidden;
  2. the register term of pair_score is symmetric (+0.5 at a matching register, 0 an octave off, -0.5 two octaves off);
  3. detect_braces spans its band over the system's lower-quartile and median staff starts as well as the pair's own
     (a staff start is extended left by a spacing or two where brace or bracket ink merges with the lines and
     trimmed right without bound where a clef cuts them), keeps pieces reaching 0.3 spacings left of the staff start
     (was 1.0), and asks the bulging rows - thin ink, left of the stroke's rightmost column - to form one continuous
     run over half the pair's height reaching both staves. On the eight pages the D34 detector found 11 of 15 piano
     braces and 5 spurious ones, D38 15 and 0. DISCLOSED: that comparison, and therefore the detector's tuning (the
     band reference went from the pair's start to the median, then to the quartile, then to both, after the misses
     on pages 4, 6 and 7), used the piano positions of all eight pages, the held-out pages among them; the held-out
     claim below is about the alignment given the braces, not about the detector's recall.

The rule. Adopt D38 only if, on the concerto pages 1-8 re-read with reader v8, tie_rescoring_v8.json, --tempo 66
--condensed on (the read of output/rach2/v8_d36b_p1_8 repeated with the D38 code):
  (a) R1-A on the held-out pages 5-8 (8 systems, 81 staves, read once): per-staff assignment accuracy at least 0.95
      and the piano pair on the piano slots in all 8 systems (the development pages 2-4 are reported: base 22 of 53,
      piano 0 of 6);
  (b) playback does not regress: tempo changes at most 3 and at most 2 % of the playing time below 0.8 x the base
      tempo (D36b's numbers on the v8 read: 3 and 0.0 %); the synchroniser's repairs, the global silences and the
      piano gaps after the orchestra's entry are reported, as are the note counts of the piano parts;
  (c) guard on E1 (base output/addons/symphony_final_versions/v8.json): 48 of 48 parts end on time, staff -> part
      assignment accuracy at least 0.99 (base 1.0), mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01;
  (d) guard on P1 and P2, clean and photo (base output/eval_v8): staff-level SER identical, part-level SER rises by
      at most 0.1 pt (the brace detector decides which staves form a piano part);
  (e) R1 layout (base output/real_score_pages/rach2_after_d34.json): every page's layout still exact.

    python scripts/d38_verdict.py --out output/eval_d38/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MIN_HELDOUT_ACC, MAX_TEMPO_CHANGES, MAX_SLOW_SHARE = 0.95, 3, 0.02
MIN_ASSIGN_ACC, MAX_F1_DROP, MAX_PART_SER_RISE = 0.99, 0.01, 0.1 / 100
PIANO = (10, 11)


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def piano_notes(score):
    toks = score.get("part_tokens") or []
    return [sum(1 for t in toks[i] if t.startswith("note-")) if i < len(toks) else None for i in PIANO]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--after-json", default="output/eval_d38/rach2/score.json")
    ap.add_argument("--base-json", default="output/rach2/v8_d36b_p1_8/score.json")
    ap.add_argument("--v7-json", default="output/rach2/final_p1_8/score.json")
    ap.add_argument("--assign-after", default="output/eval_d38/assign_after.json")
    ap.add_argument("--assign-base", default="output/eval_d38/assign_base.json")
    ap.add_argument("--smooth-after", default="output/eval_d38/rach2/smoothness_after.json")
    ap.add_argument("--smooth-base", default="output/eval_d38/smoothness_base.json")
    ap.add_argument("--e1-after", default="output/eval_d38/symphony.json")
    ap.add_argument("--e1-base", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--pages-after", default="output/eval_d38")
    ap.add_argument("--pages-base", default="output/eval_v8")
    ap.add_argument("--layout-after", default="output/eval_d38/real_score_pages.json")
    ap.add_argument("--layout-base", default="output/real_score_pages/rach2_after_d34.json")
    ap.add_argument("--out", default="output/eval_d38/verdict.json")
    args = ap.parse_args()
    need = {"after_json": args.after_json, "base_json": args.base_json, "assign_after": args.assign_after, "assign_base": args.assign_base,
            "smooth_after": args.smooth_after, "smooth_base": args.smooth_base, "e1_after": args.e1_after, "e1_base": args.e1_base,
            "layout_after": args.layout_after, "layout_base": args.layout_base}
    for key in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
        need[f"after_{key}"] = f"{args.pages_after}/{key}.json"
        need[f"base_{key}"] = f"{args.pages_base}/{key}.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    v7 = J(args.v7_json)
    ho_a, ho_b = D["assign_after"]["splits"].get("held_out", {}), D["assign_base"]["splits"].get("held_out", {})
    dv_a, dv_b = D["assign_after"]["splits"].get("development", {}), D["assign_base"]["splits"].get("development", {})
    ca = {"held_out": {"base": {k: ho_b.get(k) for k in ("accuracy", "correct", "staves", "systems_exact", "systems", "piano_pairs_right", "piano_systems")},
                       "after": {k: ho_a.get(k) for k in ("accuracy", "correct", "staves", "systems_exact", "systems", "piano_pairs_right", "piano_systems")},
                       "need_accuracy_at_least": MIN_HELDOUT_ACC, "need_piano_pairs": ho_a.get("piano_systems")},
          "development": {"base": {k: dv_b.get(k) for k in ("accuracy", "correct", "staves", "piano_pairs_right", "piano_systems")},
                          "after": {k: dv_a.get(k) for k in ("accuracy", "correct", "staves", "piano_pairs_right", "piano_systems")}}}
    ca["ok"] = bool(ho_a and ho_a.get("accuracy") is not None and ho_a["accuracy"] >= MIN_HELDOUT_ACC
                    and ho_a.get("piano_pairs_right") == ho_a.get("piano_systems") and (ho_a.get("piano_systems") or 0) > 0)
    sa, sb = D["smooth_after"], D["smooth_base"]
    cb = {"tempo_changes": {"base": sb["tempo"]["changes"], "after": sa["tempo"]["changes"], "need_at_most": MAX_TEMPO_CHANGES},
          "share_below_0_8x": {"base": sb["tempo"]["share_below_slow_factor"], "after": sa["tempo"]["share_below_slow_factor"], "need_at_most": MAX_SLOW_SHARE},
          "system_repairs": {"base": sb["continuity"]["system_repairs"], "after": sa["continuity"]["system_repairs"]},
          "global_silences": {"base": sb["continuity"]["global_silences_ge_0_5s"], "after": sa["continuity"]["global_silences_ge_0_5s"]},
          "piano_gaps_after_entry": {"base": (sb.get("after_first_non_piano_onset") or {}).get("piano_part_gaps_ge_1s"),
                                     "after": (sa.get("after_first_non_piano_onset") or {}).get("piano_part_gaps_ge_1s")},
          "piano_note_tokens": {"v7_read": piano_notes(v7) if v7 else None, "base": piano_notes(D["base_json"]), "after": piano_notes(D["after_json"])}}
    cb["ok"] = sa["tempo"]["changes"] <= MAX_TEMPO_CHANGES and sa["tempo"]["share_below_slow_factor"] <= MAX_SLOW_SHARE
    eb, ea = D["e1_base"]["symphony"], D["e1_after"]["symphony"]
    cc = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "after": ea["parts_ending_on_time"], "need": eb["parts_gt"]},
          "assign_acc": {"base": eb["assign_acc"], "after": ea["assign_acc"], "need_at_least": MIN_ASSIGN_ACC},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "after": ea["mean_onset_f1"], "need_at_least": round(eb["mean_onset_f1"] - MAX_F1_DROP, 4)},
          "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "after": ea["mean_bar_pitch_f1"], "need_at_least": round(eb["mean_bar_pitch_f1"] - MAX_F1_DROP, 4)}}
    cc["ok"] = (ea["parts_ending_on_time"] == eb["parts_gt"] and ea["assign_acc"] >= MIN_ASSIGN_ACC
                and ea["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_F1_DROP and ea["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_F1_DROP)
    cd = {}
    for key in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
        bb, aa = D[f"base_{key}"], D[f"after_{key}"]
        sb_, sa_ = bb["staff_level"]["SER"], aa["staff_level"]["SER"]
        pb, pa = (bb.get("part_level") or {}).get("SER"), (aa.get("part_level") or {}).get("SER")
        cd[key] = {"staff_SER": {"base": sb_, "after": sa_}, "part_SER": {"base": pb, "after": pa},
                   "ok": abs(sa_ - sb_) < 1e-12 and (pa is None or pb is None or pa <= pb + MAX_PART_SER_RISE)}
    cd["ok"] = all(v["ok"] for k, v in cd.items() if k != "ok")
    lb, la = D["layout_base"], D["layout_after"]
    def _layout(d):
        s = d.get("summary") or d
        n = s.get("n_pages")
        if n is None:
            rows = d.get("rows") or (d.get("pages") if isinstance(d.get("pages"), list) else None) or []
            n = len(rows)
        return s.get("layout_exact"), n
    ce = {"layout_exact": {"base": _layout(lb), "after": _layout(la)}}
    ce["ok"] = _layout(la)[0] is not None and _layout(la)[0] == _layout(la)[1] and _layout(la)[0] >= (_layout(lb)[0] or 0)
    adopted = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"]
    out = {"design_iteration": "D38", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "post_run_note": "clause (e)'s parser read the layout file's per-page rows as the page count and reported KEEP on the first run "
                            "(runs/d38_eval.log 22:49); fixed after the run with no threshold or clause changed and re-run on the same files",
           "clauses": {"a_R1A_assignment": ca, "b_playback": cb, "c_E1_guard": cc, "d_page_guards": cd, "e_R1_layout": ce},
           "also_reported": {"assignments_after": [(a["page"], a["system"], a["roster"]) for a in (D["after_json"].get("summary") or {}).get("symphony", {}).get("assignments", [])],
                             "braces_after": [(k, p.get("braces")) for k, p in enumerate(D["after_json"].get("pages") or [])]},
           "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    h = ca["held_out"]
    print(f"D38 verdict: (a) R1-A held-out accuracy {h['base'].get('accuracy')} -> {h['after'].get('accuracy')} ({h['after'].get('correct')}/{h['after'].get('staves')}; need >= {MIN_HELDOUT_ACC}), "
          f"piano pairs {h['base'].get('piano_pairs_right')} -> {h['after'].get('piano_pairs_right')} of {h['after'].get('piano_systems')}; "
          f"dev {ca['development']['base'].get('correct')} -> {ca['development']['after'].get('correct')} of {ca['development']['after'].get('staves')}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) tempo changes {cb['tempo_changes']['base']} -> {cb['tempo_changes']['after']}, slow {100*cb['share_below_0_8x']['base']:.1f} -> {100*cb['share_below_0_8x']['after']:.1f} %; "
          f"repairs {cb['system_repairs']['base']} -> {cb['system_repairs']['after']}; silences {cb['global_silences']['base']} -> {cb['global_silences']['after']}; "
          f"piano gaps after entry {cb['piano_gaps_after_entry']['base']} -> {cb['piano_gaps_after_entry']['after']}; piano note tokens v7 {cb['piano_note_tokens']['v7_read']} base {cb['piano_note_tokens']['base']} after {cb['piano_note_tokens']['after']}  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) E1 parts {cc['parts_ending_on_time']['base']} -> {cc['parts_ending_on_time']['after']}, assign {cc['assign_acc']['base']} -> {cc['assign_acc']['after']}, onset F1 {cc['mean_onset_f1']['base']} -> {cc['mean_onset_f1']['after']}, bar pitch {cc['mean_bar_pitch_f1']['base']} -> {cc['mean_bar_pitch_f1']['after']}  {'PASS' if cc['ok'] else 'FAIL'}")
    for key in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
        v = cd[key]
        print(f" (d) {key}: staff SER {100*v['staff_SER']['base']:.3f} -> {100*v['staff_SER']['after']:.3f} %, part SER {v['part_SER']['base']} -> {v['part_SER']['after']}  {'PASS' if v['ok'] else 'FAIL'}")
    print(f" (e) R1 layout exact {ce['layout_exact']['base']} -> {ce['layout_exact']['after']}  {'PASS' if ce['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT D38" if adopted else "KEEP the previous alignment")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
