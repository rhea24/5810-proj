"""D39 verdict - the transposing winds' labels in the condensed alignment. Rule written and committed before the held-out run.

What was left after D38 (output/eval_d38/assign_after.json): four of the 81 held-out staves of pages 5-8 on the wrong slot -
page 5's bassoon on the Trombone III / Tuba slot (both bass clef, the same key), page 6's second horn staff on the trumpet and
page 7's two horn staves on trumpet and trombone (treble clef, no key signature, the same register). Two causes, both in what
the alignment is given rather than in the alignment: the margin label "Fag." matched no instrument - the table knew "fagotto"
and "fg", not the engraving's abbreviation - and the horns' "Cor." is printed once between the two staves of the pair, outside
either staff's own label band, which only the roster page read (D34's group-label pass in identify_instruments).

The change (OMR_D39_ALIASES=0 and OMR_SYMPHONY_ABLATION=pairlabel_off,continuity_off switch each part off for the ablations):
  1. the engraved abbreviations join the instrument table (Fag. -> Bassoon, Tr-be -> Trumpet, Tr-ni -> Trombone, P-no -> Piano,
     V-le -> Viola, V-c. -> Cello, C-b. -> Contrabass, V-ni -> Violin), and a label is scored both as written and with roman
     numerals stripped (the stripping took the V of "V-le" for a five);
  2. in every condensed system, adjacent staves that read no instrument are retried on the band spanning the pair
     (group_label_guess, the D34 pass factored out of identify_instruments) and both staves take the match;
  3. a roster entry that had a staff in the previous system earns CONTINUITY_BONUS 0.4 for every staff of this one.
Development pages 2-8 (134 staves; D38's held-out read is spent and its four errors are what D39 revises); held-out pages 9-16
(18 systems, 165 staves), typed from the page images after D38's verdict and read once, both with the D39 code and with it
switched off, in the same chain. The page analysis of D38 misjudges the layout of pages 12 and 14 (a joined system, a missed
staff); such systems are reported and not scored, as the evaluator does for every mismatch.
Development ablations (scripts/run_d39_dev.sh, pages 1-8, output/eval_d39/dev): everything on 134 of 134; the abbreviations
off 133 (the bassoon fails again); the pair-label pass off 134; the continuity term off 134; everything off 130 (D38
reproduced). The two horn remedies are each sufficient on the development pages - both are kept (the pair-label pass reads
what is printed and covers a group that enters anew, the continuity term a continuation the label band misses) and the
held-out pages decide whether the pair earns its place.

The rule. Adopt D39 only if, on pages 1-16 read with reader v8, tie_rescoring_v8.json, --tempo 66 --condensed on:
  (a) development pages 2-8: at least 133 of 134 staves right (D38: 130) and the piano pair on the piano slots in all 14 systems;
  (b) held-out pages 9-16, read once: the per-staff accuracy of the D39 read at least the base read's (the same chain with the
      three parts switched off) and at least 0.90 on the scored systems, the piano pair right in at least as many systems as
      the base, with the layout mismatches reported;
  (c) guard on E1 (base output/addons/symphony_final_versions/v8.json): 48 of 48 parts on time, staff -> part assignment at
      least 0.99, mean onset F1 and mean bar-level pitch F1 each fall by at most 0.01;
  (d) guard on P1 and P2, clean and photo (base output/eval_v8): staff-level SER identical, part-level SER rises by at most
      0.1 pt (the label matcher names the parts of the rendered pages too);
  (e) R1's page-1 instrument names (base output/real_score_pages/instruments_after.json: 16 of 17) do not fall;
  (f) reported, no bound: the smoothness numbers of the 16-page read (its printed accel. and a tempo are legitimate changes).

    python scripts/d39_verdict.py --out output/eval_d39/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
MIN_DEV_CORRECT, MIN_HELDOUT_ACC = 133, 0.90
MIN_ASSIGN_ACC, MAX_F1_DROP, MAX_PART_SER_RISE = 0.99, 0.01, 0.1 / 100


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--assign-after", default="output/eval_d39/assign_d39.json")
    ap.add_argument("--assign-base", default="output/eval_d39/assign_base.json")
    ap.add_argument("--smooth-after", default="output/eval_d39/rach2_d39/smoothness.json")
    ap.add_argument("--smooth-base", default="output/eval_d39/rach2_base/smoothness.json")
    ap.add_argument("--e1-after", default="output/eval_d39/symphony.json")
    ap.add_argument("--e1-base", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--pages-after", default="output/eval_d39")
    ap.add_argument("--pages-base", default="output/eval_v8")
    ap.add_argument("--names-after", default="output/eval_d39/instruments.json")
    ap.add_argument("--names-base", default="output/real_score_pages/instruments_after.json")
    ap.add_argument("--out", default="output/eval_d39/verdict.json")
    args = ap.parse_args()
    need = {"assign_after": args.assign_after, "assign_base": args.assign_base, "smooth_after": args.smooth_after, "smooth_base": args.smooth_base,
            "e1_after": args.e1_after, "e1_base": args.e1_base, "names_after": args.names_after, "names_base": args.names_base}
    for key in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
        need[f"after_{key}"] = f"{args.pages_after}/{key}.json"
        need[f"base_{key}"] = f"{args.pages_base}/{key}.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    keys = ("accuracy", "correct", "staves", "systems_exact", "systems", "piano_pairs_right", "piano_systems", "layout_mismatch_pages")
    sa, sb = D["assign_after"]["splits"], D["assign_base"]["splits"]
    dev_a, dev_b = sa.get("d39_development", {}), sb.get("d39_development", {})
    ho_a, ho_b = sa.get("d39_held_out", {}), sb.get("d39_held_out", {})
    ca = {"development": {"base": {k: dev_b.get(k) for k in keys}, "after": {k: dev_a.get(k) for k in keys}, "need_correct_at_least": MIN_DEV_CORRECT,
                          "need_piano_pairs": dev_a.get("piano_systems")}}
    ca["ok"] = bool(dev_a and (dev_a.get("correct") or 0) >= MIN_DEV_CORRECT and dev_a.get("piano_pairs_right") == dev_a.get("piano_systems"))
    cb = {"held_out": {"base": {k: ho_b.get(k) for k in keys}, "after": {k: ho_a.get(k) for k in keys}, "need_accuracy_at_least": f"max(base, {MIN_HELDOUT_ACC})",
                       "need_piano_pairs_at_least": ho_b.get("piano_pairs_right")}}
    cb["ok"] = bool(ho_a and ho_a.get("accuracy") is not None and ho_b.get("accuracy") is not None and ho_a["accuracy"] >= ho_b["accuracy"]
                    and ho_a["accuracy"] >= MIN_HELDOUT_ACC and (ho_a.get("piano_pairs_right") or 0) >= (ho_b.get("piano_pairs_right") or 0))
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
    nb, na = D["names_base"], D["names_after"]
    ce = {"page1_names_correct": {"base": nb.get("correct"), "after": na.get("correct"), "of": na.get("truth_staves")},
          "wrong_after": [(r.get("truth"), r.get("found"), r.get("source")) for r in (na.get("rows") or []) if not r.get("ok", r.get("correct", True))]}
    ce["ok"] = (na.get("correct") or 0) >= (nb.get("correct") or 0)
    sm_a, sm_b = D["smooth_after"], D["smooth_base"]
    cf = {"tempo_changes": {"base": sm_b["tempo"]["changes"], "after": sm_a["tempo"]["changes"]},
          "share_below_0_8x": {"base": sm_b["tempo"]["share_below_slow_factor"], "after": sm_a["tempo"]["share_below_slow_factor"]},
          "system_repairs": {"base": sm_b["continuity"]["system_repairs"], "after": sm_a["continuity"]["system_repairs"]},
          "global_silences": {"base": sm_b["continuity"]["global_silences_ge_0_5s"], "after": sm_a["continuity"]["global_silences_ge_0_5s"]},
          "duration_s": {"base": sm_b.get("duration_s"), "after": sm_a.get("duration_s")}}
    adopted = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"]
    out = {"design_iteration": "D39", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_development": ca, "b_held_out": cb, "c_E1_guard": cc, "d_page_guards": cd, "e_R1_names": ce, "f_smoothness_reported": cf},
           "rows_after": D["assign_after"].get("rows"), "rows_base": D["assign_base"].get("rows"), "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    d, h = ca["development"], cb["held_out"]
    print(f"D39 verdict: (a) development pages 2-8: {d['base'].get('correct')} -> {d['after'].get('correct')} of {d['after'].get('staves')} (need >= {MIN_DEV_CORRECT}), "
          f"piano pairs {d['base'].get('piano_pairs_right')} -> {d['after'].get('piano_pairs_right')} of {d['after'].get('piano_systems')}  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) held-out pages 9-16: accuracy {h['base'].get('accuracy')} -> {h['after'].get('accuracy')} ({h['base'].get('correct')} -> {h['after'].get('correct')} of {h['after'].get('staves')}), "
          f"systems exact {h['base'].get('systems_exact')} -> {h['after'].get('systems_exact')} of {h['after'].get('systems')}, piano pairs {h['base'].get('piano_pairs_right')} -> {h['after'].get('piano_pairs_right')} of {h['after'].get('piano_systems')}, "
          f"layout mismatches {h['after'].get('layout_mismatch_pages')}  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) E1 parts {cc['parts_ending_on_time']['base']} -> {cc['parts_ending_on_time']['after']}, assign {cc['assign_acc']['base']} -> {cc['assign_acc']['after']}, onset F1 {cc['mean_onset_f1']['base']} -> {cc['mean_onset_f1']['after']}, bar pitch {cc['mean_bar_pitch_f1']['base']} -> {cc['mean_bar_pitch_f1']['after']}  {'PASS' if cc['ok'] else 'FAIL'}")
    for key in ("pages_clean", "pages_photo", "corpus_clean", "corpus_photo"):
        v = cd[key]
        print(f" (d) {key}: staff SER {100*v['staff_SER']['base']:.3f} -> {100*v['staff_SER']['after']:.3f} %, part SER {v['part_SER']['base']} -> {v['part_SER']['after']}  {'PASS' if v['ok'] else 'FAIL'}")
    print(f" (e) R1 page-1 names {ce['page1_names_correct']['base']} -> {ce['page1_names_correct']['after']} of {ce['page1_names_correct']['of']}  {'PASS' if ce['ok'] else 'FAIL'}")
    print(f" (f) 16-page read: tempo changes {cf['tempo_changes']['base']} -> {cf['tempo_changes']['after']}, slow share {cf['share_below_0_8x']['base']} -> {cf['share_below_0_8x']['after']}, repairs {cf['system_repairs']['base']} -> {cf['system_repairs']['after']}, silences {cf['global_silences']['base']} -> {cf['global_silences']['after']}  (reported)")
    print("VERDICT:", "ADOPT D39" if adopted else "KEEP the previous alignment")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
