"""D35 verdict - reader v8, the real-music page-crop iteration. The rule is written and committed BEFORE the run
(design-record rule 8: a pre-declared minimum effect with guards, each held-out benchmark read once).

Where it comes from. D32 (scripts/error_analysis_v7.py, output/error_analysis_v7/summary.md) classified every error
of the adopted reader v7. On the real-music pages P2 the largest real class is "note substitution: pitch only" -
437 of the 1,180 remaining audible errors - and 216 of P2's 525 pitch errors sit at or beyond the SECOND ledger line,
146 of them exactly a third off (one ledger line miscounted): such notes are 6.1 % of P2's notes (the chorale tenor is
engraved in the bass clef, its range above the staff) against 1.8 % on PRIMUS, and 22.6 % of them are read wrong. The
synthetic page generator is saturated on real pages (D26), so the next page iteration needs crops from real-music
pages (D26's lesson, D30's handover).

The change (scripts/run_v8_corpus_chain.sh). Real-music pages are rendered from music21 corpus pieces that P2 does
NOT use (scripts/render_corpus.py --exclude-meta data/corpus_pages/meta.json: about 300 Bach works and 40 Monteverdi
madrigals, seeds 5 / 6, music21's default layout with the tenor in the bass clef, as P2's pages are rendered), cut by
the page pipeline exactly as scripts/make_page_crops.py cuts training staves (matched to the truth by mean staff-line
distance, keySignature-CM dropped) into data/page_crops_corpus, and v7 is fine-tuned for two epochs at learning rate
1e-4, batch 24, on v7's own mix plus those crops three times over (the v5 / v6 / v7 recipe). Tie thresholds are
re-tuned on PRIMUS validation (assets/recognizer/tie_rescoring_v8.json) before any test number is read.

The rule. Adopt v8 as the default reader only if, against the base (v7 with its thresholds; page rows from the D34
state, output/eval_d34, which equal output/eval_v7's):
  (a) P2 clean staff-level SER falls by at least 0.3 points (the base is the D34 state's row, output/eval_d34/corpus_clean.json,
      5.427 %, so at most 5.127 %; v7's own row before D33 read 5.414 %);
  (b) on P2 clean, scored by scripts/error_analysis_v7.py --reader v8 from output/eval_v8/corpus_clean_staves.json,
      the class "note substitution: pitch only" falls by at least 20 % relative (437 -> at most 349) and its
      second-ledger-line subclass (true note at or beyond the second ledger line) by at least 30 % (216 -> at most 151);
  (c) P1 clean staff-level SER rises by at most 0.2 points and the P2 photo row (seed 0) by at most 0.2 points;
  (d) S1 SER with the final barline set aside rises by at most 0.005 points and S1 staves with an audible error by
      at most 5 (D30 clause c); the S1 order-free grace row rises by at most 3 tokens (33 -> at most 36 of 2,478) and
      the official grace row by at most 5 % relative (268 -> at most 281);
  (e) grace-note substitutions rise by at most 4 on S3 and 3 on S4 (D30 clause d);
  (f) E1 keeps 48 of 48 parts on time and its mean onset F1 is at least the base's - 0.01.
Also reported, not part of the rule: validation SER, the tie rows, S2, the P2 duration-only class, and the
Rachmaninoff excerpt's part statistics.

    python scripts/d35_verdict.py --out output/eval_v8/verdict.json
Exit 0 whether adopted or not; 2 if an input is missing.
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from d30_verdict import s1_rows  # noqa: E402
RULE = __doc__.split("The rule.")[1].split("Also reported")[0].strip()
MIN_P2_FALL_PT = 0.3 / 100
MIN_PITCH_ONLY_FALL = 0.20
MIN_LEDGER2_FALL = 0.30
MAX_PAGE_RISE_PT = 0.2 / 100
MAX_S1_SER_RISE = 0.005 / 100
MAX_AUDIBLE_RISE = 5
MAX_ORDER_FREE_RISE = 3
MAX_OFFICIAL_GRACE_RISE = 0.05
MAX_GRACE_SUB_RISE = {"S3": 4, "S4": 3}
MAX_ONSET_F1_DROP = 0.01


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def grace_sub(d):
    return d["categories"]["gracenote"]["sub"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-eval", default="output/eval_v7")
    ap.add_argument("--base-pages", default="output/eval_d34", help="page rows and E1 of the base under the adopted page analysis")
    ap.add_argument("--v8-eval", default="output/eval_v8")
    ap.add_argument("--base-errors", default="output/error_analysis_v7/p2_pages.json")
    ap.add_argument("--v8-errors", default="output/error_analysis_v8/p2_pages.json")
    ap.add_argument("--base-grace", default="output/eval_v7/grace_order_v7_test.json")
    ap.add_argument("--v8-grace", default="output/eval_v8/grace_order_v8_test.json")
    ap.add_argument("--base-e1", default="output/eval_d34/symphony.json")
    ap.add_argument("--v8-e1", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--out", default="output/eval_v8/verdict.json")
    args = ap.parse_args()
    need = {
        "base_P2": f"{args.base_pages}/corpus_clean.json", "v8_P2": f"{args.v8_eval}/corpus_clean.json",
        "base_P2_photo": f"{args.base_pages}/corpus_photo.json", "v8_P2_photo": f"{args.v8_eval}/corpus_photo.json",
        "base_P1": f"{args.base_pages}/pages_clean.json", "v8_P1": f"{args.v8_eval}/pages_clean.json",
        "base_S1": f"{args.base_eval}/primus_test.json", "v8_S1": f"{args.v8_eval}/primus_test.json",
        "base_S3": f"{args.base_eval}/synth_incipits.json", "v8_S3": f"{args.v8_eval}/synth_incipits.json",
        "base_S4": f"{args.base_eval}/synth_incipits_cont.json", "v8_S4": f"{args.v8_eval}/synth_incipits_cont.json",
        "base_errors": args.base_errors, "v8_errors": args.v8_errors, "base_grace": args.base_grace, "v8_grace": args.v8_grace,
        "base_e1": args.base_e1, "v8_e1": args.v8_e1, "base_tie": f"{args.base_eval}/tie_audit_v7_test.json", "v8_tie": f"{args.v8_eval}/tie_audit_v8_test.json",
    }
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None and k not in ("base_tie", "v8_tie")]
    if missing:
        print("missing inputs:", missing)
        return 2
    b, a = D["base_P2"]["staff_level"]["SER"], D["v8_P2"]["staff_level"]["SER"]
    ca = {"base": b, "v8": a, "need_at_most": b - MIN_P2_FALL_PT, "ok": a <= b - MIN_P2_FALL_PT}
    bp, vp = D["base_errors"]["notes"], D["v8_errors"]["notes"]
    po_b, po_v = bp["substitutions"]["pitch_only"], vp["substitutions"]["pitch_only"]
    l2_b, l2_v = bp["pitch_errors"]["true_at_or_beyond_second_ledger_line"], vp["pitch_errors"]["true_at_or_beyond_second_ledger_line"]
    cb = {"pitch_only": {"base": po_b, "v8": po_v, "need_at_most": int(po_b * (1 - MIN_PITCH_ONLY_FALL))},
          "second_ledger_line": {"base": l2_b, "v8": l2_v, "need_at_most": int(l2_b * (1 - MIN_LEDGER2_FALL))},
          "duration_only_reported": {"base": bp["substitutions"].get("duration_only"), "v8": vp["substitutions"].get("duration_only")}}
    cb["ok"] = po_v <= cb["pitch_only"]["need_at_most"] and l2_v <= cb["second_ledger_line"]["need_at_most"]
    cc = {}
    for key, bk, vk in (("P1_clean", "base_P1", "v8_P1"), ("P2_photo", "base_P2_photo", "v8_P2_photo")):
        bb, aa = D[bk]["staff_level"]["SER"], D[vk]["staff_level"]["SER"]
        cc[key] = {"base": bb, "v8": aa, "need_at_most": bb + MAX_PAGE_RISE_PT, "ok": aa <= bb + MAX_PAGE_RISE_PT}
    cc["ok"] = all(v["ok"] for k, v in cc.items() if k != "ok")
    sb, sv = D["base_S1"], D["v8_S1"]
    rb = s1_rows(f"{args.base_eval}/primus_test_preds.json")
    rv = s1_rows(f"{args.v8_eval}/primus_test_preds.json")
    if rb is None or rv is None:
        print("missing inputs:", [f"{args.base_eval}/primus_test_preds.json", f"{args.v8_eval}/primus_test_preds.json"])
        return 2
    fb, fv = rb["SER_final_barline_set_aside"], rv["SER_final_barline_set_aside"]
    aud_b, aud_v = rb["staves_audible"], rv["staves_audible"]
    if aud_b != sb["staff_level"]["audible"] or aud_v != sv["staff_level"]["audible"]:
        print(f"note: dump-derived audible staves {aud_b} / {aud_v} differ from the archived metrics {sb['staff_level']['audible']} / {sv['staff_level']['audible']}")
    gb, gv = D["base_grace"], D["v8_grace"]
    cd = {"S1_SER_final_aside": {"base": fb, "v8": fv, "need_at_most": None if fb is None else fb + MAX_S1_SER_RISE},
          "S1_audible_staves": {"base": aud_b, "v8": aud_v, "need_at_most": aud_b + MAX_AUDIBLE_RISE},
          "S1_SER": {"base": sb["metrics"]["SER"], "v8": sv["metrics"]["SER"]},
          "order_free_grace": {"base": gb["order_free"]["errors"], "v8": gv["order_free"]["errors"], "need_at_most": gb["order_free"]["errors"] + MAX_ORDER_FREE_RISE},
          "official_grace": {"base": gb["official"]["errors"], "v8": gv["official"]["errors"], "need_at_most": int(gb["official"]["errors"] * (1 + MAX_OFFICIAL_GRACE_RISE))}}
    cd["ok"] = ((fb is None or fv is None or fv <= fb + MAX_S1_SER_RISE) and aud_v <= aud_b + MAX_AUDIBLE_RISE
                and gv["order_free"]["errors"] <= cd["order_free_grace"]["need_at_most"] and gv["official"]["errors"] <= cd["official_grace"]["need_at_most"])
    ce = {}
    for key, bk, vk in (("S3", "base_S3", "v8_S3"), ("S4", "base_S4", "v8_S4")):
        bb, aa = grace_sub(D[bk]), grace_sub(D[vk])
        ce[key] = {"base": bb, "v8": aa, "need_at_most": bb + MAX_GRACE_SUB_RISE[key], "ok": aa <= bb + MAX_GRACE_SUB_RISE[key]}
    ce["ok"] = all(v["ok"] for k, v in ce.items() if k != "ok")
    eb, ev = D["base_e1"]["symphony"], D["v8_e1"]["symphony"]
    cf = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "v8": ev["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "v8": ev["mean_onset_f1"], "need_at_least": eb["mean_onset_f1"] - MAX_ONSET_F1_DROP},
          "mean_bar_pitch_f1_reported": {"base": eb["mean_bar_pitch_f1"], "v8": ev["mean_bar_pitch_f1"]}}
    cf["ok"] = ev["parts_ending_on_time"] == eb["parts_gt"] and ev["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_ONSET_F1_DROP
    adopted = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"] and cf["ok"]
    also = {"S2": {k: (J(f"{d}/camera_test.json") or {}).get("metrics", {}).get("SER") for k, d in (("base", args.base_eval), ("v8", args.v8_eval))},
            "validation_SER": {k: (J(f"{d}/primus_val.json") or {}).get("metrics", {}).get("SER") for k, d in (("base", args.base_eval), ("v8", args.v8_eval))},
            "S1_tie_row": {k: ((D[t] or {}).get("official") or {}).get("errors") for k, t in (("base", "base_tie"), ("v8", "v8_tie"))},
            "S1_tie_set_aside": {k: ((D[t] or {}).get("setaside") or {}).get("errors") for k, t in (("base", "base_tie"), ("v8", "v8_tie"))}}
    out = {"design_iteration": "D35", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_P2_clean_SER": ca, "b_P2_pitch_classes": cb, "c_P1_and_P2_photo": cc, "d_S1_guards": cd, "e_S3_S4_grace": ce, "f_E1": cf},
           "also_reported": also, "inputs": need}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    pc = lambda x: "n/a" if x is None else f"{100 * x:.3f} %"
    print(f"D35 verdict: (a) P2 clean {pc(ca['base'])} -> {pc(ca['v8'])} (need <= {pc(ca['need_at_most'])})  {'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) P2 pitch-only {po_b} -> {po_v} (<= {cb['pitch_only']['need_at_most']}); 2nd-ledger {l2_b} -> {l2_v} (<= {cb['second_ledger_line']['need_at_most']})  {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) P1 clean {pc(cc['P1_clean']['base'])} -> {pc(cc['P1_clean']['v8'])}; P2 photo {pc(cc['P2_photo']['base'])} -> {pc(cc['P2_photo']['v8'])}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" (d) S1 final-aside {pc(fb)} -> {pc(fv)}; audible {aud_b} -> {aud_v}; order-free grace {gb['order_free']['errors']} -> {gv['order_free']['errors']}; official {gb['official']['errors']} -> {gv['official']['errors']}  {'PASS' if cd['ok'] else 'FAIL'}")
    print(f" (e) grace subs S3 {ce['S3']['base']} -> {ce['S3']['v8']}, S4 {ce['S4']['base']} -> {ce['S4']['v8']}  {'PASS' if ce['ok'] else 'FAIL'}")
    print(f" (f) E1 parts {cf['parts_ending_on_time']['base']} -> {cf['parts_ending_on_time']['v8']}, onset F1 {cf['mean_onset_f1']['base']} -> {cf['mean_onset_f1']['v8']}  {'PASS' if cf['ok'] else 'FAIL'}")
    print(" also:", json.dumps(also))
    print("VERDICT:", "ADOPT v8" if adopted else "KEEP v7")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
