"""D37 verdict - reader v9, the chord-aware reader. The rule is committed BEFORE the chain is launched (design-record rule
8: a pre-declared minimum effect with guards, each held-out benchmark read once). The C2 clause is set against headroom
by a fixed formula - each held-out page's bar pitch F1 must close half of the base's
gap to 1.0 - so the base's C2 numbers are read at verdict time from the base's own read in the same chain
(output/d37/c2_v8_base.json), scored against the same frozen truth. The C2 truth is typed twice, reconciled and frozen
while v9 trains: its SHA-256 is committed in assets/benchmarks/rach2_piano_chords.sha256 before the chain's C2 step
reads any page (the chain waits for that file), and the script REFUSES TO RUN unless the truth, the hash file and both
C2 artifacts agree.

Where it comes from. The concerto's piano part is read as a single line: page 1's opening bars give 8 note tokens for
about 95 noteheads, every hollow stack is read as a rest and its accidentals as key signatures (design notes F3). The
semantic encoding has no chord token; the generator, the corpus renders and every benchmark truth are monophonic by
construction (F1). D37 adds one token kind, ``chord-<pitch>`` after the main (top) note of a stack (stage 1), chord
training data under the crop contract (stage 2: every labelled head inside the pipeline's 4.0-sp crop, register 3.0 sp,
stack sizes capped 3 / 5 / 6 by column density), and two benchmarks with their truths written before any run (stage 3):
C1 (rendered chordal pages, exact truth: C1-synth seed 71, C1-real = eight held-out corpus works) and C2 (the concerto's
piano staves against a hand-typed truth under the typing protocol: page 1 bars 1-9 development, pages 5 and 50 held out,
page 50 picked mechanically by scripts/d37_pick_page.py).

The change (scripts/run_v9_chords_chain.sh). v8 is fine-tuned on its own mix plus the chord page crops (x3) and the
corpus chord crops (x3) for three epochs at 1e-4 with the v3 head (2,520 tokens: v2, the chord tokens, the tokens of the
chord training indices) initialised from v8's rows (transfer_heads), every epoch kept (--save-epochs); the epoch is
chosen by scripts/d37_pick_epoch.py on the two development sets: eligible when its PRIMUS validation SER is at most
v8's + 0.02 points; among the eligible, the highest seed-72 chord-tone recall at precision >= 0.80 (else the highest
recall; none eligible: the lowest validation SER); tie thresholds re-tuned on validation; then every held-out benchmark
once with v8's flags and seeds, v8 re-read on C1 and on the concerto pages with the same code.

The rule. Adopt v9 as the default reader only if, against the base (v8 with its thresholds; its S1-S4 rows - the reader
alone - from output/eval_v8; its P1 / P2, E1, C1 and C2 rows re-read in the same chain with the same pipeline code):
  (a) C1-real (24 pages, 106 staves, 1,046 chord tones; scripts/eval_chords.py c1 --set real, --ignore-tokens
      keySignature-CM as P2): chord-tone recall >= 0.75 at precision >= 0.85 on the staff alignment; mean bar pitch F1 of
      the chordal staves rises by at least 0.20 absolute over the base's and reaches at least 0.70. C1-synth (seed 71,
      40 pages): chord-tone recall >= 0.85, and recall >= 0.75 on its (>= 4 tones, half / whole) cell (565 tones) - the
      real cell holds 3 tones in the whole free corpus (assets/benchmarks/c1_chords.json: pool_census) and is reported,
      not ruled;
  (b) C2 held-out pages 5 and 50 (scripts/eval_chords.py c2, staff-level: piano staves by band, read notes assigned to
      printed bars by x, onsets aligned by pitch-set edit distance), EACH page separately: chord-tone recall >= 0.50 at
      precision >= 0.80 at the onset level, and bar pitch F1 closing at least half of the gap between the base's F1 on
      that page (the placeholder, filled from the base's read) and 1.0;
  (b') demo acceptance, reported with its own PASS / FAIL and NOT part of adoption (page 1 is development and is never
      used for epoch or threshold choices): page 1 bars 1-8, both piano staves reach bar pitch F1 >= 0.6 in at least 6
      of the 8 bars, and at least 5 of the 8 bass F1 onsets (the bell, F1 = MIDI 29) are read;
  (c) P1 clean, P2 clean and P2 photo (seed 0) staff-level SER rise by at most 0.2 points each, scored WITH chord tokens
      left in (every emitted chord token on these monophonic truths is an insertion), and chord-token insertions are at
      most 20 on P1 clean (481 staves) and 20 on P2 clean (1,010 staves);
  (d) S1 SER with the final barline set aside rises by at most 0.005 points, staves with an audible error by at most 5,
      the order-free grace row by at most 3 tokens and the official grace row by at most 5 % relative, and chord-token
      insertions on S1 test are at most 20 (D30 clause c, D35 clause d);
  (e) grace-note substitutions rise by at most 4 on S3 and 3 on S4 (D30 clause d);
  (f) E1 keeps 48 of 48 parts on time, mean onset F1 and mean bar pitch F1 each at least the base's - 0.01, and the
      chord-token count on E1 (no chord is drawn there) is 0.
Also reported, not part of the rule: validation SER and seed-72 chord recall per epoch, S2, the tie rows, the C1
(size x density) tables, the order-free chord row, the C1-real (>= 4, half / whole) cell, the C2 in-crop rows and top-note
accuracy, the P2 pitch classes (--reader v9) and D36's playback-smoothness numbers on the new demo run.

Read-once. The named fallback (width_div 2 or the relative-step labels) is the one permitted second read of C1-real and
C2-held, scored beside the first; any third run is a new design iteration with new held-out sets.

    python scripts/d37_verdict.py --out output/eval_v9/verdict.json
Exit 0 whether adopted or not; 2 if an input is missing; 3 while a placeholder is unset or the frozen truth differs.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from d30_verdict import s1_rows  # noqa: E402
RULE = __doc__.split("The rule.")[1].split("Also reported")[0].strip()

C1_REAL_MIN_RECALL = 0.75
C1_REAL_MIN_PRECISION = 0.85
C1_REAL_BAR_F1_MIN_RISE = 0.20
C1_REAL_BAR_F1_MIN = 0.70
C1_SYNTH_MIN_RECALL = 0.85
C1_SYNTH_HOLLOW_CELL_MIN_RECALL = 0.75
C2_MIN_RECALL = 0.50
C2_MIN_PRECISION = 0.80
C2_GAP_CLOSE = 0.50
DEMO_MIN_BARS_BOTH_STAVES = 6
DEMO_BAR_F1 = 0.6
DEMO_MIN_BELL_ONSETS = 5
BELL_MIDI = 29
MAX_PAGE_RISE_PT = 0.2 / 100
MAX_CHORD_INSERTIONS = {"P1_clean": 20, "P2_clean": 20, "S1": 20}
MAX_S1_SER_RISE = 0.005 / 100
MAX_AUDIBLE_RISE = 5
MAX_ORDER_FREE_RISE = 3
MAX_OFFICIAL_GRACE_RISE = 0.05
MAX_GRACE_SUB_RISE = {"S3": 4, "S4": 3}
MAX_ONSET_F1_DROP = 0.01
MAX_BAR_F1_DROP = 0.01

TRUTH_HASH_FILE = "assets/benchmarks/rach2_piano_chords.sha256"


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def sha256(path):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def frozen_truth_sha():
    p = os.path.join(ROOT, TRUTH_HASH_FILE)
    if not os.path.exists(p):
        return None
    return open(p, encoding="utf-8").read().split()[0].strip().lower()


def grace_sub(d):
    return d["categories"]["gracenote"]["sub"]


def chord_ins(page_json):
    return ((page_json.get("staff_categories") or {}).get("chord") or {}).get("ins", 0)


def c2_page(c2_json, page):
    return (c2_json or {}).get("pages", {}).get(page)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-eval", default="output/eval_v8")
    ap.add_argument("--base-pages", default="output/eval_v8", help="the base's P1 / P2 rows (the chain re-reads them with its code)")
    ap.add_argument("--v9-eval", default="output/eval_v9")
    ap.add_argument("--base-c1-real", default="output/d37/c1_real_v8.json")
    ap.add_argument("--v9-c1-real", default="output/d37/c1_real_v9.json")
    ap.add_argument("--v9-c1-synth", default="output/d37/c1_synth_test_v9.json")
    ap.add_argument("--base-c2", default="output/d37/c2_v8_base.json")
    ap.add_argument("--v9-c2", default="output/d37/c2_v9.json")
    ap.add_argument("--truth", default="assets/benchmarks/rach2_piano_chords.json")
    ap.add_argument("--base-grace", default="output/eval_v8/grace_order_v8_test.json")
    ap.add_argument("--v9-grace", default="output/eval_v9/grace_order_v9_test.json")
    ap.add_argument("--base-e1", default="output/addons/symphony_final_versions/v8.json")
    ap.add_argument("--v9-e1", default="output/addons/symphony_final_versions/v9.json")
    ap.add_argument("--out", default="output/eval_v9/verdict.json")
    args = ap.parse_args()
    TRUTH_SHA256 = frozen_truth_sha()
    if TRUTH_SHA256 is None:
        print(f"refusing to run: {TRUTH_HASH_FILE} is missing (the C2 truth is not frozen)")
        return 3
    truth = J(args.truth)
    if truth is None or not truth.get("typing", {}).get("reconciled_by"):
        print(f"refusing to run: {args.truth} is missing or not reconciled (typing.reconciled_by)")
        return 3
    digest = sha256(args.truth)
    if digest != TRUTH_SHA256:
        print(f"refusing to run: {args.truth} sha256 {digest} differs from the frozen {TRUTH_SHA256}")
        return 3
    need = {
        "base_P2": f"{args.base_pages}/corpus_clean.json", "v9_P2": f"{args.v9_eval}/corpus_clean.json",
        "base_P2_photo": f"{args.base_pages}/corpus_photo.json", "v9_P2_photo": f"{args.v9_eval}/corpus_photo.json",
        "base_P1": f"{args.base_pages}/pages_clean.json", "v9_P1": f"{args.v9_eval}/pages_clean.json",
        "base_S1": f"{args.base_eval}/primus_test.json", "v9_S1": f"{args.v9_eval}/primus_test.json",
        "base_S3": f"{args.base_eval}/synth_incipits.json", "v9_S3": f"{args.v9_eval}/synth_incipits.json",
        "base_S4": f"{args.base_eval}/synth_incipits_cont.json", "v9_S4": f"{args.v9_eval}/synth_incipits_cont.json",
        "base_grace": args.base_grace, "v9_grace": args.v9_grace, "base_e1": args.base_e1, "v9_e1": args.v9_e1,
        "base_c1_real": args.base_c1_real, "v9_c1_real": args.v9_c1_real, "v9_c1_synth": args.v9_c1_synth,
        "base_c2": args.base_c2, "v9_c2": args.v9_c2,
        "base_tie": f"{args.base_eval}/tie_audit_v8_test.json", "v9_tie": f"{args.v9_eval}/tie_audit_v9_test.json",
    }
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None and k not in ("base_tie", "v9_tie")]
    if missing:
        print("missing inputs:", missing)
        return 2
    if D["base_c2"].get("truth_sha256") != TRUTH_SHA256 or D["v9_c2"].get("truth_sha256") != TRUTH_SHA256:
        print("refusing to run: a C2 artifact was scored against another truth:", D["base_c2"].get("truth_sha256"),
              D["v9_c2"].get("truth_sha256"), "frozen", TRUTH_SHA256)
        return 3
    BASE_C2 = {p: {k: (c2_page(D["base_c2"], p) or {}).get(k) for k in ("chord_recall", "chord_precision", "bar_pitch_f1", "top_note_acc")}
               for p in ("p005", "p050", "p001")}
    if any(BASE_C2[p]["bar_pitch_f1"] is None for p in ("p005", "p050")):
        print("missing inputs: the base's C2 read has no bar pitch F1 for a held-out page:", BASE_C2)
        return 2
    br, vr, vs = D["base_c1_real"]["official"], D["v9_c1_real"]["official"], D["v9_c1_synth"]
    bf1, vf1 = D["base_c1_real"]["chordal_staves"]["mean_bar_pitch_f1"], D["v9_c1_real"]["chordal_staves"]["mean_bar_pitch_f1"]
    hollow = vs["cell_4plus_hollow"]
    ca = {"C1_real_chord_recall": {"base": br["chord_recall"], "v9": vr["chord_recall"], "need_at_least": C1_REAL_MIN_RECALL},
          "C1_real_chord_precision": {"base": br["chord_precision"], "v9": vr["chord_precision"], "need_at_least": C1_REAL_MIN_PRECISION},
          "C1_real_chordal_bar_pitch_f1": {"base": bf1, "v9": vf1, "need_at_least": max(C1_REAL_BAR_F1_MIN, (bf1 or 0) + C1_REAL_BAR_F1_MIN_RISE)},
          "C1_synth_chord_recall": {"v9": vs["official"]["chord_recall"], "need_at_least": C1_SYNTH_MIN_RECALL},
          "C1_synth_4plus_hollow_recall": {"v9": hollow["recall"], "n_gt": hollow["n_gt"], "need_at_least": C1_SYNTH_HOLLOW_CELL_MIN_RECALL},
          "C1_real_4plus_hollow_reported": D["v9_c1_real"]["cell_4plus_hollow"], "C1_real_SER": {"base": br["SER"], "v9": vr["SER"]},
          "C1_real_order_free_reported": {"SER_orderfree": vr["SER_orderfree"], "chord_order_errors": vr["chord_order_errors"]}}
    ca["ok"] = ((vr["chord_recall"] or 0) >= C1_REAL_MIN_RECALL and (vr["chord_precision"] or 0) >= C1_REAL_MIN_PRECISION
                and (vf1 or 0) >= ca["C1_real_chordal_bar_pitch_f1"]["need_at_least"]
                and (vs["official"]["chord_recall"] or 0) >= C1_SYNTH_MIN_RECALL and (hollow["recall"] or 0) >= C1_SYNTH_HOLLOW_CELL_MIN_RECALL)
    cb = {}
    for page in ("p005", "p050"):
        base, v9 = BASE_C2[page], c2_page(D["v9_c2"], page) or {}
        need_f1 = base["bar_pitch_f1"] + C2_GAP_CLOSE * (1.0 - base["bar_pitch_f1"])
        cb[page] = {"chord_recall": {"base": base["chord_recall"], "v9": v9.get("chord_recall"), "need_at_least": C2_MIN_RECALL},
                    "chord_precision": {"base": base["chord_precision"], "v9": v9.get("chord_precision"), "need_at_least": C2_MIN_PRECISION},
                    "bar_pitch_f1": {"base": base["bar_pitch_f1"], "v9": v9.get("bar_pitch_f1"), "need_at_least": round(need_f1, 4)},
                    "top_note_acc_reported": {"base": base["top_note_acc"], "v9": v9.get("top_note_acc")},
                    "in_crop_reported": v9.get("in_crop"), "role": v9.get("role")}
        cb[page]["ok"] = ((v9.get("chord_recall") or 0) >= C2_MIN_RECALL and (v9.get("chord_precision") or 0) >= C2_MIN_PRECISION
                          and (v9.get("bar_pitch_f1") or 0) >= need_f1)
    cb["ok"] = all(cb[p]["ok"] for p in ("p005", "p050"))
    p1 = c2_page(D["v9_c2"], "p001") or {}
    bells = 0
    both = 0
    if p1:
        lower = [s for s in p1["staves"] if s["role"] == "lower"]
        for s in lower:
            for o in (s.get("read_onsets") or []):
                if BELL_MIDI in o["pitches"] and 1 <= o["bar"] <= 8:
                    bells += 1
        by_bar = {}
        for s in p1["staves"]:
            for b in s["bars"]:
                if 1 <= b["bar"] <= 8:
                    by_bar.setdefault(b["bar"], {})[s["role"]] = b["bar_pitch_f1"]
        both = sum(1 for v in by_bar.values() if len(v) == 2 and min(v.values()) >= DEMO_BAR_F1)
    cbp = {"bars_both_staves_f1_ge_0_6": {"base": BASE_C2["p001"].get("bars_both_staves_f1_ge_0_6"), "v9": both, "need_at_least": DEMO_MIN_BARS_BOTH_STAVES},
           "bell_F1_onsets_read": {"v9": bells, "need_at_least": DEMO_MIN_BELL_ONSETS, "note": "needs eval_chords.py c2 --verbose (read onsets kept)"},
           "page1_bar_pitch_f1": {"base": BASE_C2["p001"]["bar_pitch_f1"], "v9": p1.get("bar_pitch_f1")},
           "ok": both >= DEMO_MIN_BARS_BOTH_STAVES and bells >= DEMO_MIN_BELL_ONSETS}
    cc = {}
    for key, bk, vk in (("P1_clean", "base_P1", "v9_P1"), ("P2_clean", "base_P2", "v9_P2"), ("P2_photo", "base_P2_photo", "v9_P2_photo")):
        bb, aa = D[bk]["staff_level"]["SER"], D[vk]["staff_level"]["SER"]
        cc[key] = {"base": bb, "v9": aa, "need_at_most": bb + MAX_PAGE_RISE_PT, "ok": aa <= bb + MAX_PAGE_RISE_PT,
                   "chord_insertions": {"base": chord_ins(D[bk]), "v9": chord_ins(D[vk]), "need_at_most": MAX_CHORD_INSERTIONS.get(key)}}
        if key in MAX_CHORD_INSERTIONS:
            cc[key]["ok"] = cc[key]["ok"] and chord_ins(D[vk]) <= MAX_CHORD_INSERTIONS[key]
    cc["ok"] = all(v["ok"] for k, v in cc.items() if k != "ok")
    sb, sv = D["base_S1"], D["v9_S1"]
    rb = s1_rows(f"{args.base_eval}/primus_test_preds.json")
    rv = s1_rows(f"{args.v9_eval}/primus_test_preds.json")
    if rb is None or rv is None:
        print("missing inputs:", [f"{args.base_eval}/primus_test_preds.json", f"{args.v9_eval}/primus_test_preds.json"])
        return 2
    fb, fv = rb["SER_final_barline_set_aside"], rv["SER_final_barline_set_aside"]
    aud_b, aud_v = rb["staves_audible"], rv["staves_audible"]
    gb, gv = D["base_grace"], D["v9_grace"]
    s1_ins = ((sv.get("categories") or {}).get("chord") or {}).get("ins", 0)
    cd = {"S1_SER_final_aside": {"base": fb, "v9": fv, "need_at_most": None if fb is None else fb + MAX_S1_SER_RISE},
          "S1_audible_staves": {"base": aud_b, "v9": aud_v, "need_at_most": aud_b + MAX_AUDIBLE_RISE},
          "S1_SER": {"base": sb["metrics"]["SER"], "v9": sv["metrics"]["SER"]},
          "order_free_grace": {"base": gb["order_free"]["errors"], "v9": gv["order_free"]["errors"], "need_at_most": gb["order_free"]["errors"] + MAX_ORDER_FREE_RISE},
          "official_grace": {"base": gb["official"]["errors"], "v9": gv["official"]["errors"], "need_at_most": int(gb["official"]["errors"] * (1 + MAX_OFFICIAL_GRACE_RISE))},
          "S1_chord_insertions": {"v9": s1_ins, "need_at_most": MAX_CHORD_INSERTIONS["S1"]}}
    cd["ok"] = ((fb is None or fv is None or fv <= fb + MAX_S1_SER_RISE) and aud_v <= aud_b + MAX_AUDIBLE_RISE
                and gv["order_free"]["errors"] <= cd["order_free_grace"]["need_at_most"] and gv["official"]["errors"] <= cd["official_grace"]["need_at_most"]
                and s1_ins <= MAX_CHORD_INSERTIONS["S1"])
    ce = {}
    for key, bk, vk in (("S3", "base_S3", "v9_S3"), ("S4", "base_S4", "v9_S4")):
        bb, aa = grace_sub(D[bk]), grace_sub(D[vk])
        ce[key] = {"base": bb, "v9": aa, "need_at_most": bb + MAX_GRACE_SUB_RISE[key], "ok": aa <= bb + MAX_GRACE_SUB_RISE[key]}
    ce["ok"] = all(v["ok"] for k, v in ce.items() if k != "ok")
    eb, ev = D["base_e1"]["symphony"], D["v9_e1"]["symphony"]
    cf = {"parts_ending_on_time": {"base": eb["parts_ending_on_time"], "v9": ev["parts_ending_on_time"], "need": eb["parts_gt"]},
          "mean_onset_f1": {"base": eb["mean_onset_f1"], "v9": ev["mean_onset_f1"], "need_at_least": eb["mean_onset_f1"] - MAX_ONSET_F1_DROP},
          "mean_bar_pitch_f1": {"base": eb["mean_bar_pitch_f1"], "v9": ev["mean_bar_pitch_f1"], "need_at_least": eb["mean_bar_pitch_f1"] - MAX_BAR_F1_DROP},
          "chord_tokens_emitted": {"base": eb.get("chord_tokens_emitted", 0), "v9": ev.get("chord_tokens_emitted"), "need": 0}}
    cf["ok"] = (ev["parts_ending_on_time"] == eb["parts_gt"] and ev["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_ONSET_F1_DROP
                and ev["mean_bar_pitch_f1"] >= eb["mean_bar_pitch_f1"] - MAX_BAR_F1_DROP and (ev.get("chord_tokens_emitted") or 0) == 0
                and ev.get("chord_tokens_emitted") is not None)
    adopted = ca["ok"] and cb["ok"] and cc["ok"] and cd["ok"] and ce["ok"] and cf["ok"]
    also = {"S2": {k: (J(f"{d}/camera_test.json") or {}).get("metrics", {}).get("SER") for k, d in (("base", args.base_eval), ("v9", args.v9_eval))},
            "validation_SER": {k: (J(f"{d}/primus_val.json") or {}).get("metrics", {}).get("SER") for k, d in (("base", args.base_eval), ("v9", args.v9_eval))},
            "S1_tie_row": {k: ((D[t] or {}).get("official") or {}).get("errors") for k, t in (("base", "base_tie"), ("v9", "v9_tie"))},
            "C1_real_cells": {"base": D["base_c1_real"]["cells"], "v9": D["v9_c1_real"]["cells"]}, "C1_synth_cells": vs["cells"],
            "C2_development_page1": {"base": BASE_C2["p001"], "v9": {k: p1.get(k) for k in ("chord_recall", "chord_precision", "bar_pitch_f1", "top_note_acc", "in_crop")}},
            "truth_sha256": digest, "truth_reconciled_by": truth["typing"]["reconciled_by"], "truth_hash_file": TRUTH_HASH_FILE}
    out = {"design_iteration": "D37", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted, "demo_acceptance": cbp,
           "clauses": {"a_C1": ca, "b_C2_held_out": cb, "c_P1_P2": cc, "d_S1_guards": cd, "e_S3_S4_grace": ce, "f_E1": cf},
           "also_reported": also, "inputs": need, "base_c2_read": {"source": args.base_c2, "pages": BASE_C2}}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    pc = lambda x: "n/a" if x is None else f"{100 * x:.3f} %"
    print(f"D37 verdict: (a) C1-real recall {br['chord_recall']} -> {vr['chord_recall']} (>= {C1_REAL_MIN_RECALL}), precision {vr['chord_precision']} "
          f"(>= {C1_REAL_MIN_PRECISION}), chordal bar F1 {bf1} -> {vf1} (>= {ca['C1_real_chordal_bar_pitch_f1']['need_at_least']:.3f}); "
          f"C1-synth recall {vs['official']['chord_recall']} (>= {C1_SYNTH_MIN_RECALL}), (>= 4, half/whole) {hollow['recall']}  {'PASS' if ca['ok'] else 'FAIL'}")
    for page in ("p005", "p050"):
        c = cb[page]
        print(f" (b) {page}: chord recall {c['chord_recall']['base']} -> {c['chord_recall']['v9']}, precision {c['chord_precision']['v9']}, "
              f"bar F1 {c['bar_pitch_f1']['base']} -> {c['bar_pitch_f1']['v9']} (>= {c['bar_pitch_f1']['need_at_least']})  {'PASS' if c['ok'] else 'FAIL'}")
    print(f" (b') demo: bars with both staves F1 >= 0.6: {both} of 8 (>= {DEMO_MIN_BARS_BOTH_STAVES}); bell F1 onsets {bells} (>= {DEMO_MIN_BELL_ONSETS})  "
          f"{'PASS' if cbp['ok'] else 'FAIL'} (reported, not adoption)")
    print(f" (c) P1 {pc(cc['P1_clean']['base'])} -> {pc(cc['P1_clean']['v9'])} (chord ins {cc['P1_clean']['chord_insertions']['v9']}); "
          f"P2 {pc(cc['P2_clean']['base'])} -> {pc(cc['P2_clean']['v9'])} (ins {cc['P2_clean']['chord_insertions']['v9']}); "
          f"P2 photo {pc(cc['P2_photo']['base'])} -> {pc(cc['P2_photo']['v9'])}  {'PASS' if cc['ok'] else 'FAIL'}")
    print(f" (d) S1 final-aside {pc(fb)} -> {pc(fv)}; audible {aud_b} -> {aud_v}; order-free grace {gb['order_free']['errors']} -> {gv['order_free']['errors']}; "
          f"official {gb['official']['errors']} -> {gv['official']['errors']}; chord ins {s1_ins}  {'PASS' if cd['ok'] else 'FAIL'}")
    print(f" (e) grace subs S3 {ce['S3']['base']} -> {ce['S3']['v9']}, S4 {ce['S4']['base']} -> {ce['S4']['v9']}  {'PASS' if ce['ok'] else 'FAIL'}")
    print(f" (f) E1 parts {cf['parts_ending_on_time']['base']} -> {cf['parts_ending_on_time']['v9']}, onset F1 {cf['mean_onset_f1']['base']} -> {cf['mean_onset_f1']['v9']}, "
          f"bar F1 {cf['mean_bar_pitch_f1']['base']} -> {cf['mean_bar_pitch_f1']['v9']}, chord tokens {cf['chord_tokens_emitted']['v9']}  {'PASS' if cf['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT v9" if adopted else "KEEP v8")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
