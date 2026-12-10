"""D43 verdict - reader v9 with its chord tones snapped to the printed noteheads. Rule written and committed before the run.

Why. D37's reader v9 learned to emit chord tones but places many a staff step off: on its development pages (C1-synth
seed 72, the set its epoch rule used) chord-tone recall 0.395 at precision 0.431, and in stacks of the right size 825
chord tones were exact, 615 one step off and 172 two steps off. omr/inference/chord_snap.py places each stack's chord
tones where the column's ink profile has heads (a tone with no head is dropped; up to two missed heads are added). Its
settings were chosen on the development pages only (scripts/d43_snap_dev.py; output/d43/dev_grid*.json): there v9 alone
SER 0.2571, recall 0.395, precision 0.431, bar pitch F1 0.724; v9 with the snap SER 0.1739, recall 0.643, precision
0.744, bar pitch F1 0.820. D37's held-out sets (C1-synth seed 71, C1-real, C2 pages 5 and 50) are read once by the v9
chain and are not read again here; D43 has its own, made after the settings were fixed.

The change. OMR_CHORD_SNAP=1 in omr/inference/page.py PagePipeline.recognize (default off); adopting D43 makes reader v9
(runs/crnn_v9/best.pt, assets/recognizer/tie_rescoring_v9.json) with the snap the default reader.

The rule. Adopt only if, on CPU, one read each:
  (a) C1-synth-b (data/synth_chords_snap_test: scripts/gen_synthetic.py pages --seed 73 --p-chord 0.35 --grand-staff-frac
      0.6 --n 30, the first 40 pages by file name: 284 staves, 2,801 chord tones; meta.json sha256 6b91013e...; rendered
      after the settings were fixed; scripts/eval_chords.py c1 --meta): with v9, the snap cuts the chord-tone error
      (1 - the F1 of chord-tone recall and precision) by at least 25 % relative, does not raise the staff SER, and reaches
      chord-tone precision >= 0.65;
  (b) C2b (assets/benchmarks/rach2_piano_chords_d43.json: the concerto's piano staves on pages 41 and 47, ranks 2 and 3 of
      D37's census, typed twice independently, reconciled and frozen - its sha256 in rach2_piano_chords_d43.sha256 -
      before this script reads any score of those pages; scripts/eval_chords.py c2), EACH page: v9 with the snap reaches a
      bar pitch F1 at least the default reader's + 0.05 (v8, or v9 if D37 adopted it) and at least v9 alone's, at
      chord-tone precision >= 0.60;
  (c) guards: v9's own - D37's clauses c (P1 / P2), d (S1), e (S3 / S4 grace) and f (E1) as the v9 chain measured them
      (output/eval_v9/verdict.json), each PASS; the snap's - P1 clean and P2 clean (seed 0, 80 pages, keySignature-CM
      ignored), read here with v9 twice (snap off / on, the same CPU code): staff SER with the snap at most v9 alone's +
      0.05 points; E1 (scripts/eval_symphony.py, 16 measures), read here twice the same way: 48 of 48 parts on time with
      mean onset F1 and bar pitch F1 each at least v9 alone's - 0.01.
Reported, not ruled: C1-synth-b for v8 and its (size x density) cells, C2's development page 1 with and without the snap.

    python scripts/d43_verdict.py --out output/eval_d43/verdict.json
Exit 0 whether adopted or not; 2 if an input is missing; 3 if the C2b truth is not frozen or differs from its hash.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("Reported, not ruled")[0].strip()
TRUTH = "assets/benchmarks/rach2_piano_chords_d43.json"
TRUTH_HASH_FILE = "assets/benchmarks/rach2_piano_chords_d43.sha256"
C1B_META_SHA = "6b91013e31c17828f448ae44d4047d8e31fb45e9630e47918ba2ecaacf0b2926"
MIN_ERROR_CUT = 0.25
MIN_C1B_PRECISION = 0.65
MIN_C2B_F1_GAIN = 0.05
MIN_C2B_PRECISION = 0.60
MAX_PAGE_SER_RISE = 0.05 / 100
MAX_E1_DROP = 0.01


def sha256(path):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def J(path):
    p = os.path.join(ROOT, path)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def f1(r, p):
    r, p = r or 0.0, p or 0.0
    return 0.0 if r + p == 0 else 2 * r * p / (r + p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/eval_d43")
    ap.add_argument("--v9-chain", default="output/eval_v9")
    ap.add_argument("--out", default="output/eval_d43/verdict.json")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, TRUTH_HASH_FILE)):
        print(f"refusing to run: {TRUTH_HASH_FILE} is missing (the C2b truth is not frozen)")
        return 3
    frozen = open(os.path.join(ROOT, TRUTH_HASH_FILE), encoding="utf-8").read().split()[0].strip().lower()
    truth = J(TRUTH)
    if truth is None or not truth.get("typing", {}).get("reconciled_by") or sha256(TRUTH) != frozen:
        print(f"refusing to run: {TRUTH} is missing, not reconciled, or differs from the frozen {frozen}")
        return 3
    d, v = args.dir, args.v9_chain
    need = {"c1b_v9": f"{d}/c1b_v9.json", "c1b_snap": f"{d}/c1b_v9_snap.json", "c1b_v8": f"{d}/c1b_v8.json",
            "c2b_v8": f"{d}/c2b_v8.json", "c2b_v9": f"{d}/c2b_v9.json", "c2b_snap": f"{d}/c2b_v9_snap.json",
            "p1_snap": f"{d}/pages_clean_snap.json", "p2_snap": f"{d}/corpus_clean_snap.json", "e1_snap": f"{d}/symphony_snap.json",
            "p1_v9": f"{d}/pages_clean_v9.json", "p2_v9": f"{d}/corpus_clean_v9.json", "e1_v9": f"{d}/symphony_v9.json",
            "d37": f"{v}/verdict.json"}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, x in D.items() if x is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    for k in ("c2b_v8", "c2b_v9", "c2b_snap"):
        if D[k].get("truth_sha256") != frozen:
            print(f"refusing to run: {need[k]} was scored against another truth ({D[k].get('truth_sha256')})")
            return 3
    if D["c1b_v9"].get("meta_sha256") not in (None, C1B_META_SHA) or D["c1b_snap"].get("meta_sha256") not in (None, C1B_META_SHA):
        print("refusing to run: C1-synth-b's meta differs from the committed one")
        return 3
    o9, os_ = D["c1b_v9"]["official"], D["c1b_snap"]["official"]
    e9, es = 1 - f1(o9["chord_recall"], o9["chord_precision"]), 1 - f1(os_["chord_recall"], os_["chord_precision"])
    cut = (e9 - es) / e9 if e9 > 0 else 0.0
    ca = {"chord_error_v9": e9, "chord_error_snap": es, "relative_cut": cut, "need_cut_at_least": MIN_ERROR_CUT,
          "SER": {"v9": o9["SER"], "snap": os_["SER"]}, "precision_snap": os_["chord_precision"], "need_precision": MIN_C1B_PRECISION,
          "recall": {"v9": o9["chord_recall"], "snap": os_["chord_recall"]}, "precision": {"v9": o9["chord_precision"], "snap": os_["chord_precision"]},
          "bar_pitch_f1": {"v9": o9.get("bar_pitch_f1"), "snap": os_.get("bar_pitch_f1")}}
    ca["ok"] = cut >= MIN_ERROR_CUT and os_["SER"] <= o9["SER"] and (os_["chord_precision"] or 0) >= MIN_C1B_PRECISION
    default_is_v9 = bool(D["d37"].get("adopted"))
    base_key = "c2b_v9" if default_is_v9 else "c2b_v8"
    cb = {"default_reader": "v9" if default_is_v9 else "v8"}
    for p in ("p041", "p047"):
        g = lambda k: (D[k].get("pages", {}).get(p) or {})
        b, n9, s = g(base_key), g("c2b_v9"), g("c2b_snap")
        row = {"bar_pitch_f1": {"default": b.get("bar_pitch_f1"), "v9": n9.get("bar_pitch_f1"), "snap": s.get("bar_pitch_f1"), "v8": g("c2b_v8").get("bar_pitch_f1")},
               "chord_recall": {"v8": g("c2b_v8").get("chord_recall"), "v9": n9.get("chord_recall"), "snap": s.get("chord_recall")},
               "chord_precision": {"v8": g("c2b_v8").get("chord_precision"), "v9": n9.get("chord_precision"), "snap": s.get("chord_precision")},
               "need_f1_at_least": None if b.get("bar_pitch_f1") is None else max(b["bar_pitch_f1"] + MIN_C2B_F1_GAIN, n9.get("bar_pitch_f1") or 0),
               "need_precision": MIN_C2B_PRECISION}
        row["ok"] = (s.get("bar_pitch_f1") is not None and b.get("bar_pitch_f1") is not None
                     and s["bar_pitch_f1"] >= b["bar_pitch_f1"] + MIN_C2B_F1_GAIN and s["bar_pitch_f1"] >= (n9.get("bar_pitch_f1") or 0)
                     and (s.get("chord_precision") or 0) >= MIN_C2B_PRECISION)
        cb[p] = row
    cb["ok"] = cb["p041"]["ok"] and cb["p047"]["ok"]
    cl = D["d37"].get("clauses", {})
    v9_guards = {k: bool((cl.get(k) or {}).get("ok")) for k in ("c_P1_P2", "d_S1_guards", "e_S3_S4_grace", "f_E1")}
    p1s, p19 = D["p1_snap"]["staff_level"]["SER"], D["p1_v9"]["staff_level"]["SER"]
    p2s, p29 = D["p2_snap"]["staff_level"]["SER"], D["p2_v9"]["staff_level"]["SER"]
    es_, ev_ = D["e1_snap"]["symphony"], D["e1_v9"]["symphony"]
    e1_ok = (es_["parts_ending_on_time"] == es_["parts_gt"] and es_["mean_onset_f1"] >= ev_["mean_onset_f1"] - MAX_E1_DROP
             and es_["mean_bar_pitch_f1"] >= ev_["mean_bar_pitch_f1"] - MAX_E1_DROP)
    cc = {"v9_guards_from_D37": v9_guards, "P1_clean_SER": {"v9": p19, "snap": p1s, "need_at_most": p19 + MAX_PAGE_SER_RISE},
          "P2_clean_SER": {"v9": p29, "snap": p2s, "need_at_most": p29 + MAX_PAGE_SER_RISE},
          "E1": {"parts_on_time": [es_["parts_ending_on_time"], es_["parts_gt"]], "onset_f1": {"v9": ev_["mean_onset_f1"], "snap": es_["mean_onset_f1"]},
                 "bar_pitch_f1": {"v9": ev_["mean_bar_pitch_f1"], "snap": es_["mean_bar_pitch_f1"]}, "ok": e1_ok}}
    cc["ok"] = all(v9_guards.values()) and p1s <= p19 + MAX_PAGE_SER_RISE and p2s <= p29 + MAX_PAGE_SER_RISE and e1_ok
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    also = {"C1b_v8": D["c1b_v8"]["official"], "C1b_cells_snap": D["c1b_snap"].get("cells"), "C1b_cells_v9": D["c1b_v9"].get("cells"),
            "C2_page1_dev": {r: ((J(f"{d}/c2_p001_{r}.json") or {}).get("pages", {}).get("p001")) for r in ("v8", "v9", "v9_snap")}}
    out = {"design_iteration": "D43", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_C1_synth_b": ca, "b_C2b_held_out": cb, "c_guards": cc}, "also_reported": also, "inputs": need,
           "truth_sha256": frozen}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D43 verdict: (a) C1-synth-b chord error {e9:.4f} -> {es:.4f} (cut {100 * cut:.1f} %), SER {o9['SER']:.4f} -> {os_['SER']:.4f}, "
          f"precision {os_['chord_precision']:.3f}  {'PASS' if ca['ok'] else 'FAIL'}")
    for p in ("p041", "p047"):
        r = cb[p]
        print(f" (b) {p}: bar pitch F1 v8 {r['bar_pitch_f1']['v8']} v9 {r['bar_pitch_f1']['v9']} snap {r['bar_pitch_f1']['snap']} (need {r['need_f1_at_least']}); "
              f"precision snap {r['chord_precision']['snap']}  {'PASS' if r['ok'] else 'FAIL'}")
    print(f" (c) v9 guards {v9_guards}; P1 {p19:.5f} -> {p1s:.5f}; P2 {p29:.5f} -> {p2s:.5f}; E1 {cc['E1']}  {'PASS' if cc['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT reader v9 with the chord snap" if adopted else "KEEP the default reader")
    print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
