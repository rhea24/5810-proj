"""D44 verdict - reader v10p: v9 fine-tuned on the concerto's own piano staves. Rule written and committed before the run.

Why. On the five typed piano pages (1, 5, 41, 47, 50; C2 / C2b, development since D43) v9 reads the right number of onsets
but the wrong pitches: full-pitch bar F1 0.672, letters and octaves only 0.754; the key signatures disagree from staff to
staff (page 47, four sharps, read as one to four); 300 dpi changes nothing (0.673). No reader so far has seen this engraving.
D44 types the piano staves of twelve other pages of the score (protocol T2, scripts/piano_t2_skeleton.py; pages 21, 27, 28,
36, 49, 53, 62, 85, 86, 87, 105, 110, one typist each), turns them into crops the pipeline itself cuts and labels under
D37's chordified convention (scripts/piano_t2_labels.py; prefix crops of the first k bars added) and fine-tunes v9 on them
beside its own chord data and 8,000 PRIMUS incipits (scripts/run_d44_chain.sh).

The change. Reader v10p (runs/crnn_v10p, the epoch and the chord snap on / off chosen on the development pages 1, 5, 41,
47, 50 by their mean bar pitch F1) as the reader of the piano staves; v8 stays the reader of every other staff.

The rule. Adopt v10p as the piano reader only if, on the held-out test pages 20, 55 and 74 (the highest-ranked unused page
of each movement in D37's census; typed twice independently under T2, reconciled, frozen by hash before any score of them
is read; scored as C2 onsets by scripts/eval_chords.py c2 against assets/benchmarks/rach2_piano_c2c.json), each read once
by the page pipeline at 200 dpi:
  (a) the mean bar pitch F1 over the three pages is at least the base's + 0.08, the base being the better (on that mean) of
      v8 and of v9 with the chord snap (D43);
  (b) every test page's bar pitch F1 is at least that page's base;
  (c) the mean top-note accuracy is not below the base's.
Reported, not ruled: chord-tone recall / precision, the development rows of every candidate, v10p's PRIMUS validation SER.

    python scripts/d44_verdict.py --out output/d44/verdict.json
Exit 0 whether adopted or not; 2 if an input is missing; 3 if the test truth is not frozen or an input was scored against
another truth.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("Reported, not ruled")[0].strip()
TRUTH = "assets/benchmarks/rach2_piano_c2c.json"
HASH = "assets/benchmarks/rach2_piano_c2c.sha256"
MIN_GAIN = 0.08
PAGES = (20, 55, 74)


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/d44")
    ap.add_argument("--out", default="output/d44/verdict.json")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, HASH)):
        print("refusing to run: the test truth is not frozen", HASH)
        return 3
    frozen = open(os.path.join(ROOT, HASH), encoding="utf-8").read().split()[0].strip().lower()
    if hashlib.sha256(open(os.path.join(ROOT, TRUTH), "rb").read()).hexdigest() != frozen:
        print("refusing to run:", TRUTH, "differs from its frozen hash")
        return 3
    need = {k: f"{args.dir}/test_{k}.json" for k in ("v8", "v9_snap", "v10p")}
    need["choice"] = f"{args.dir}/choice.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    for k in ("v8", "v9_snap", "v10p"):
        shas = {str(r.get("truth_sha256")) for r in D[k]["pages"].values()}
        if shas != {frozen}:
            print(f"refusing to run: {need[k]} scored against {shas}, frozen {frozen}")
            return 3
    mean = lambda k, f: sum((D[k]["pages"][str(p)][f] or 0) for p in PAGES) / len(PAGES)
    base = max(("v8", "v9_snap"), key=lambda k: mean(k, "bar_pitch_f1"))
    ca = {"base": base, "base_mean_f1": mean(base, "bar_pitch_f1"), "v10p_mean_f1": mean("v10p", "bar_pitch_f1"),
          "need_at_least": mean(base, "bar_pitch_f1") + MIN_GAIN,
          "v8_mean_f1": mean("v8", "bar_pitch_f1"), "v9_snap_mean_f1": mean("v9_snap", "bar_pitch_f1")}
    ca["ok"] = ca["v10p_mean_f1"] >= ca["need_at_least"]
    cb = {str(p): {"base": D[base]["pages"][str(p)]["bar_pitch_f1"], "v10p": D["v10p"]["pages"][str(p)]["bar_pitch_f1"]} for p in PAGES}
    cb["ok"] = all((v["v10p"] or 0) >= (v["base"] or 0) for k, v in cb.items() if k != "ok")
    cc = {"base": mean(base, "top_note_acc"), "v10p": mean("v10p", "top_note_acc")}
    cc["ok"] = cc["v10p"] >= cc["base"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D44", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_mean_bar_pitch_f1": ca, "b_every_page": cb, "c_top_note": cc},
           "also_reported": {k: D[k]["pages"] for k in ("v8", "v9_snap", "v10p")}, "choice": D["choice"], "inputs": need,
           "truth_sha256": frozen}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D44 verdict: (a) mean bar pitch F1 base {base} {ca['base_mean_f1']:.3f} -> v10p {ca['v10p_mean_f1']:.3f} (need {ca['need_at_least']:.3f}) "
          f"{'PASS' if ca['ok'] else 'FAIL'}; v8 {ca['v8_mean_f1']:.3f}, v9+snap {ca['v9_snap_mean_f1']:.3f}")
    print(f" (b) per page {[(p, round(cb[str(p)]['base'] or 0, 3), round(cb[str(p)]['v10p'] or 0, 3)) for p in PAGES]} {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) top-note accuracy {cc['base']:.3f} -> {cc['v10p']:.3f} {'PASS' if cc['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT v10p as the piano reader" if adopted else "KEEP the current readers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
