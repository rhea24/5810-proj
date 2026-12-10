"""D45 verdict - reader v11p: v9 fine-tuned on the twelve typed pages of D44 and fourteen more. Rule written and committed
before the run.

Why. D44 adopted v10p (v9 fine-tuned on twelve typed pages of the concerto's piano staves) as the piano reader: on its
test pages 20, 55, 74 mean bar pitch F1 0.572 (v9 + snap) -> 0.656, top-note accuracy 0.567 -> 0.708. Its development
scores peaked at epoch 2 of 6 and fell after - the 197 real samples (x20) were being learnt by heart. D45 types fourteen
more pages (29, 32, 35, 42, 44, 48, 51, 65, 71, 72, 73, 88, 95, 97; one typist each, protocol T2) and fine-tunes v9 again
on all twenty-six, the real samples x12 (scripts/run_d45_chain.sh).

The change. Reader v11p (runs/crnn_v11p; the epoch and the snap on / off chosen on the development pages 1, 5, 41, 47, 50
and D44's test pages 20, 55, 74, now development) as the piano reader in place of v10p.

The rule. Adopt v11p as the piano reader only if, on the held-out test pages 37, 63 and 77 (the highest-ranked unused page
of each movement after D44's; typed twice independently under T2, reconciled, frozen by hash before any score of them is
read; scored as C2 onsets by scripts/eval_chords.py c2 against assets/benchmarks/rach2_piano_c2c2.json), each read once
by the page pipeline at 200 dpi:
  (a) the mean bar pitch F1 over the three pages is at least the base's + 0.04, the base being v10p (epoch 2) with the snap;
  (b) no test page's bar pitch F1 falls more than 0.02 below that page's base;
  (c) the mean top-note accuracy is not below the base's.
Reported, not ruled: chord-tone recall / precision, v8's and v9 + snap's rows, the development rows of every candidate.

    python scripts/d45_verdict.py --out output/d45/verdict.json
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
TRUTH = "assets/benchmarks/rach2_piano_c2c2.json"
HASH = "assets/benchmarks/rach2_piano_c2c2.sha256"
MIN_GAIN = 0.04
MAX_PAGE_DROP = 0.02
PAGES = (37, 63, 77)


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/d45")
    ap.add_argument("--out", default="output/d45/verdict.json")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, HASH)):
        print("refusing to run: the test truth is not frozen", HASH)
        return 3
    frozen = open(os.path.join(ROOT, HASH), encoding="utf-8").read().split()[0].strip().lower()
    if hashlib.sha256(open(os.path.join(ROOT, TRUTH), "rb").read()).hexdigest() != frozen:
        print("refusing to run:", TRUTH, "differs from its frozen hash")
        return 3
    need = {k: f"{args.dir}/test_{k}.json" for k in ("v8", "v9_snap", "v10p", "v11p")}
    need["choice"] = f"{args.dir}/choice.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    for k in ("v8", "v9_snap", "v10p", "v11p"):
        shas = {str(r.get("truth_sha256")) for r in D[k]["pages"].values()}
        if shas != {frozen}:
            print(f"refusing to run: {need[k]} scored against {shas}, frozen {frozen}")
            return 3
    mean = lambda k, f: sum((D[k]["pages"][str(p)][f] or 0) for p in PAGES) / len(PAGES)
    base = "v10p"
    ca = {"base": base, "base_mean_f1": mean(base, "bar_pitch_f1"), "v11p_mean_f1": mean("v11p", "bar_pitch_f1"),
          "need_at_least": mean(base, "bar_pitch_f1") + MIN_GAIN,
          "v8_mean_f1": mean("v8", "bar_pitch_f1"), "v9_snap_mean_f1": mean("v9_snap", "bar_pitch_f1")}
    ca["ok"] = ca["v11p_mean_f1"] >= ca["need_at_least"]
    cb = {str(p): {"base": D[base]["pages"][str(p)]["bar_pitch_f1"], "v11p": D["v11p"]["pages"][str(p)]["bar_pitch_f1"]} for p in PAGES}
    cb["ok"] = all((v["v11p"] or 0) >= (v["base"] or 0) - MAX_PAGE_DROP for k, v in cb.items() if k != "ok")
    cc = {"base": mean(base, "top_note_acc"), "v11p": mean("v11p", "top_note_acc")}
    cc["ok"] = cc["v11p"] >= cc["base"]
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D45", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_mean_bar_pitch_f1": ca, "b_every_page": cb, "c_top_note": cc},
           "also_reported": {k: D[k]["pages"] for k in ("v8", "v9_snap", "v10p", "v11p")}, "choice": D["choice"], "inputs": need,
           "truth_sha256": frozen}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D45 verdict: (a) mean bar pitch F1 base {base} {ca['base_mean_f1']:.3f} -> v11p {ca['v11p_mean_f1']:.3f} (need {ca['need_at_least']:.3f}) "
          f"{'PASS' if ca['ok'] else 'FAIL'}; v8 {ca['v8_mean_f1']:.3f}, v9+snap {ca['v9_snap_mean_f1']:.3f}")
    print(f" (b) per page {[(p, round(cb[str(p)]['base'] or 0, 3), round(cb[str(p)]['v11p'] or 0, 3)) for p in PAGES]} {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) top-note accuracy {cc['base']:.3f} -> {cc['v11p']:.3f} {'PASS' if cc['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT v11p as the piano reader" if adopted else "KEEP v10p as the piano reader")
    return 0


if __name__ == "__main__":
    sys.exit(main())
