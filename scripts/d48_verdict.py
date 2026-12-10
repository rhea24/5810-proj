"""D48 verdict - an accidental holds for the rest of its bar. Rule written and committed before the test run.

Why. The reader emits absolute pitches, so a head on a line or space an earlier accidental of its bar altered must come
out altered, with no sign before it. On the concerto's development pages (C2 1/5/50, C2b 41/47, D44's test 20/55/74;
reads output/d44/reads/d45dev_v10p) a carried head was read right 0.527 of the time against 0.722 for a head the key
signature alone spells, and 0.295 of carried heads came out with the key signature's alteration - the carry forgotten.

The change (opt-in, OMR_ACCIDENTAL_CARRY=1; omr/inference/accidentals.py, applied after the chord snap): within a bar, a
head of the same letter and octave as an earlier altered one, read with the key signature's alteration, takes the
alteration in force - unless a sign is printed just left of it, and only when a sign is printed left of the earlier head.
Development (same pages, v10p + snap): mean bar pitch F1 0.722 -> 0.736, no page lower; of the heads it changed, 28 fixed
and 2 broken (without the sign checks 40 and 16).

The rule. Adopt OMR_ACCIDENTAL_CARRY=1 as the default only if:
  (a) D48's test pages (the fourteen D45 training pages, 29 32 35 42 44 48 51 65 71 72 73 88 95 97, one T2 typing each,
      assets/benchmarks/rach2_piano_c2t2.json frozen by its .sha256; reader v10p, which never trained on them, with D43's
      snap): mean bar pitch F1 with the carry at least the default's + 0.005, and no page lower by more than 0.01;
  (b) the same pages: the share of carried heads read right up by at least 0.05, the share of printed heads not down by
      more than 0.01;
  (c) guards (reader v8, its tie rescoring): P1 and P2 clean pages (80 each, seed 0, keySignature-CM ignored) staff SER
      at most and bar pitch F1 at least the default's; E1 (16 measures) 48 of 48 parts on time and mean onset F1 at least
      the default's - 0.005.

    python scripts/d48_verdict.py --out output/d48/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/d48")
    ap.add_argument("--out", default="output/d48/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"t_base": f"{d}/test_base.json", "t_carry": f"{d}/test_carry.json", "e1_base": f"{d}/e1_base.json",
            "e1_carry": f"{d}/e1_carry.json"}
    for k in ("p1", "p2"):
        need[f"{k}_base"] = f"{d}/{k}_base.json"
        need[f"{k}_carry"] = f"{d}/{k}_carry.json"
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    tb, tc = D["t_base"], D["t_carry"]
    drops = {pg: round(tc["pages"][pg]["bar_pitch_f1"] - r["bar_pitch_f1"], 4) for pg, r in tb["pages"].items()}
    ca = {"mean_bar_pitch_f1": [tb["mean_bar_pitch_f1"], tc["mean_bar_pitch_f1"]], "per_page_delta": drops}
    ca["ok"] = tc["mean_bar_pitch_f1"] >= tb["mean_bar_pitch_f1"] + 0.005 and min(drops.values()) >= -0.01
    hb, hc = tb["head_classes"], tc["head_classes"]
    cb = {"carried": [hb["carried"]["read_right"], hc["carried"]["read_right"], hb["carried"]["heads"]],
          "printed": [hb["printed"]["read_right"], hc["printed"]["read_right"], hb["printed"]["heads"]]}
    cb["ok"] = (hc["carried"]["read_right"] >= hb["carried"]["read_right"] + 0.05
                and hc["printed"]["read_right"] >= hb["printed"]["read_right"] - 0.01)
    P = {}
    for k in ("p1", "p2"):
        b, c = D[f"{k}_base"]["staff_level"], D[f"{k}_carry"]["staff_level"]
        P[k] = {"SER": [b["SER"], c["SER"]], "bar_pitch_f1": [b["bar_pitch_f1"], c["bar_pitch_f1"]],
                "ok": c["SER"] <= b["SER"] and c["bar_pitch_f1"] >= b["bar_pitch_f1"]}
    eb, ec = D["e1_base"]["symphony"], D["e1_carry"]["symphony"]
    e1 = {"on_time": [ec["parts_ending_on_time"], ec["parts_gt"]], "onset_f1": [eb["mean_onset_f1"], ec["mean_onset_f1"]]}
    e1["ok"] = ec["parts_ending_on_time"] == ec["parts_gt"] and ec["mean_onset_f1"] >= eb["mean_onset_f1"] - 0.005
    cc = {"P": P, "E1": e1, "ok": all(v["ok"] for v in P.values()) and e1["ok"]}
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D48", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_test_bar_f1": ca, "b_head_classes": cb, "c_guards": cc}, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(f"D48 verdict: (a) bar F1 {tb['mean_bar_pitch_f1']:.4f} -> {tc['mean_bar_pitch_f1']:.4f}, worst page {min(drops.values()):+.4f} "
          f"{'PASS' if ca['ok'] else 'FAIL'}")
    print(f" (b) carried read right {cb['carried'][0]} -> {cb['carried'][1]} of {cb['carried'][2]}, printed {cb['printed'][0]} -> "
          f"{cb['printed'][1]} {'PASS' if cb['ok'] else 'FAIL'}")
    print(f" (c) {P}; E1 {e1} {'PASS' if cc['ok'] else 'FAIL'}")
    print("VERDICT:", "ADOPT OMR_ACCIDENTAL_CARRY" if adopted else "KEEP it opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
