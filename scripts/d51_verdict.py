"""D51 verdict - a part's key signature read consistently from system to system. Rule written and committed before the test
pages are read (they are read once, in the same run as D49 and D50).

Why. Reader v8 misreads the key at the start of some systems of a part, and the semantic encoding writes absolute
pitches, so that staff's notes come out in the wrong key: on Mendelssohn's page 12 (E major throughout) 7 of 11 staves
were read in D major, G major or no key; on the development pages 0.76 of the systems' keys were right.

The change (opt-in). OMR_KEY_SMOOTH=1 (omr/inference/keys.py, in PagePipeline.recognize, pages whose systems hold one
staff each): a key read on one system only takes the key of the longer neighbouring run, a missing key the previous
system's; the staff's notes spelled with the old key's alteration take the new key's, except on a line or space an
accidental earlier in the bar had altered. Development (Mendelssohn 1, 6, 12, v8): keys right 0.76 -> 1.00 of 33 systems,
pitch 0.749 -> 0.761, strict note F1 0.480 -> 0.491; page 6's real change to E major for four systems kept.

The rule. Adopt OMR_KEY_SMOOTH=1 for single-staff parts only if, on the D49 test pages (Tchaikovsky Op. 35, 52 / 61 / 70,
frozen truth), with reader v8:
  (a) the systems' keys right at least as often as without it and for at least 0.95 of the typed systems;
  (b) pitch accuracy of the paired notes and strict note F1 each at least without it;
  (c) guard: P1 clean (80 pages, seed 0, keySignature-CM ignored) staff-level SER with it at most without it.

    python scripts/d51_verdict.py --out output/violin_eval/d51_verdict.json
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
    ap.add_argument("--dir", default="output/violin_eval")
    ap.add_argument("--out", default="output/violin_eval/d51_verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"base": f"{d}/test_v8.json", "new": f"{d}/test_v8_keys.json", "p1_base": f"{d}/p1_v8.json", "p1_new": f"{d}/p1_v8_keys.json"}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    b, n = D["base"]["all"], D["new"]["all"]
    ca = {"key_right": [b["key_right"], n["key_right"]], "systems": n["key_systems"]}
    ca["ok"] = (n["key_right"] or 0) >= (b["key_right"] or 0) and (n["key_right"] or 0) >= 0.95
    cb = {"pitch_acc": [b["pitch_acc"], n["pitch_acc"]], "note_f1": [b["note_f1"], n["note_f1"]]}
    cb["ok"] = (n["pitch_acc"] or 0) >= (b["pitch_acc"] or 0) and n["note_f1"] >= b["note_f1"]
    p1b, p1n = D["p1_base"]["staff_level"]["SER"], D["p1_new"]["staff_level"]["SER"]
    cc = {"p1_SER": [p1b, p1n], "ok": p1n <= p1b}
    adopted = ca["ok"] and cb["ok"] and cc["ok"]
    out = {"design_iteration": "D51", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_keys": ca, "b_pitch_f1": cb, "c_p1_guard": cc}, "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in out["clauses"].items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    print("VERDICT:", "ADOPT OMR_KEY_SMOOTH for single-staff parts" if adopted else "KEEP it opt-in")
    return 0


if __name__ == "__main__":
    sys.exit(main())
