"""D49 verdict - a violin-part reader: written values and the notes above the staff. Rule written and committed before
the test pages are read.

Why. On the Mendelssohn Op. 64 violin part (Auer, Carl Fischer 1917; development pages 1, 6, 12, T2-V typings) reader v8
gets 0.60 of the written values right - quarters read as eighths 107 times, eighths as sixteenths 21 - because the
engraving sets its notes closer than the training renders (a crop stretched 1.3x: values 0.60 -> 0.80, but pitches
0.82 -> 0.73); notes on three or four ledger lines get 0.57 of their pitches right; the semantic vocabulary stops at F6,
so no note above the fourth ledger line can be written; the crop stops 4 spacings above the staff.

The change. Reader v12v: v8 fine-tuned with the vocabulary extended to C8 (semantic_v6v), 1,736 synthetic violin staves
reaching the seventh ledger line (scripts/make_violin_synth.py) cut with the tall crop (OMR_CROP_TALL=1: up to 8 spacings
above the staff, split at the emptiest band between staves), a horizontal squeeze of half the training staves (note
spacing must not decide a value), and - run B - the typed staves of six Mendelssohn pages; the run and epoch chosen on the
development pages by strict note F1 (output/violin_eval/choice_d49.json). Read with OMR_CROP_TALL=1.

The rule. Adopt v12v with OMR_CROP_TALL=1 as the reader of single-staff parts (the --part layout) only if, on the test
pages (Tchaikovsky Op. 35, solo violin part, pages 52, 61, 70: two independent T2-V typings reconciled against the page,
frozen by assets/benchmarks/tchaik35_t2_test.sha256 before any recognizer read the pages), against v8 with the default
crop:
  (a) strict note F1 (pitch and written value right, over the typed and the read notes) at least v8's + 0.15;
  (b) the written value right for at least v8's share + 0.15 of the paired notes;
  (c) the pitch right on notes standing on three or more ledger lines for at least v8's share + 0.15 (when the test pages
      hold at least 20 such notes; otherwise reported only);
  (d) every test page's strict note F1 above v8's;
  (e) guard: P1 clean (80 pages, seed 0, keySignature-CM ignored) staff-level SER with v12v and the tall crop at most v8's
      + 0.5 points.

    python scripts/d49_verdict.py --out output/violin_eval/d49_verdict.json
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
    ap.add_argument("--out", default="output/violin_eval/d49_verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {"base": f"{d}/test_v8.json", "new": f"{d}/test_v12v.json", "p1_base": f"{d}/p1_v8.json", "p1_new": f"{d}/p1_v12v.json"}
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    b, n = D["base"], D["new"]
    ba, na = b["all"], n["all"]
    ca = {"note_f1": [ba["note_f1"], na["note_f1"]], "ok": na["note_f1"] >= ba["note_f1"] + 0.15}
    cb = {"dur_acc": [ba["dur_acc"], na["dur_acc"]], "ok": (na["dur_acc"] or 0) >= (ba["dur_acc"] or 0) + 0.15}
    hb = {"3-4": b["by_ledger"]["3-4"], "5+": b["by_ledger"]["5+"]}
    hn = {"3-4": n["by_ledger"]["3-4"], "5+": n["by_ledger"]["5+"]}

    def pooled(h):
        paired = sum((v["recall"] or 0) * v["truth_notes"] for v in h.values())
        ok = sum((v["pitch_acc"] or 0) * (v["recall"] or 0) * v["truth_notes"] for v in h.values())
        return paired, ok
    pb, okb = pooled(hb)
    pn, okn = pooled(hn)
    n_high = sum(v["truth_notes"] for v in hb.values())
    acc_b = okb / pb if pb else 0.0
    acc_n = okn / pn if pn else 0.0
    cc = {"notes_on_3plus_ledger_lines": n_high, "pitch_acc": [round(acc_b, 4), round(acc_n, 4)], "applies": n_high >= 20}
    cc["ok"] = (acc_n >= acc_b + 0.15) if cc["applies"] else True
    pages = {k: [b["pages"][k]["note_f1"], n["pages"][k]["note_f1"]] for k in b["pages"]}
    cd = {"pages": pages, "ok": all(v[1] > v[0] for v in pages.values())}
    p1b, p1n = D["p1_base"]["staff_level"]["SER"], D["p1_new"]["staff_level"]["SER"]
    ce = {"p1_SER": [p1b, p1n], "ok": p1n <= p1b + 0.005}
    adopted = all(c["ok"] for c in (ca, cb, cc, cd, ce))
    out = {"design_iteration": "D49", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted,
           "clauses": {"a_note_f1": ca, "b_written_value": cb, "c_high_notes": cc, "d_every_page": cd, "e_p1_guard": ce},
           "inputs": need, "choice": J(f"{d}/choice_d49.json")}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in out["clauses"].items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    print("VERDICT:", "ADOPT v12v + OMR_CROP_TALL for single-staff parts" if adopted else "KEEP v8 (v12v opt-in)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
