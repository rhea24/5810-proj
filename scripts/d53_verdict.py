"""D53 verdict - a chord-aware violin-part reader that also reads open heads on ledger lines. Rule written and committed
before the test pages are read.

Why. The violin part's chords (double, triple, quadruple stops) were not read, ledger-line notes were still poorly
read and bars came out short (half notes read as much shorter). D53's diagnosis (scripts/d53_diag.py, the typed
pages read by the violin stack with the adopted bar repair): reader v12v has no chord token - each of 244 typed stacks came
out as one note, more often neither the top nor a lower tone than either (93 of 124 on Tchaikovsky 54 / 62 / 65 / 74);
on Mendelssohn's opening theme the half and dotted-half notes high on ledger lines (an open head with a ledger line through
it) are dropped or read as quarters (page 1: E6 half -> G6 quarter, B5 dotted half lost), which the bar repair cannot
undo - the bar is short by a note the reader never wrote; notes on three or more ledger lines are read a ledger line low
or with the wrong accidental.

The change. Reader v13v: v12v fine-tuned (scripts/run_d53_train.sh) with the vocabulary semantic_v7v (v6v + chord tones
G3..C8), 1,561 synthetic violin staves with stops on a fifth of the notes and three times the open heads above the staff
(scripts/make_violin_synth.py --chords), the D49 violin staves, and 155 typed violin staves with their chord tones
(Mendelssohn 2, 4, 7, 9, 11, 13; the spent Tchaikovsky test pages 52, 61, 70, 59, 66, 73, 54, 62, 65); the epoch chosen on
the development pages (Mendelssohn 1, 6, 12; Tchaikovsky 55, 74) by the sum of the two sets' strict note F1 and the
Tchaikovsky set's chord-tone F1, before the test read (output/d53/choice.json). Amended before any test read: the
first run (scripts/run_d53_train.sh, resumed at batch 16) started the new chord rows at the safe default logit (-64.7)
and after an epoch wrote no chord tone (the biases moved to -64.66); the reader is run 2 (scripts/run_d53_train2.sh:
each chord-<pitch> row starts from its pitch's note rows, --chord-rows-from-notes; batch 16, four epochs); the clauses
below are unchanged. Read like v12v: the violin stack
(OMR_CROP_TALL, OMR_PAGE_TILT, OMR_PAGE_TRACK_EXTENT, OMR_KEY_SMOOTH, OMR_ACCIDENTAL_CARRY) and the adopted bar repair.

The rule. Make v13v the violin-part reader in place of v12v only if, on the D53 test pages pooled - Tchaikovsky Op. 35
pages 53, 64, 67, 72 and Mendelssohn Op. 64 page 3 (two independent T2-V typings each, adjudicated against the page, frozen
by assets/benchmarks/d53_test.sha256 before either reader read them for a measurement; Mendelssohn's page 3 was read by
the demo pipeline before it was typed, its output never scored or inspected) - each read page by page from the metre in
force (violin_metres.json), against v12v read the same way:
  (a) chord tones (every typed head below a stack's top): recall at least 0.50 and precision at least 0.70;
  (b) strict note F1 at least v12v's + 0.02;
  (c) pitch of the paired notes on three or more ledger lines at least v12v's (when the pages hold at least 40; else
      reported only);
  (d) typed open heads (half, dotted half, whole) read with their value, unread ones counting as misses, at least v12v's
      share + 0.05 (when the pages hold at least 20; else reported only);
  (e) onsets right (the bar repair's timing) at least v12v's - 0.01;
  (f) no test page's strict note F1 lower than v12v's by more than 0.02;
  (g) guard: P1 clean (80 pages, seed 0, the tall crop; keySignature-CM, tuplet-start-3, tuplet-end ignored) staff-level SER
      with v13v at most v12v's + 0.5 points.

    python scripts/d53_verdict.py --out output/d53/test/verdict.json
"""
import argparse
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULE = __doc__.split("The rule.")[1].split("    python")[0].strip()
SETS = ("tchaik", "mendel")


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def pooled(runs):
    c = {}
    pages = {}
    for r in runs:
        for k, v in r["all"]["counts"].items():
            c[k] = c.get(k, 0) + v
        pages.update(r["pages"])
    g = lambda k: c.get(k, 0)
    prec = g("both_ok") / g("read_notes") if g("read_notes") else 0.0
    rec = g("both_ok") / g("truth_notes") if g("truth_notes") else 0.0
    return {"counts": c, "pages": pages,
            "note_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "onset_acc": round(g("onset_ok") / g("paired"), 4) if g("paired") else None,
            "chord_recall": round(g("chord_hit") / g("chord_typed"), 4) if g("chord_typed") else None,
            "chord_precision": round(g("chord_hit") / g("chord_read"), 4) if g("chord_read") else None,
            "chord_typed": g("chord_typed"), "chord_read": g("chord_read"),
            "high_paired": g("high_paired"), "high_acc": round(g("high_pitch_ok") / g("high_paired"), 4) if g("high_paired") else None,
            "hollow_typed": g("hollow_typed"), "hollow_recall": round(g("hollow_ok") / g("hollow_typed"), 4) if g("hollow_typed") else None}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dir", default="output/d53/test")
    ap.add_argument("--out", default="output/d53/test/verdict.json")
    args = ap.parse_args()
    d = args.dir
    need = {f"{r}_{s}": f"{d}/{r}_{s}.json" for r in ("v12v", "v13v") for s in SETS}
    need.update({"p1_v12v": f"{d}/p1_v12v.json", "p1_v13v": f"{d}/p1_v13v.json"})
    D = {k: J(p) for k, p in need.items()}
    missing = [need[k] for k, v in D.items() if v is None]
    if missing:
        print("missing inputs:", missing)
        return 2
    b = pooled([D[f"v12v_{s}"] for s in SETS])
    n = pooled([D[f"v13v_{s}"] for s in SETS])
    cl = {}
    cl["a_chords"] = {"recall": n["chord_recall"], "precision": n["chord_precision"], "typed": n["chord_typed"], "read": n["chord_read"],
                      "v12v": [b["chord_recall"], b["chord_precision"]],
                      "ok": (n["chord_recall"] or 0) >= 0.50 and (n["chord_precision"] or 0) >= 0.70}
    cl["b_note_f1"] = {"note_f1": [b["note_f1"], n["note_f1"]], "ok": n["note_f1"] >= b["note_f1"] + 0.02}
    applies = n["high_paired"] >= 40
    cl["c_high_notes"] = {"pitch": [b["high_acc"], n["high_acc"]], "paired": [b["high_paired"], n["high_paired"]], "applies": applies,
                          "ok": (not applies) or (n["high_acc"] or 0) >= (b["high_acc"] or 0)}
    applies = n["hollow_typed"] >= 20
    cl["d_open_heads"] = {"read_right": [b["hollow_recall"], n["hollow_recall"]], "typed": n["hollow_typed"], "applies": applies,
                          "ok": (not applies) or (n["hollow_recall"] or 0) >= (b["hollow_recall"] or 0) + 0.05}
    cl["e_onsets"] = {"onsets": [b["onset_acc"], n["onset_acc"]], "ok": (n["onset_acc"] or 0) >= (b["onset_acc"] or 0) - 0.01}
    pages = {k: [b["pages"][k]["note_f1"], n["pages"][k]["note_f1"]] for k in b["pages"]}
    cl["f_every_page"] = {"pages": pages, "ok": all(y >= x - 0.02 for x, y in pages.values())}
    sb, sn = D["p1_v12v"]["staff_level"]["SER"], D["p1_v13v"]["staff_level"]["SER"]
    cl["g_p1_guard"] = {"p1_SER": [round(sb, 6), round(sn, 6)], "ok": sn <= sb + 0.005}
    adopted = all(c["ok"] for c in cl.values())
    out = {"design_iteration": "D53", "created": dt.date.today().isoformat(), "rule": RULE, "adopted": adopted, "clauses": cl,
           "pooled": {"v12v": {k: v for k, v in b.items() if k not in ("counts", "pages")},
                      "v13v": {k: v for k, v in n.items() if k not in ("counts", "pages")}},
           "choice": J("output/d53/choice.json"), "inputs": need}
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for k, c in cl.items():
        print(k, {kk: vv for kk, vv in c.items() if kk != "ok"}, "PASS" if c["ok"] else "FAIL")
    print("VERDICT:", "v13v becomes the violin-part reader" if adopted else "KEEP v12v (v13v opt-in)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
