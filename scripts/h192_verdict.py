"""Verdict for the 192-px reader (v5h192; midterm report, iteration 4), under the rule written BEFORE its training run.

Hypothesis (from facts measured on the proposal's reader v3 and on v5, output/eval_v5h192/facts_before.json): at the
128-px input a staff space is ~16 px, so after the network's 16x height reduction one feature row spans a whole staff
space; notes far above or below the staff (ledger lines) and small accidental signs get one or two rows. Pitch errors are
the largest remaining error class on real-music pages (P2: 386 note pitch errors for v5, 148 of them on ledger lines).
A 192-px input (12 feature rows of ~0.67 staff space) should read pitch better there.

Rule (fixed before training; bounds computed from v5's archived artifacts):
  (a) PRIMARY  P2 clean note pitch errors (right duration, wrong pitch) fall by at least 15 % against v5 (386 -> <= 328).
  (b)          S1 note pitch errors do not rise (v5: 179).
  (c) guard    S1 SER with the final barline set aside rises by at most 0.02 points.
  (d) guard    P1 and P2 clean staff-level SER each rise by at most 0.2 points.
  (e) guard    E1 keeps 48 of 48 parts on time and its mean note-onset F1 falls by at most 0.01.
Adopt v5h192 only if every clause holds; otherwise v5 stays the reader.

    python scripts/h192_verdict.py --out output/eval_v5h192/verdict.json
"""
import argparse
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
spec = importlib.util.spec_from_file_location("h192_facts", os.path.join(ROOT, "scripts", "h192_facts.py"))
facts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(facts)
from omr.eval.metrics import symbol_error_rate  # noqa: E402

J = lambda p: json.load(open(p))
RULE = {"a_p2_note_pitch_drop_min": 0.15, "c_s1_ser_final_aside_rise_max": 0.0002,
        "d_page_ser_rise_max": 0.002, "e_onset_f1_drop_max": 0.01}


def ser_final_aside(preds_path):
    items = J(preds_path)["items"]
    strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
    return symbol_error_rate([strip(i["pred"]) for i in items], [strip(i["gt"]) for i in items])


def note_pitch(path):
    return facts.classify(J(path)["items"])[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="output/eval_v5")
    ap.add_argument("--new", default="output/eval_v5h192")
    ap.add_argument("--e1-base", default="output/addons/symphony_final_versions/v5.json")
    ap.add_argument("--e1-new", default="output/addons/symphony_final_versions/v5h192.json")
    ap.add_argument("--out", default="output/eval_v5h192/verdict.json")
    args = ap.parse_args()
    b, n = args.base, args.new

    p2b, p2n = note_pitch(f"{b}/corpus_clean_staves.json"), note_pitch(f"{n}/corpus_clean_staves.json")
    s1b, s1n = note_pitch(f"{b}/primus_test_preds.json"), note_pitch(f"{n}/primus_test_preds.json")
    sab, san = ser_final_aside(f"{b}/primus_test_preds.json"), ser_final_aside(f"{n}/primus_test_preds.json")
    page = {k: (J(f"{b}/{f}")["staff_level"]["SER"], J(f"{n}/{f}")["staff_level"]["SER"])
            for k, f in (("P1", "pages_clean.json"), ("P2", "corpus_clean.json"))}
    e1b, e1n = J(args.e1_base)["symphony"], J(args.e1_new)["symphony"]

    bound_a = int(p2b["note_pitch"] * (1 - RULE["a_p2_note_pitch_drop_min"]))
    clauses = {
        "a": {"measure": "P2 clean note pitch errors", "base": p2b["note_pitch"], "new": p2n["note_pitch"],
              "bound": f"<= {bound_a}", "met": p2n["note_pitch"] <= bound_a},
        "b": {"measure": "S1 note pitch errors", "base": s1b["note_pitch"], "new": s1n["note_pitch"],
              "bound": f"<= {s1b['note_pitch']}", "met": s1n["note_pitch"] <= s1b["note_pitch"]},
        "c": {"measure": "S1 SER, final barline set aside", "base": sab, "new": san,
              "bound": f"<= {sab + RULE['c_s1_ser_final_aside_rise_max']:.6f}",
              "met": san <= sab + RULE["c_s1_ser_final_aside_rise_max"]},
        "d": {"measure": "P1 / P2 clean staff-level SER", "base": [page["P1"][0], page["P2"][0]],
              "new": [page["P1"][1], page["P2"][1]],
              "bound": [round(page[k][0] + RULE["d_page_ser_rise_max"], 6) for k in ("P1", "P2")],
              "met": all(page[k][1] <= page[k][0] + RULE["d_page_ser_rise_max"] for k in ("P1", "P2"))},
        "e": {"measure": "E1 parts on time; mean note-onset F1",
              "base": [e1b["parts_ending_on_time"], e1b["mean_onset_f1"]],
              "new": [e1n["parts_ending_on_time"], e1n["mean_onset_f1"]],
              "bound": [e1b["parts_gt"], round(e1b["mean_onset_f1"] - RULE["e_onset_f1_drop_max"], 4)],
              "met": e1n["parts_ending_on_time"] == e1n["parts_gt"]
              and e1n["mean_onset_f1"] >= e1b["mean_onset_f1"] - RULE["e_onset_f1_drop_max"]},
    }
    adopted = all(c["met"] for c in clauses.values())
    rep = {"record": "midterm iteration 4 (v5h192)", "rule": __doc__.split("Rule (")[1].split("    python")[0].strip(),
           "clauses": clauses, "adopted": adopted,
           "pitch_error_classes": {"P2": {"v5": p2b, "v5h192": p2n}, "S1": {"v5": s1b, "v5h192": s1n},
                                   "P1": {"v5": note_pitch(f"{b}/pages_clean_staves.json"),
                                          "v5h192": note_pitch(f"{n}/pages_clean_staves.json")}}}
    json.dump(rep, open(args.out, "w"), indent=1)
    for k, c in clauses.items():
        print(f"({k}) {c['measure']}: {c['base']} -> {c['new']}  bound {c['bound']}  {'MET' if c['met'] else 'NOT MET'}")
    print("ADOPTED" if adopted else "NOT ADOPTED", "->", args.out)


if __name__ == "__main__":
    main()
