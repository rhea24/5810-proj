"""Control comparison for the 192-px reader: the base, two more epochs at 128 px, and two more epochs at 192 px."""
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
KEYS = ("note_pitch", "note_pitch_on_ledger", "note_pitch_accidental", "note_pitch_one_step", "note_pitch_two_plus")


def ser_final_aside(items):
    strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
    return symbol_error_rate([strip(i["pred"]) for i in items], [strip(i["gt"]) for i in items])


def summarize(d):
    s1 = J(f"{d}/primus_test_preds.json")["items"]
    m = J(f"{d}/primus_test.json")["metrics"]
    out = {"S1_SER": m["SER"], "S1_NLA": m["NLA"], "S1_SER_final_aside": ser_final_aside(s1)}
    c = facts.classify(s1)[0]
    out["S1_pitch"] = {k: c.get(k, 0) for k in KEYS}
    for name, f in (("P1", "pages"), ("P2", "corpus")):
        out[f"{name}_SER"] = J(f"{d}/{f}_clean.json")["staff_level"]["SER"]
        c = facts.classify(J(f"{d}/{f}_clean_staves.json")["items"])[0]
        out[f"{name}_pitch"] = {k: c.get(k, 0) for k in KEYS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="output/eval_v5")
    ap.add_argument("--control", default="output/eval_v5c")
    ap.add_argument("--new", default="output/eval_v5h192")
    ap.add_argument("--out", default="output/eval_v5h192/control.json")
    args = ap.parse_args()
    rows = {"v5": summarize(args.base), "v5c": summarize(args.control), "v5h192": summarize(args.new)}
    bound_a = J("output/eval_v5h192/rule.json")["bounds_from_v5"]["a_P2_note_pitch_max"]
    p2 = {k: rows[k]["P2_pitch"]["note_pitch"] for k in rows}
    reading = {
        "clause_a_bound": bound_a,
        "v5c_meets_a_alone": p2["v5c"] <= bound_a,
        "v5h192_meets_a": p2["v5h192"] <= bound_a,
        "credited_to_resolution": p2["v5h192"] <= bound_a and p2["v5c"] > bound_a,
        "P2_note_pitch_extra_epochs_effect": p2["v5c"] - p2["v5"],
        "P2_note_pitch_resolution_effect": p2["v5h192"] - p2["v5c"],
    }
    rep = {"what": __doc__.strip().splitlines()[0], "rule": "output/eval_v5h192/control_rule.json",
           "rows": rows, "reading": reading}
    json.dump(rep, open(args.out, "w"), indent=1)
    for k, r in rows.items():
        print(f"{k:7s} S1 SER {r['S1_SER'] * 100:.3f}%  final-aside {r['S1_SER_final_aside'] * 100:.3f}%  S1 pitch "
              f"{r['S1_pitch']['note_pitch']}  P1 SER {r['P1_SER'] * 100:.2f}% pitch {r['P1_pitch']['note_pitch']}  "
              f"P2 SER {r['P2_SER'] * 100:.2f}% pitch {r['P2_pitch']['note_pitch']} (ledger {r['P2_pitch']['note_pitch_on_ledger']})")
    print("reading:", reading, "->", args.out)


if __name__ == "__main__":
    main()
