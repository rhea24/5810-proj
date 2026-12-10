"""Check the accidental-carry test results against the clauses of output/eval_iter4b/rule.json."""
import argparse
import importlib.util
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
spec = importlib.util.spec_from_file_location("h192_facts", os.path.join(ROOT, "scripts", "h192_facts.py"))
facts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(facts)
J = lambda p: json.load(open(p, encoding="utf-8"))
BASE, NEW = "output/eval_iter5b/v5_nocheck", "output/eval_iter4b/v5_carry"


def run(d, name, mode):
    m = J(f"{d}/{name}_{mode}.json")
    c = facts.classify(J(f"{d}/{name}_{mode}_staves.json")["items"])[0]
    return {"SER": m["staff_level"]["SER"], "pitch": c.get("note_pitch", 0), "pitch_acc": c.get("note_pitch_accidental", 0),
            "staves": m["staff_level"]["n_seqs"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/eval_iter4b/verdict.json")
    args = ap.parse_args()
    rule = J("output/eval_iter4b/rule.json")
    b = rule["bounds"]
    R = {f"{lab}/{mode}": (run(BASE, n, mode), run(NEW, n, mode)) for n, lab in (("pages", "P1"), ("corpus", "P2"))
         for mode in ("clean", "photo")}
    for k, (o, n) in R.items():
        assert o["staves"] == n["staves"], k
    cl = {}
    o, n = R["P2/clean"]
    cl["a"] = {"measure": "P2 clean note pitch errors", "base": o["pitch"], "new": n["pitch"],
               "bound": f"<= {int(o['pitch'] * (1 - b['a_cut']))}"}
    cl["a"]["met"] = n["pitch"] <= int(o["pitch"] * (1 - b["a_cut"]))
    o, n = R["P1/clean"]
    cl["b"] = {"measure": "P1 clean note pitch errors", "base": o["pitch"], "new": n["pitch"],
               "bound": f"<= {int(o['pitch'] * (1 - b['b_cut']))}"}
    cl["b"]["met"] = n["pitch"] <= int(o["pitch"] * (1 - b["b_cut"]))
    cl["c"] = {"measure": "P1 / P2 clean staff-level SER", "base": [R["P1/clean"][0]["SER"], R["P2/clean"][0]["SER"]],
               "new": [R["P1/clean"][1]["SER"], R["P2/clean"][1]["SER"]], "bound": "no rise"}
    cl["c"]["met"] = all(nn <= oo for oo, nn in zip(cl["c"]["base"], cl["c"]["new"]))
    cl["d"] = {"measure": "P1 / P2 photo note pitch errors", "base": [R["P1/photo"][0]["pitch"], R["P2/photo"][0]["pitch"]],
               "new": [R["P1/photo"][1]["pitch"], R["P2/photo"][1]["pitch"]], "bound": "no rise"}
    cl["d"]["met"] = all(nn <= oo for oo, nn in zip(cl["d"]["base"], cl["d"]["new"]))
    e0 = J("output/addons/symphony_final_versions/v5_recheck.json")["symphony"]
    e1 = J("output/eval_iter4b/e1_carry.json")["symphony"]
    cl["e"] = {"measure": "E1 parts on time; mean note-onset F1", "base": [e0["parts_ending_on_time"], e0["mean_onset_f1"]],
               "new": [e1["parts_ending_on_time"], e1["mean_onset_f1"]],
               "bound": [48, round(e0["mean_onset_f1"] - b["e_f1_drop"], 4)]}
    cl["e"]["met"] = e1["parts_ending_on_time"] == 48 and e1["mean_onset_f1"] >= e0["mean_onset_f1"] - b["e_f1_drop"]
    out = {"rule": "output/eval_iter4b/rule.json", "clauses": cl, "adopted": all(c["met"] for c in cl.values()),
           "rows": {k: {"base": o, "carry": n} for k, (o, n) in R.items()}}
    json.dump(out, open(args.out, "w"), indent=1)
    for k, c in cl.items():
        print(f"({k}) {c['measure']}: {c['base']} -> {c['new']}  bound {c['bound']}  {'MET' if c['met'] else 'NOT MET'}")
    print("adopted:", out["adopted"])


if __name__ == "__main__":
    main()
