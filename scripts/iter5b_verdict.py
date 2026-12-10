"""Check the staff-kind test results (clefs, grand staves) against the clauses of output/eval_iter5b/rule.json."""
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
T = "output/eval_iter5b"


def first_clef(toks):
    return next((t for t in toks if t.startswith("clef-")), None)


def pages(cond, name, mode):
    m = J(f"{T}/{cond}/{name}_{mode}.json")
    items = J(f"{T}/{cond}/{name}_{mode}_staves.json")["items"]
    return {"SER": m["staff_level"]["SER"], "staves": len(items),
            "clefs_wrong": sum(first_clef(it["pred"]) != first_clef(it["gt"]) for it in items),
            "note_pitch": facts.classify(items)[0].get("note_pitch", 0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{T}/verdict.json")
    args = ap.parse_args()
    rule = J(f"{T}/rule.json")
    b = rule["bounds"]
    m1 = J(f"{T}/m1_test.json")["summary"]
    before, full = m1["before/clean"], m1["full/clean"]
    pg = {f"{n}/{mode}/{c}": pages(c, n, mode) for n in ("pages", "corpus") for mode in ("clean", "photo")
          for c in ("v5_nocheck", "v5_clefcheck")}
    e0 = J("output/addons/symphony_final_versions/v5_recheck.json")["symphony"]
    e1 = J(f"{T}/e1_clefcheck.json")["symphony"]
    cl = {}
    pianos = full["pianos"]
    cl["a"] = {"measure": "M1 clean: pianos read as one instrument; sheets with the right number of instruments",
               "before": [before["pianos_grouped"], before["instruments_right"]],
               "new": [full["pianos_grouped"], full["instruments_right"]],
               "of": [pianos, full["sheets"]],
               "bound": [f">= {b['a_piano_frac']:.2f} of pianos", f">= {b['a_instruments_frac']:.2f} of sheets"]}
    cl["a"]["met"] = (full["pianos_grouped"] >= b["a_piano_frac"] * pianos
                      and full["instruments_right"] >= b["a_instruments_frac"] * full["sheets"])
    rows = [(f"M1/{m}", m1[f"braces/{m}"], m1[f"full/{m}"]) for m in ("clean", "photo")]
    wrong0 = {k: r0["staves_matched"] - r0["clefs_right"] for k, r0, _ in rows}
    wrong1 = {k: r1["staves_matched"] - r1["clefs_right"] for k, _, r1 in rows}
    for n, lab in (("pages", "P1"), ("corpus", "P2")):
        for m in ("clean", "photo"):
            wrong0[f"{lab}/{m}"] = pg[f"{n}/{m}/v5_nocheck"]["clefs_wrong"]
            wrong1[f"{lab}/{m}"] = pg[f"{n}/{m}/v5_clefcheck"]["clefs_wrong"]
    w0, w1 = sum(wrong0.values()), sum(wrong1.values())
    cl["b"] = {"measure": "staves opening with a wrong clef, M1 + P1 + P2, clean and photo", "base": wrong0, "new": wrong1,
               "sum": [w0, w1], "bound": f"sum <= {int(w0 * (1 - b['b_clef_cut']))}"}
    cl["b"]["met"] = w1 <= int(w0 * (1 - b["b_clef_cut"]))
    p0 = {f"M1/{m}": m1[f"braces/{m}"]["note_pitch_errors"] for m in ("clean", "photo")}
    p1 = {f"M1/{m}": m1[f"full/{m}"]["note_pitch_errors"] for m in ("clean", "photo")}
    for n, lab in (("pages", "P1"), ("corpus", "P2")):
        for m in ("clean", "photo"):
            p0[f"{lab}/{m}"] = pg[f"{n}/{m}/v5_nocheck"]["note_pitch"]
            p1[f"{lab}/{m}"] = pg[f"{n}/{m}/v5_clefcheck"]["note_pitch"]
    cl["c"] = {"measure": "note pitch errors, M1 + P1 + P2, clean and photo (each row; and their sum)", "base": p0,
               "new": p1, "sum": [sum(p0.values()), sum(p1.values())],
               "bound": f"no row rises; sum <= {int(sum(p0.values()) * (1 - b['c_pitch_cut']))}"}
    cl["c"]["met"] = all(p1[k] <= p0[k] for k in p0) and sum(p1.values()) <= int(sum(p0.values()) * (1 - b["c_pitch_cut"]))
    s0 = [pg["pages/clean/v5_nocheck"]["SER"], pg["corpus/clean/v5_nocheck"]["SER"]]
    s1 = [pg["pages/clean/v5_clefcheck"]["SER"], pg["corpus/clean/v5_clefcheck"]["SER"]]
    cl["d"] = {"measure": "P1 / P2 clean staff-level SER", "base": s0, "new": s1,
               "bound": [round(x + b["d_ser_rise"], 6) for x in s0]}
    cl["d"]["met"] = all(n <= o + b["d_ser_rise"] for o, n in zip(s0, s1))
    cl["e"] = {"measure": "E1 parts on time; mean note-onset F1", "base": [e0["parts_ending_on_time"], e0["mean_onset_f1"]],
               "new": [e1["parts_ending_on_time"], e1["mean_onset_f1"]],
               "bound": [48, round(e0["mean_onset_f1"] - b["e_f1_drop"], 4)]}
    cl["e"]["met"] = e1["parts_ending_on_time"] == 48 and e1["mean_onset_f1"] >= e0["mean_onset_f1"] - b["e_f1_drop"]
    out = {"rule": f"{T}/rule.json", "clauses": cl, "adopted": all(c["met"] for c in cl.values()),
           "reported": {"m1": {k: v for k, v in m1.items()}, "pages": pg}}
    json.dump(out, open(args.out, "w"), indent=1)
    for k, c in cl.items():
        print(f"({k}) {c['measure']}: {c.get('base', c.get('before'))} -> {c['new']}  bound {c['bound']}  "
              f"{'MET' if c['met'] else 'NOT MET'}")
    print("adopted:", out["adopted"])


if __name__ == "__main__":
    main()
