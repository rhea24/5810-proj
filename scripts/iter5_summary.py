"""Summary of iteration 5 of the midterm report (grouping the staves of multi-instrument scores into instruments)."""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
J = lambda p: json.load(open(p, encoding="utf-8"))
E1_KEYS = ("assign_acc", "mean_bar_pitch_f1", "mean_onset_f1", "parts_ending_on_time", "staves", "parts_gt")


def position_r1a(truth, pages, only=None):
    piano = set(truth.get("piano") or [])
    t = {"staves": 0, "correct": 0, "systems": 0, "systems_exact": 0, "piano_systems": 0, "piano_pairs_right": 0}
    for p in pages:
        for k, t_sys in enumerate(truth["pages"][str(p)]["systems"]):
            if only is not None and (p, k) not in only:
                continue
            got = list(range(len(t_sys)))
            ok = [g == x if isinstance(x, int) else g in x for g, x in zip(got, t_sys)]
            t_piano = [i for i, x in enumerate(t_sys) if isinstance(x, int) and x in piano]
            if t_piano:
                t["piano_systems"] += 1
                t["piano_pairs_right"] += int(all(got[i] == t_sys[i] for i in t_piano))
            t["staves"] += len(ok)
            t["correct"] += sum(ok)
            t["systems"] += 1
            t["systems_exact"] += int(all(ok))
    t["accuracy"] = round(t["correct"] / t["staves"], 4) if t["staves"] else None
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/eval_iter5/summary.json")
    ap.add_argument("--truth", default="assets/benchmarks/real_score_assignments.json")
    args = ap.parse_args()
    truth = J(args.truth)
    pages = sorted(int(k) for k in truth["pages"])
    splits = {"pages 2-8": [p for p in pages if p <= 8], "pages 9-16": [p for p in pages if p >= 9]}
    out = {"what": __doc__.strip().splitlines()[0], "plan": "output/eval_iter5/plan.json", "E1": {}, "R1A": {}}

    for name, f in (("v5_archived_2026-11-01", "v5.json"), ("v5", "v5_recheck.json"), ("v5h192", "v5h192.json")):
        p = os.path.join("output/addons/symphony_final_versions", f)
        if os.path.exists(p):
            d = J(p)
            out["E1"][name] = {m: {k: d[m][k] for k in E1_KEYS} for m in ("position", "symphony")}

    out["R1A"]["position_all_systems"] = {"all": position_r1a(truth, pages),
                                          **{s: position_r1a(truth, ps) for s, ps in splits.items()}}
    for reader in ("v5", "v5h192"):
        for mode in ("pairs_off", "full"):
            p = f"output/eval_iter5/assign_{reader}_{mode}.json"
            if not os.path.exists(p):
                continue
            d = J(p)
            scored = {(r["page"], s["system"]) for r in d["rows"] for s in r["systems"] if s.get("scored")}
            row = {"all": d["totals"]}
            for s, ps in splits.items():
                sub = [r for r in d["rows"] if r["page"] in ps]
                tot = {"staves": 0, "correct": 0, "systems": 0, "systems_exact": 0, "piano_systems": 0, "piano_pairs_right": 0}
                for r in sub:
                    for sy in r["systems"]:
                        if not sy.get("scored"):
                            continue
                        tot["staves"] += sy["staves"]
                        tot["correct"] += sy["correct"]
                        tot["systems"] += 1
                        tot["systems_exact"] += int(sy["correct"] == sy["staves"])
                        if sy.get("piano_pair_right") is not None:
                            tot["piano_systems"] += 1
                            tot["piano_pairs_right"] += int(sy["piano_pair_right"])
                tot["accuracy"] = round(tot["correct"] / tot["staves"], 4) if tot["staves"] else None
                row[s] = tot
            out["R1A"][f"{reader}_{mode}"] = row
            out["R1A"][f"position_on_{reader}_{mode}_systems"] = {
                "all": position_r1a(truth, pages, scored),
                **{s: position_r1a(truth, ps, scored) for s, ps in splits.items()}}
    if os.path.exists("output/eval_iter5/real_score_pages.json"):
        out["R1_layout"] = {k: v for k, v in J("output/eval_iter5/real_score_pages.json").items() if k != "pages"}
    for name, p in (("v3_archived_2026-10-09", "output/addons/grand_staff.json"), ("v5", "output/eval_iter5/grand_staff_v5.json")):
        if os.path.exists(p):
            out.setdefault("grand_staff", {})[name] = J(p)["by_mode"]

    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    for name, e in out["E1"].items():
        print(f"E1 {name}: position {e['position']} | grouped {e['symphony']}")
    for name, r in out["R1A"].items():
        a = r["all"]
        print(f"R1-A {name}: {a['correct']}/{a['staves']} staves ({a['accuracy']}), piano pairs {a['piano_pairs_right']}/{a['piano_systems']}, "
              f"systems exact {a['systems_exact']}/{a['systems']}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
