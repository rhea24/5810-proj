"""Model iterations 11-15: two readers side by side on every test of scripts/model_iters/eval_reader.sh.

    python scripts/model_iters/compare_readers.py <base name> <new name> [--out file.json]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "final_iters"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import it7_fonts as F  # noqa: E402

R = "output/model_iters/readers"


def one(name):
    d = f"{R}/{name}"
    out = {}
    if os.path.exists(f"{d}/primus_test_preds.json"):
        out["S1"] = F.s1_final_aside(f"{d}/primus_test_preds.json")
    if os.path.exists(f"{d}/e1.json"):
        out["E1"] = F.e1(f"{d}/e1.json")
    for stem in ("pages_clean", "p2c_clean"):
        if os.path.exists(f"{d}/{stem}.json"):
            t = C.totals(C.load_dump(f"{d}/{stem}_staves.json"))
            out[stem] = dict(C.summary(f"{d}/{stem}.json"), errors=int(t["errors"]), note_pitch=int(t["note_pitch"]), duration=int(t["duration"]),
                             exact=int(t["exact"]), staves=int(t["staves"]))
    if os.path.exists(f"{d}/violin_test.json"):
        v = json.load(open(f"{d}/violin_test.json"))["all"]
        out["violin"] = {k: round(v[k], 4) for k in ("recall", "pitch_acc", "dur_acc", "note_f1", "key_right")}
    return out


def main():
    a, b = sys.argv[1], sys.argv[2]
    res = {a: one(a), b: one(b), "bootstrap_SER_points": {}}
    for stem in ("pages_clean", "p2c_clean"):
        pa, pb = f"{R}/{a}/{stem}_staves.json", f"{R}/{b}/{stem}_staves.json"
        if os.path.exists(pa) and os.path.exists(pb):
            res["bootstrap_SER_points"][stem] = C.paired_bootstrap(C.per_page(C.load_dump(pa)), C.per_page(C.load_dump(pb)))
    if "--out" in sys.argv:
        json.dump(res, open(sys.argv[sys.argv.index("--out") + 1], "w"), indent=1)
    for k in (a, b):
        r = res[k]
        print(k, "| S1", r.get("S1"), "| E1", r.get("E1"), "| P1", {x: r.get("pages_clean", {}).get(x) for x in ("SER_pct", "errors")},
              "| corrected P2", {x: r.get("p2c_clean", {}).get(x) for x in ("SER_pct", "errors", "note_pitch", "duration", "exact")}, "| violin", r.get("violin"))
    print(res["bootstrap_SER_points"])


if __name__ == "__main__":
    main()
