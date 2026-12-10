"""D49 / D50 / D51 diagnosis: where the test pages' remaining errors are.

    python scripts/d49_diagnose.py --tags test_v8 test_v12v test_v8_d50 test_v12v_d50 --out output/violin_eval/diag/test_diagnosis.json
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import violin_eval as V  # noqa: E402

SKEL = "assets/benchmarks/tchaik35_t2_test.skeleton.json"
PAGES = ("p052", "p061", "p070")
STROKE_SYSTEMS = {("p061", 2), ("p061", 3)}


def J(p):
    p = os.path.join(ROOT, p)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def diagnose(tag, skel):
    by_sys = Counter()
    n = ok = n_out = ok_out = 0
    high = Counter()
    high_n = 0
    for key in PAGES:
        ty = J(f"assets/benchmarks/tchaik35_t2_test_{key}.json")
        page = J(f"output/violin_eval/reads/{tag}/{key}.json")
        for tsys in ty["systems"]:
            ss = skel["pages"][key]["systems"][tsys["system"]]
            rs = V.match_staff(page, ss["lines"], ss["spacing"])
            T = V.truth_events(tsys)
            R = V.read_events(rs["tokens"]) if rs else []
            stroke = (key, tsys["system"]) in STROKE_SYSTEMS
            for i, j in V.align(T, R):
                a, b = T[i], R[j]
                if not (a["k"] == b["k"] == "note"):
                    continue
                n += 1
                ok += a["d"] == b["d"]
                if a["d"] != b["d"]:
                    by_sys[f"{key} system {tsys['system']}: {a['d']} -> {b['d']}"] += 1
                if not stroke:
                    n_out += 1
                    ok_out += a["d"] == b["d"]
                if V.ledger_lines(a["p"]) >= 3:
                    high_n += 1
                    if a["m"] != b["m"]:
                        sa, sb = V.step(a["p"]), V.step(b["p"])
                        if sa is None or sb is None:
                            high["unparsed"] += 1
                        elif sa == sb:
                            high["accidental only"] += 1
                        else:
                            high[f"steps {sb - sa:+d}"] += 1
    s16 = sum(v for k, v in by_sys.items() if k.endswith("sixteenth -> thirty_second"))
    s16_in = sum(v for k, v in by_sys.items() if k.endswith("sixteenth -> thirty_second")
                 and any(k.startswith(f"{p} system {s}:") for p, s in STROKE_SYSTEMS))
    return {"values": {"paired_notes": n, "value_right": round(ok / n, 4) if n else None,
                       "sixteenth_read_thirty_second": s16, "of_which_on_p061_systems_2_3": s16_in,
                       "without_p061_systems_2_3": {"paired_notes": n_out, "value_right": round(ok_out / n_out, 4) if n_out else None},
                       "confusions_by_system": by_sys.most_common(12)},
            "three_plus_ledger_pitch_errors": {"paired_notes": high_n, "errors": sum(high.values()), "classes": high.most_common()}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tags", nargs="+", default=["test_v8", "test_v12v", "test_v8_d50", "test_v12v_d50"])
    ap.add_argument("--out", default="output/violin_eval/diag/test_diagnosis.json")
    args = ap.parse_args()
    skel = J(SKEL)
    out = {"note": "diagnosis after the D49 / D50 / D51 verdicts; the test pages are spent", "tags": {}}
    for t in args.tags:
        out["tags"][t] = diagnose(t, skel)
        d = out["tags"][t]
        print(t, "values", d["values"]["value_right"], "without p061 s2-3", d["values"]["without_p061_systems_2_3"]["value_right"],
              "16->32", d["values"]["sixteenth_read_thirty_second"], "on s2-3", d["values"]["of_which_on_p061_systems_2_3"],
              "| 3+ ledger errors", d["three_plus_ledger_pitch_errors"]["errors"], "of", d["three_plus_ledger_pitch_errors"]["paired_notes"],
              d["three_plus_ledger_pitch_errors"]["classes"])
    guards = {}
    for name, p in (("p1_v8_default_crop", "output/violin_eval/p1_v8.json"), ("p1_v8_tall_crop", "output/violin_eval/diag/p1_v8_tallcrop.json"),
                    ("p1_v12v_default_crop", "output/violin_eval/diag/p1_v12v_defaultcrop.json"), ("p1_v12v_tall_crop", "output/violin_eval/p1_v12v.json")):
        r = J(p)
        if r:
            guards[name] = {"SER": round(r["staff_level"]["SER"], 6), "source": p}
    for name, p in (("r1_tilt_and_track", "output/violin_eval/r1_d50.json"), ("r1_tilt_only", "output/violin_eval/diag/r1_tilt_only.json"),
                    ("r1_track_only", "output/violin_eval/diag/r1_track_only.json")):
        r = J(p)
        if r:
            guards[name] = {"layout_exact": sum(1 for q in r["pages"] if q["layout_exact"]), "pages": len(r["pages"]),
                            "wrong": [[q["page"], q["truth_systems"], q["found_systems"]] for q in r["pages"] if not q["layout_exact"]],
                            "source": p}
    out["guards"] = guards
    for k, v in guards.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "source"})
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
