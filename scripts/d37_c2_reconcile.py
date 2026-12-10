"""D37 C2: compare the two typings of the concerto's piano staves and write the reconciled truth.

    python scripts/d37_c2_reconcile.py diff --out output/d37/c2_disagreements.json
    python scripts/d37_c2_reconcile.py apply --decisions assets/benchmarks/rach2_piano_chords.decisions.json --reconciled-by "..."
"""
import argparse
import copy
import datetime as dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T1 = "assets/benchmarks/rach2_piano_chords.typing1.json"
T2 = "assets/benchmarks/rach2_piano_chords.typing2.json"


def J(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def bars(doc):
    for pk, page in doc["pages"].items():
        for system in page["systems"]:
            for role in ("upper", "lower"):
                for b in system["staves"][role]["bars"]:
                    yield (pk, system["system"], role, b["bar"]), b


def diff(args):
    a, b = J(args.typing1), J(args.typing2)
    A, B = dict(bars(a)), dict(bars(b))
    out, agreed, total, heads_agreed, heads_total = [], 0, 0, 0, 0
    for key in A:
        oa, ob = A[key].get("onsets") or [], B.get(key, {}).get("onsets") or []
        used = set()
        rows = []
        for x in oa:
            j = next((j for j, y in enumerate(ob) if j not in used and abs(float(x["beat"]) - float(y["beat"])) <= 0.05), None)
            total += 1
            heads_total += len(x["midi"])
            if j is None:
                rows.append({"beat": x["beat"], "only_in": "typing1", "t1": x["spelled"], "t1_dur": x.get("dur")})
                continue
            used.add(j)
            y = ob[j]
            same_p = sorted(x["midi"]) == sorted(y["midi"])
            same_d = x.get("dur") == y.get("dur")
            heads_agreed += len(set(x["midi"]) & set(y["midi"]))
            if same_p and same_d:
                agreed += 1
            else:
                rows.append({"beat": x["beat"], "t1": x["spelled"], "t2": y["spelled"], "t1_dur": x.get("dur"), "t2_dur": y.get("dur"),
                             "pitches_differ": not same_p, "dur_differs": not same_d})
        for j, y in enumerate(ob):
            if j not in used:
                total += 1
                heads_total += len(y["midi"])
                rows.append({"beat": y["beat"], "only_in": "typing2", "t2": y["spelled"], "t2_dur": y.get("dur")})
        if rows:
            out.append({"page": key[0], "system": key[1], "role": key[2], "bar": key[3], "clef_t1": A[key].get("clef"),
                        "clef_t2": B.get(key, {}).get("clef"), "crops": A[key].get("crops"), "rows": sorted(rows, key=lambda r: float(r["beat"]))})
    res = {"created": dt.datetime.now().isoformat(timespec="seconds"), "typing1": args.typing1, "typing2": args.typing2,
           "onsets_agreed": agreed, "onsets_total": total, "heads_agreed": heads_agreed, "heads_total_typing1_plus_unmatched": heads_total,
           "bars_with_disagreement": len(out), "bars_total": len(A), "disagreements": out}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"onsets agreed {agreed} of {total}; bars with a disagreement {len(out)} of {len(A)} -> {args.out}")
    for d in out:
        print(f"{d['page']} s{d['system']} {d['role']:5s} bar {d['bar']} (clef {d['clef_t1']}/{d['clef_t2']}):")
        for r in d["rows"]:
            print(f"    beat {r['beat']}: " + (f"only in {r['only_in']}: {r.get('t1') or r.get('t2')} {r.get('t1_dur') or r.get('t2_dur')}" if "only_in" in r
                                           else f"t1 {r['t1']} {r['t1_dur']} | t2 {r['t2']} {r['t2_dur']}"))
    return 0


def apply(args):
    a, b = J(args.typing1), J(args.typing2)
    dec = J(args.decisions)
    out = copy.deepcopy(a)
    B = dict(bars(b))
    O = dict(bars(out))
    n = 0
    for d in dec["decisions"]:
        key = (d["page"], d["system"], d["role"], d["bar"])
        if key not in O:
            raise SystemExit(f"no bar {key}")
        if d["onsets"] == "typing1":
            pass
        elif d["onsets"] == "typing2":
            O[key]["onsets"] = copy.deepcopy(B[key]["onsets"])
            if "clef" in B[key]:
                O[key]["clef"] = B[key]["clef"]
        else:
            O[key]["onsets"] = d["onsets"]
        if d.get("clef"):
            O[key]["clef"] = d["clef"]
        O[key]["reconciliation"] = d.get("note", "")
        n += 1
    out["typing"] = {"typist_1": a["typing"].get("typist"), "typed_at_1": a["typing"].get("typed_at"),
                     "typist_2": b["typing"].get("typist"), "typed_at_2": b["typing"].get("typed_at"),
                     "reconciled_by": args.reconciled_by, "reconciled_at": dt.datetime.now().isoformat(timespec="seconds"),
                     "decisions_file": args.decisions, "bars_decided": n,
                     "note": "typing 1 is the base; every bar where the typings disagreed was decided against the crops (decisions_file)"}
    path = os.path.join(ROOT, args.out)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"wrote {args.out}: {n} bars decided")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diff")
    d.add_argument("--typing1", default=T1)
    d.add_argument("--typing2", default=T2)
    d.add_argument("--out", default="output/d37/c2_disagreements.json")
    p = sub.add_parser("apply")
    p.add_argument("--typing1", default=T1)
    p.add_argument("--typing2", default=T2)
    p.add_argument("--decisions", required=True)
    p.add_argument("--out", default="assets/benchmarks/rach2_piano_chords.json")
    p.add_argument("--reconciled-by", required=True)
    args = ap.parse_args()
    return diff(args) if args.cmd == "diff" else apply(args)


if __name__ == "__main__":
    sys.exit(main())
