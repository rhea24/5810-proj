"""Compare two independent T2-V typings of a page and list where they disagree, bar by bar.

    python scripts/violin_t2_reconcile.py output/violin_t2/typings/tchaik_p052_A.json output/violin_t2/typings/tchaik_p052_B.json \\
        --out output/violin_t2/reconcile/p052.json
"""
import argparse
import json
import os


def key_of(o):
    if "rest" in o:
        return ("rest", json.dumps(o["rest"], sort_keys=True))
    hs = o.get("heads") or []
    return ("grace" if o.get("grace") else "note", tuple((h.get("p"), h.get("d"), bool(h.get("tie")), h.get("tuplet")) for h in hs))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A = json.load(open(args.a, encoding="utf-8"))
    B = json.load(open(args.b, encoding="utf-8"))
    diffs, n_onsets, n_agree = [], 0, 0
    sa = {s["system"]: s for s in A["systems"]}
    sb = {s["system"]: s for s in B["systems"]}
    for sy in sorted(set(sa) | set(sb)):
        x, y = sa.get(sy), sb.get(sy)
        if x is None or y is None:
            diffs.append({"system": sy, "what": "system typed by one typist only"})
            continue
        for f in ("key", "time"):
            if x.get(f) != y.get(f):
                diffs.append({"system": sy, "what": f, "A": x.get(f), "B": y.get(f)})
        if len(x["bars"]) != len(y["bars"]):
            diffs.append({"system": sy, "what": "bar count", "A": len(x["bars"]), "B": len(y["bars"])})
        for bi, (bx, by) in enumerate(zip(x["bars"], y["bars"]), 1):
            ox = {round(float(o.get("beat", 0)), 3): o for o in bx.get("onsets", []) if not o.get("grace")}
            oy = {round(float(o.get("beat", 0)), 3): o for o in by.get("onsets", []) if not o.get("grace")}
            gx = [key_of(o) for o in bx.get("onsets", []) if o.get("grace")]
            gy = [key_of(o) for o in by.get("onsets", []) if o.get("grace")]
            for beat in sorted(set(ox) | set(oy)):
                n_onsets += 1
                a_, b_ = ox.get(beat), oy.get(beat)
                if a_ is not None and b_ is not None and key_of(a_) == key_of(b_):
                    n_agree += 1
                    continue
                diffs.append({"system": sy, "bar": bi, "beat": beat,
                              "A": {k: v for k, v in (a_ or {}).items() if k != "note"} if a_ else None,
                              "B": {k: v for k, v in (b_ or {}).items() if k != "note"} if b_ else None})
            if gx != gy:
                diffs.append({"system": sy, "bar": bi, "what": "grace notes", "A": gx, "B": gy})
    out = {"a": args.a, "b": args.b, "onsets_compared": n_onsets, "onsets_agreeing": n_agree, "disagreements": diffs}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{os.path.basename(args.a)} vs {os.path.basename(args.b)}: {n_agree} of {n_onsets} onsets agree; {len(diffs)} points to decide")


if __name__ == "__main__":
    main()
