"""D53 diagnosis: where the remaining errors on the typed violin pages are (double stops, written values, ledger lines).

    python scripts/d53_diag.py --out output/d53/diag.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import violin_eval as V  # noqa: E402
from bar_repair_eval import repaired_staves  # noqa: E402

SETS = [
    ("mendel_dev", "d52_stack_mendel", "mendel64", [1, 6, 12], ["assets/benchmarks/mendel64_t2_dev.skeleton.json"],
     "output/violin_t2/typings/mendel_p{:03d}.json"),
    ("tchaik_d49", "d52_stack_tchaik", "tchaik35", [52, 61, 70], ["assets/benchmarks/tchaik35_t2_test.skeleton.json"],
     "assets/benchmarks/tchaik35_t2_test_p{:03d}.json"),
    ("tchaik_d52", "d52test_stack", "tchaik35_test2", [55, 59, 66, 73], ["assets/benchmarks/tchaik35_t2_test2.skeleton.json"],
     "assets/benchmarks/tchaik35_t2_test2_p{:03d}.json"),
    ("tchaik_d52b", "d52btest_stack", "tchaik35_test3", [54, 62, 65, 74], ["assets/benchmarks/tchaik35_t2_test3.skeleton.json"],
     "assets/benchmarks/tchaik35_t2_test3_p{:03d}.json"),
]


def J(p):
    return json.load(open(os.path.join(ROOT, p), encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="output/d53/diag.json")
    ap.add_argument("--no-repair", action="store_true")
    args = ap.parse_args()
    metres = J("assets/benchmarks/violin_metres.json")
    out = {}
    for name, tag, mset, pages, skels, tpat in SETS:
        skel = {}
        for s in skels:
            skel.update(J(s)["pages"])
        C = Counter()
        chord_outcome = Counter()
        chord_sizes = Counter()
        val_conf = Counter()
        half_by_ledger = defaultdict(Counter)
        ledger_err = defaultdict(Counter)
        ex = defaultdict(list)
        for n in pages:
            key = f"p{n:03d}"
            page = J(f"output/violin_eval/reads/{tag}/{key}.json")
            m = metres[mset].get(key)
            staves, _ = repaired_staves(page, tuple(m) if m else None, not args.no_repair, 5.0, 3, ("metre", "joint"), 1.0, 2.0)
            ty = J(tpat.format(n))
            for tsys in ty["systems"]:
                ss = skel[key]["systems"][tsys["system"]]
                best, k = 1e9, None
                for kk, st in enumerate(page["staves"]):
                    d = sum(abs(a / page.get("scale", 1.0) - b) for a, b in zip(st["lines"], ss["lines"])) / 5.0
                    if d < best:
                        k, best = kk, d
                if best >= 0.5 * ss["spacing"]:
                    k = None
                T = V.truth_events(tsys)
                R = V.read_events(staves.get(k, []) if k is not None else [])
                for e in T:
                    if e["k"] == "note":
                        C["typed_onsets"] += 1
                        if len(e["heads"]) > 1:
                            C["typed_chords"] += 1
                            chord_sizes[len(e["heads"])] += 1
                            C["typed_chord_tones_below_top"] += len(e["heads"]) - 1
                for i, j in V.align(T, R):
                    a, b = T[i], R[j]
                    if not (a["k"] == b["k"] == "note"):
                        continue
                    if len(a["heads"]) > 1:
                        hs = [V.midi(h) for h in a["heads"]]
                        rb = b["m"]
                        o = "top" if rb == hs[0] else ("a lower tone" if rb in hs[1:] else "neither")
                        chord_outcome[o] += 1
                        if len(b["heads"]) > 1:
                            chord_outcome["read_as_chord"] += 1
                    if a["d"] != b["d"]:
                        val_conf[(a["d"], b["d"])] += 1
                    if a["d"] in ("half", "half.", "whole"):
                        lc = V.ledger_class(V.ledger_lines(a["p"]))
                        half_by_ledger[lc]["n"] += 1
                        half_by_ledger[lc]["right"] += a["d"] == b["d"]
                        if a["d"] != b["d"] and len(ex["half"]) < 12:
                            ex["half"].append({"page": key, "system": tsys["system"], "typed": [a["p"], a["d"]], "read": [b["p"], b["d"]]})
                    lc = V.ledger_class(V.ledger_lines(a["p"]))
                    ledger_err[lc]["n"] += 1
                    if a["m"] != b["m"]:
                        sa, sb = V.step(a["p"]), V.step(b["p"])
                        ledger_err[lc]["accidental" if sa == sb else f"steps {sb - sa:+d}" if sa is not None and sb is not None else "?"] += 1
        out[name] = {"counts": dict(C), "chord_sizes": dict(chord_sizes), "chord_onsets_read_as": dict(chord_outcome),
                     "value_confusions": [[a, b, n] for (a, b), n in val_conf.most_common(12)],
                     "half_whole_right_by_ledger": {k: dict(v) for k, v in half_by_ledger.items()},
                     "pitch_errors_by_ledger": {k: dict(sorted(v.items(), key=lambda x: -x[1])[:8]) for k, v in ledger_err.items()},
                     "examples": ex}
        print("==", name, json.dumps({k: v for k, v in out[name].items() if k != "examples"}))
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
