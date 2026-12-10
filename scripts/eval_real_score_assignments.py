"""R1-A - staff-to-instrument assignment on real condensed score pages (no reader run here: scores a finished read).

    python scripts/eval_real_score_assignments.py --score output/rach2/v8_d36b_p1_8/score.json --out output/eval_d38/assign_v8.json
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def parse_pages(spec, available):
    if not spec:
        return list(available)
    want = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            want.update(range(int(a), int(b) + 1))
        elif part:
            want.add(int(part))
    return [p for p in available if p in want]


def score_read(score, truth, pages, page_offset=1):
    asg = (score.get("summary") or {}).get("symphony", {}).get("assignments") or []
    by_page = {}
    for a in asg:
        by_page.setdefault(int(a["page"]), []).append(a)
    piano = set(truth.get("piano") or [])
    rows, totals = [], {"staves": 0, "correct": 0, "systems": 0, "systems_exact": 0, "piano_systems": 0, "piano_pairs_right": 0,
                        "layout_mismatch_pages": 0}
    for p in pages:
        t_systems = truth["pages"][str(p)]["systems"]
        found = sorted(by_page.get(p - page_offset, []), key=lambda a: (a["system"], min(a["staves"])))
        found.sort(key=lambda a: min(a["staves"]))
        row = {"page": p, "truth_systems": [len(s) for s in t_systems], "found_systems": [len(a["staves"]) for a in found], "systems": []}
        mismatch = [len(s) for s in t_systems] != [len(a["staves"]) for a in found]
        if mismatch:
            totals["layout_mismatch_pages"] += 1
        for k, t_sys in enumerate(t_systems):
            if k >= len(found) or len(found[k]["staves"]) != len(t_sys):
                row["systems"].append({"system": k, "scored": False})
                continue
            got = [int(r) for r in found[k]["roster"]]
            ok = [g == t if isinstance(t, int) else g in t for g, t in zip(got, t_sys)]
            t_piano = [i for i, t in enumerate(t_sys) if isinstance(t, int) and t in piano]
            piano_right = None
            if t_piano:
                piano_right = all(got[i] == t_sys[i] for i in t_piano)
                totals["piano_systems"] += 1
                totals["piano_pairs_right"] += int(piano_right)
            totals["staves"] += len(ok)
            totals["correct"] += sum(ok)
            totals["systems"] += 1
            totals["systems_exact"] += int(all(ok))
            row["systems"].append({"system": k, "scored": True, "truth": t_sys, "got": got, "correct": sum(ok), "staves": len(ok),
                                   "piano_pair_right": piano_right})
        rows.append(row)
    totals["accuracy"] = round(totals["correct"] / totals["staves"], 4) if totals["staves"] else None
    return totals, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", required=True, help="score JSON of a condensed read of the pages (page 0 = truth page 1)")
    ap.add_argument("--truth", default=os.path.join(ROOT, "assets", "benchmarks", "real_score_assignments.json"))
    ap.add_argument("--pages", default="", help="page numbers / ranges to score (default: every labelled page)")
    ap.add_argument("--page-offset", type=int, default=1, help="truth page number of the score's page 0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    truth = json.load(open(args.truth, encoding="utf-8"))
    score = json.load(open(args.score, encoding="utf-8"))
    labelled = sorted(int(k) for k in truth["pages"])
    pages = parse_pages(args.pages, labelled)
    totals, rows = score_read(score, truth, pages, args.page_offset)
    splits = {}
    for name, sp in (truth.get("split") or {}).items():
        sub = [p for p in pages if p in sp]
        if sub:
            splits[name] = {"pages": sub, **score_read(score, truth, sub, args.page_offset)[0]}
    out = {"benchmark": truth["name"], "score": os.path.relpath(args.score, ROOT) if os.path.isabs(args.score) else args.score,
           "pages": pages, "totals": totals, "splits": splits, "rows": rows}
    print(f"R1-A {out['score']}: pages {pages[0]}-{pages[-1]}: accuracy {totals['accuracy']} ({totals['correct']}/{totals['staves']}), "
          f"systems exact {totals['systems_exact']}/{totals['systems']}, piano pairs right {totals['piano_pairs_right']}/{totals['piano_systems']}, "
          f"layout mismatches {totals['layout_mismatch_pages']}")
    for name, s in splits.items():
        print(f"  {name} {s['pages']}: accuracy {s['accuracy']} ({s['correct']}/{s['staves']}), systems exact {s['systems_exact']}/{s['systems']}, "
              f"piano pairs {s['piano_pairs_right']}/{s['piano_systems']}")
    for r in rows:
        for s in r["systems"]:
            if s.get("scored") and s["correct"] < s["staves"]:
                print(f"  page {r['page']} system {s['system']}: got {s['got']} truth {s['truth']}")
    if args.out:
        os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
        json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
