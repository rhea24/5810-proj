"""D44: build semantic_v4 = semantic_v3 + the typed piano label tokens v3 lacks + chord-<pitch> for A0 to C8.

    python scripts/build_semantic_v4.py --labels data/page_crops_rach2_t2/index.json --out data/vocab/semantic_v4.json
"""
import argparse
import json

LET = "CDEFGAB"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--base", default="data/vocab/semantic_v3.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = json.load(open(args.base))
    have = set(base)
    new = []
    for e in json.load(open(args.labels)):
        for t in e["semantic"]:
            if t not in have:
                have.add(t)
                new.append(t)
    from_labels = len(new)
    for octv in range(0, 9):
        for L in LET:
            for acc in ("", "#", "b"):
                p = f"{L}{acc}{octv}"
                h = octv * 7 + LET.index(L)
                if not (0 * 7 + 5 <= h <= 8 * 7 + 0):        # A0 .. C8
                    continue
                t = f"chord-{p}"
                if t not in have:
                    have.add(t)
                    new.append(t)
    json.dump(base + new, open(args.out, "w"))
    print(f"{args.out}: {len(base)} + {len(new)} tokens ({from_labels} from the labels, {len(new) - from_labels} chord tokens)")


if __name__ == "__main__":
    main()
