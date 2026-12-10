"""D49: build semantic_v6v = semantic_v2 + notes and grace notes above F6 (G6 to C8) + label tokens v2 lacks.

    python scripts/build_semantic_v6v.py --labels data/page_crops_violin/index.json data/page_crops_mendel_t2/index.json \\
        --out data/vocab/semantic_v6v.json
"""
import argparse
import json
import os

LET = "CDEFGAB"
VALUES = ["whole", "half", "quarter", "eighth", "sixteenth", "thirty_second", "sixty_fourth"]


def high_tokens():
    out = []
    for octv in (6, 7, 8):
        for L in LET:
            h = octv * 7 + LET.index(L)
            if not (6 * 7 + 4 <= h <= 8 * 7 + 0):            # G6 .. C8
                continue
            for acc in ("", "#", "b"):
                p = f"{L}{acc}{octv}"
                for v in VALUES:
                    out += [f"note-{p}_{v}", f"note-{p}_{v}."]
                for v in ("half", "quarter", "eighth"):
                    out.append(f"note-{p}_{v}..")
                for v in ("whole", "half", "quarter"):
                    out += [f"note-{p}_{v}_fermata", f"note-{p}_{v}._fermata"]
                for v in ("eighth", "sixteenth", "thirty_second"):
                    out.append(f"gracenote-{p}_{v}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--base", default="data/vocab/semantic_v2.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = json.load(open(args.base))
    have = set(base)
    new = []
    for t in high_tokens():
        if t not in have:
            have.add(t)
            new.append(t)
    n_high = len(new)
    for path in args.labels:
        if not os.path.exists(path):
            print("no labels at", path)
            continue
        for e in json.load(open(path)):
            for t in e["semantic"]:
                if t not in have:
                    have.add(t)
                    new.append(t)
    json.dump(base + new, open(args.out, "w"))
    print(f"{args.out}: {len(base)} + {len(new)} tokens ({n_high} high notes, {len(new) - n_high} from the labels)")


if __name__ == "__main__":
    main()
