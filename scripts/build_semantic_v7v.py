"""D53: build the chord-aware violin vocabulary semantic_v7v = semantic_v6v + chord-<pitch> for G3 to C8 + label tokens.

    python scripts/build_semantic_v7v.py --labels data/page_crops_violin2/index.json data/page_crops_mendel_t2c/index.json \
        data/page_crops_mendel_t2bc/index.json data/page_crops_tchaik_t2c_test/index.json data/page_crops_tchaik_t2c_test2/index.json \
        data/page_crops_tchaik_t2c_test3/index.json --out data/vocab/semantic_v7v.json
"""
import argparse
import json
import os

LET = "CDEFGAB"


def chord_tokens():
    out = []
    for octv in range(3, 9):
        for i, L in enumerate(LET):
            h = octv * 7 + i
            if not (3 * 7 + 4 <= h <= 8 * 7 + 0):            # G3 .. C8
                continue
            for acc in ("", "#", "b"):
                out.append(f"chord-{L}{acc}{octv}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--base", default="data/vocab/semantic_v6v.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    base = json.load(open(args.base))
    have = set(base)
    new = []
    for t in chord_tokens():
        if t not in have:
            have.add(t)
            new.append(t)
    n_chord = len(new)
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
    print(f"{len(base)} + {n_chord} chord tones + {len(new) - n_chord} from the labels = {len(base) + len(new)} -> {args.out}")
    if len(new) > n_chord:
        print("from the labels:", new[n_chord:][:30])


if __name__ == "__main__":
    main()
