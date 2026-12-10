"""Synthetic violin pages: single treble-staff parts reaching far above the staff, optionally with stops.

    python scripts/make_violin_synth.py --out data/synth_violin --n-pages 300 --seed 49
    python scripts/make_violin_synth.py --out data/synth_violin2 --n-pages 300 --seed 53 --chords
"""
import argparse
import json
import os
import random
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from omr.data.synth import random_piece, render_pages  # noqa: E402

VIOLIN = ("Violin", "Vln.", ("G", 2), 40, 0)
DUR_V = [(16, 0, 3.0), (8, 0, 3.0), (4, 0, 2.0), (8, 1, 0.8), (16, 1, 0.3), (32, 0, 0.6), (2, 0, 0.8), (4, 1, 0.6),
         (2, 1, 0.3), (1, 0, 0.2)]
DUR_V2 = [(16, 0, 2.5), (8, 0, 2.5), (4, 0, 2.0), (8, 1, 0.8), (16, 1, 0.3), (32, 0, 0.5), (2, 0, 2.2), (4, 1, 0.6),
          (2, 1, 0.9), (1, 0, 0.6)]
VIOLIN_CHORD_CAPS = {"16th": 2, "8th": 3, "quarter": 4}
TOP = 7 * 7 + 1  # the pitch D7 as a diatonic number (octave * 7 + step)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pages", type=int, default=300)
    ap.add_argument("--seed", type=int, default=49)
    ap.add_argument("--chords", action="store_true", help="D53: stops and more open heads above the staff")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    meta = []
    for i in range(args.n_pages):
        kw = {}
        if args.chords:
            kw = dict(p_chord=rng.uniform(0.04, 0.22), chord_caps=VIOLIN_CHORD_CAPS, p_second=0.1, p_hollow=0.4)
        piece = random_piece(rng, n_parts=1, n_measures=rng.randint(16, 36), instruments=[VIOLIN], keep_clef=True,
                             range_sp=rng.choice([1.5, 2.0, 2.5]), range_above_sp=rng.choice([3.0, 4.0, 5.0, 6.0, 7.0]),
                             vocab_hi=TOP, p_high=rng.uniform(0.05, 0.45 if args.chords else 0.35), p_clef_change=0.0,
                             p_multirest=0.03, dur_choices=DUR_V2 if args.chords else DUR_V, **kw)
        pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.13))
        for pg in pages:
            fn = f"page_{i:04d}_{pg['page']}.png"
            cv2.imwrite(os.path.join(args.out, fn), pg["image"])
            meta.append({"file": fn, "staves": pg["staves"], "boxes": pg["boxes"], "labels": pg["labels"],
                         "parts": [{"name": p.name, "program": p.program, "transpose": p.transpose} for p in piece.parts]})
        if (i + 1) % 25 == 0:
            print(f"{i + 1} pieces, {len(meta)} pages", flush=True)
    json.dump(meta, open(os.path.join(args.out, "meta.json"), "w"))
    print(f"wrote {len(meta)} pages to {args.out}")


if __name__ == "__main__":
    main()
