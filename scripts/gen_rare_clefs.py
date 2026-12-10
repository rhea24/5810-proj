"""Generate single staves in the clefs that training data rarely show, for the clef classifier."""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
RARE = [("F", 5), ("F", 3), ("C", 2), ("G", 1), ("C", 4), ("C", 3)]
WEIGHTS = [4, 2, 2, 2, 1, 1]


def _gen(task):
    from omr.data.synth import crop_incipit, random_piece, render_incipit
    out, start, n, seed = task
    rng = random.Random(seed)
    entries = []
    for i in range(start, start + n):
        try:
            clef = rng.choices(RARE, weights=WEIGHTS)[0]
            n_meas = rng.choice([2, 3, 4, 4, 5, 5, 6, 6, 7, 8])
            piece = random_piece(rng, n_parts=1, n_measures=n_meas, instruments=[("Staff", "St.", clef, 0, 0)],
                                 keep_clef=True, p_clef_change=0.0, p_dynamics=rng.choice([0.0, 0.2, 0.4]),
                                 p_artic=rng.choice([0.0, 0.1, 0.2]), p_hairpin=rng.choice([0.0, 0.1]),
                                 p_slur=rng.choice([0.0, 0.1]))
            if rng.random() < 0.5:
                piece.continuation = True
                piece.start_measure = rng.randint(2, 60)
            img, toks, extra = render_incipit(piece, px_per_unit=rng.uniform(0.085, 0.13))
            if extra["n_systems"] != 1 or extra["staff"] is None:
                continue
            img = crop_incipit(img, extra["staff"], rng, margin_mult=(0.8, 2.2))
            if img.shape[1] > 2400 or img.shape[1] < 300:
                continue
            fn = f"rare_{i:06d}.png"
            cv2.imwrite(os.path.join(out, fn), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            entries.append({"id": f"rare_{i:06d}", "image": os.path.relpath(os.path.join(out, fn), "data").replace("\\", "/"),
                            "semantic": toks, "agnostic": [], "width": int(img.shape[1]), "height": int(img.shape[0])})
        except Exception as e:  # rare Verovio hiccups
            sys.stderr.write(f"staff {i} failed: {e}\n")
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth_rare_clefs")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    chunk = max(1, args.n // (args.workers * 4))
    tasks = [(args.out, s, min(chunk, args.n - s), args.seed * 1000003 + s) for s in range(0, args.n, chunk)]
    with Pool(args.workers) as pool:
        entries = [e for part in pool.map(_gen, tasks) for e in part]
    json.dump(entries, open(os.path.join(args.out, "index.json"), "w"))
    from collections import Counter
    print(len(entries), Counter(next(t for t in e["semantic"] if t.startswith("clef-")) for e in entries))


if __name__ == "__main__":
    main()
