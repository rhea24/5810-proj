"""Generate synthetic training data with Verovio (multi-process).

    python scripts/gen_synthetic.py incipits --out data/synth_incipits --n 20000 --workers 8
    python scripts/gen_synthetic.py pages --out data/synth_pages --n 400 --workers 8
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _gen_incipits(task):
    from omr.data.synth import random_piece, render_incipit, crop_incipit
    out, start, n, seed, cont_frac, p_grace = task
    rng = random.Random(seed)
    entries = []
    for i in range(start, start + n):
        try:
            n_meas = rng.choice([2, 3, 4, 4, 5, 5, 6, 6, 7, 8, 9, 10])
            kw = {} if p_grace is None else {"p_grace": p_grace}
            piece = random_piece(rng, n_parts=1, n_measures=n_meas,
                                 p_dynamics=rng.choice([0.0, 0.2, 0.4]), p_artic=rng.choice([0.0, 0.1, 0.2]),
                                 p_hairpin=rng.choice([0.0, 0.1, 0.2]), p_slur=rng.choice([0.0, 0.1]), **kw)
            if rng.random() < cont_frac:
                piece.continuation = True
                piece.start_measure = rng.randint(2, 60)
            img, toks, extra = render_incipit(piece, px_per_unit=rng.uniform(0.085, 0.13))
            if extra["n_systems"] != 1 or extra["staff"] is None:
                continue
            img = crop_incipit(img, extra["staff"], rng, margin_mult=(0.8, 2.2))
            if img.shape[1] > 2400 or img.shape[1] < 300:
                continue
            fn = f"inc_{i:06d}.png"
            cv2.imwrite(os.path.join(out, fn), img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            entries.append({"id": f"synth_{i:06d}", "image": os.path.relpath(os.path.join(out, fn), "data").replace("\\", "/"),
                            "semantic": toks, "agnostic": [], "width": int(img.shape[1]), "height": int(img.shape[0])})
        except Exception as e:  # rare Verovio hiccups
            sys.stderr.write(f"incipit {i} failed: {e}\n")
    return entries


def _gen_pages(task):
    from omr.data.synth import chord_page_piece, random_piece, render_pages
    out, start, n, seed, max_parts, p_chord, grand_staff_frac = task
    rng = random.Random(seed)
    meta = []
    for i in range(start, start + n):
        try:
            if p_chord > 0:
                piece = chord_page_piece(rng, grand_staff_frac=grand_staff_frac, p_chord=p_chord, max_parts=max_parts)
            else:
                n_parts = rng.choice([1, 1, 1, 2, 2, 3, 4, min(max_parts, 6)])
                n_parts = min(n_parts, max_parts)
                piece = random_piece(rng, n_parts=n_parts, n_measures=rng.randint(8, 36),
                                     p_dynamics=rng.choice([0.2, 0.4, 0.6]), p_artic=rng.choice([0.05, 0.15, 0.3]),
                                     p_hairpin=rng.choice([0.05, 0.15, 0.3]), p_slur=rng.choice([0.0, 0.1, 0.2]))
            pages = render_pages(piece, px_per_unit=rng.uniform(0.085, 0.13), labels=rng.random() < 0.7)
            for pg in pages[:2]:
                fn = f"page_{i:05d}_{pg['page']}.png"
                cv2.imwrite(os.path.join(out, fn), pg["image"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                meta.append({"file": fn, "staves": pg["staves"], "boxes": pg["boxes"], "labels": pg["labels"],
                             "parts": [{"name": p.name, "abbr": p.abbr, "program": p.program, "transpose": p.transpose,
                                        "clef": list(p.clef)} for p in piece.parts]})
        except Exception as e:
            sys.stderr.write(f"page {i} failed: {e}\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["incipits", "pages"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-parts", type=int, default=6)
    ap.add_argument("--continuation-frac", type=float, default=0.0, help="incipits: fraction rendered as continuation systems")
    ap.add_argument("--p-grace", type=float, default=None,
                    help="incipits: per-note grace-note probability (generator default 0.04); recognizer v4's grace-dense mix uses 0.3")
    ap.add_argument("--p-chord", type=float, default=0.0, help="pages: per-note chord probability (0 = the monophonic recipe; D37's chord pages use 0.35)")
    ap.add_argument("--grand-staff-frac", type=float, default=0.6, help="pages with --p-chord: share of pages with a braced grand staff")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    chunk = max(1, (args.n + args.workers * 4 - 1) // (args.workers * 4))
    tasks = []
    start = 0
    while start < args.n:
        n = min(chunk, args.n - start)
        if args.mode == "incipits":
            tasks.append((args.out, start, n, args.seed * 1000003 + start, args.continuation_frac, args.p_grace))
        else:
            tasks.append((args.out, start, n, args.seed * 1000003 + start, args.max_parts, args.p_chord, args.grand_staff_frac))
        start += n
    fn = _gen_incipits if args.mode == "incipits" else _gen_pages
    results = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, tasks)):
            results.extend(r)
            print(f"  chunk {k+1}/{len(tasks)} done, total {len(results)}", flush=True)
    results.sort(key=lambda e: e.get("id", e.get("file", "")))
    index_name = "index.json" if args.mode == "incipits" else "meta.json"
    with open(os.path.join(args.out, index_name), "w") as f:
        json.dump(results, f)
    print(f"wrote {len(results)} items -> {os.path.join(args.out, index_name)}")


if __name__ == "__main__":
    main()
