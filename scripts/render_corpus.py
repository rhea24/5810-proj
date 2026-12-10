"""Render real music (music21 corpus) into evaluation pages with ground truth.

    python scripts/render_corpus.py --out data/corpus_pages --composer bach --n 60
    python scripts/render_corpus.py --out data/corpus_pages --composer monteverdi --n 30 --append
    python scripts/render_corpus.py --out data/corpus_pages_train --composer bach --n 300 --seed 5 --exclude-meta data/corpus_pages/meta.json
"""
import argparse
import json
import os
import random
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr.data.corpus import corpus_pieces, corpus_windows, qualified_key  # noqa: E402
from omr.data.synth import render_pages  # noqa: E402


def piece_key(source: str) -> str:
    import re
    return re.sub(r"\.(mxl|xml|krn|rntxt|abc|mid|musicxml)$", "", os.path.basename(source).lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/corpus_pages")
    ap.add_argument("--composer", default="bach")
    ap.add_argument("--composers", default="", help="comma-separated composer folders (overrides --composer)")
    ap.add_argument("--n", type=int, default=60, help="works per composer")
    ap.add_argument("--max-measures", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--exclude-meta", default="", help="meta.json of a benchmark whose source pieces must not be rendered (training renders, D35)")
    ap.add_argument("--chords", action="store_true", help="D37: keep chords, chordify homorhythmic voices, brace PartStaff pairs, render windows of supported bars")
    ap.add_argument("--exclude-keys", default="", help="a text file of qualified piece keys (one per line, e.g. joplin/maple_leaf_rag) never rendered")
    ap.add_argument("--max-windows", type=int, default=3, help="--chords: windows per work")
    ap.add_argument("--pages-per-window", type=int, default=2)
    ap.add_argument("--font", default="", help="Verovio music font (Leipzig when empty; "
                                               "Bravura, Gootville, Leland, Petaluma)")
    ap.add_argument("--min-chords", type=int, default=8, help="--chords: a window needs this many chord tones to be rendered")
    ap.add_argument("--min-measures", type=int, default=4, help="--chords: the shortest window rendered (bars)")
    ap.add_argument("--only-keys", default="",
                    help="--chords: a text file of qualified piece keys; only these works are rendered (the C1-real benchmark, "
                         "scripts/run_d37_benchmarks.sh); the composer folders are taken from the keys")
    args = ap.parse_args()
    exclude = set()
    if args.exclude_meta:
        exclude = {piece_key(e.get("source", "")) for e in json.load(open(args.exclude_meta, encoding="utf-8"))}
        print(f"excluding {len(exclude)} benchmark pieces (by piece name, any encoding) from {args.exclude_meta}")
    exclude_keys = set()
    if args.exclude_keys:
        exclude_keys = {qualified_key(line.strip()) for line in open(args.exclude_keys, encoding="utf-8")
                        if line.strip() and not line.startswith("#")}
        print(f"excluding {len(exclude_keys)} works by qualified key from {args.exclude_keys}: {sorted(exclude_keys)}")
    only_keys = None
    if args.only_keys:
        only_keys = [qualified_key(line.strip()) for line in open(args.only_keys, encoding="utf-8")
                     if line.strip() and not line.startswith("#")]
        print(f"rendering only {len(only_keys)} works by qualified key from {args.only_keys}: {only_keys}")
    os.makedirs(args.out, exist_ok=True)
    meta_path = os.path.join(args.out, "meta.json")
    meta = json.load(open(meta_path)) if (args.append and os.path.exists(meta_path)) else []
    have = {e["file"] for e in meta}
    rng = random.Random(args.seed)
    n_pages = 0
    composers = [c for c in (args.composers.split(",") if args.composers else [args.composer]) if c]
    if only_keys is not None:
        composers = sorted({k.split("/")[0] for k in only_keys})
    for composer in composers:
        if args.chords:
            items = corpus_windows(composer, limit=args.n, max_measures=args.max_measures, min_measures=args.min_measures,
                                   seed=args.seed, exclude=exclude, exclude_keys=exclude_keys, max_windows=args.max_windows,
                                   min_chords=args.min_chords, only_keys=only_keys)
        else:
            items = ((name, piece, None) for name, piece in
                     corpus_pieces(composer, limit=args.n, max_measures=args.max_measures, seed=args.seed, exclude=exclude,
                                   exclude_keys=exclude_keys))
        for name, piece, span in items:
            if args.chords:
                piece.spacing_staff = rng.choice([16, 18, 20])  # 8-10 staff spaces between staves
                piece.staff_spacing = {b: rng.choice([16, 18, 20]) for _, b in piece.braces}
            try:
                pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.125), labels=True, font=args.font or None)
            except Exception as e:
                sys.stderr.write(f"{name}: render failed: {e}\n")
                continue
            stem = os.path.splitext(name)[0].replace("/", "_")
            if span is not None:
                stem += f"_b{span[0]:04d}"
            for pg in pages[: args.pages_per_window]:
                fn = f"{stem}_{pg['page']}.png" if args.chords else f"{composer}_{stem}_{pg['page']}.png"
                if fn in have:
                    continue
                have.add(fn)
                cv2.imwrite(os.path.join(args.out, fn), pg["image"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                entry = {"file": fn, "staves": pg["staves"], "boxes": pg["boxes"], "labels": pg["labels"],
                         "parts": [{"name": p.name, "abbr": p.abbr, "program": p.program, "transpose": p.transpose,
                                    "clef": list(p.clef)} for p in piece.parts], "source": name}
                if span is not None:
                    entry["window"] = list(span)
                    entry["braces"] = [list(b) for b in piece.braces]
                meta.append(entry)
                n_pages += 1
            if args.chords:
                print(f"{name} bars {span[0]}-{span[1]}: {min(len(pages), args.pages_per_window)} page(s)", flush=True)
    json.dump(meta, open(meta_path, "w"))
    print(f"wrote {n_pages} pages ({len(meta)} total) -> {meta_path}")


if __name__ == "__main__":
    main()
