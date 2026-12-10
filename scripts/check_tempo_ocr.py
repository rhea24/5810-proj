"""Measure tempo-mark OCR (omr/inference/tempo.py) on freshly rendered synthetic pages (held-out seed).

    python scripts/check_tempo_ocr.py --n 40 --seed 21 --out output/addons/tempo_ocr.json
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.data.augment import PhotoAugment  # noqa: E402
from omr.data.synth import random_piece, render_pages, time_token  # noqa: E402
from omr.inference.page import PagePipeline  # noqa: E402
from omr.inference.tempo import (TEMPO_D41C, detect_tempo, local_convention, mark_glyph, metronome_in_quarters,  # noqa: E402
                                 metronome_value, score_glyph_convention)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--photo", type=float, default=0.6)
    ap.add_argument("--out", default="output/addons/tempo_ocr.json")
    ap.add_argument("--meter-unit", action="store_true", help="D41: convert unitless figures by the piece's metre")
    ap.add_argument("--glyph-unit", action="store_true", help="D41b: the note value of the mark's glyph / the page's glyph convention")
    ap.add_argument("--photo-seed", type=int, default=None, help="seed the photo degradation (D42b: unseeded, two runs of the same code differed by up to 2 pages)")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    pipe = PagePipeline(None)
    aug = PhotoAugment(args.photo, geometry=False, seed=args.photo_seed)
    rows = []
    t0 = time.time()
    while len(rows) < args.n:
        piece = random_piece(rng, n_parts=rng.choice([1, 1, 2, 3]), n_measures=rng.randint(8, 16),
                             p_dynamics=0.3, p_artic=0.1, p_hairpin=0.1, p_slur=0.1, p_tempo=1.0)
        if not piece.tempo_bpm:
            continue
        pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.13), labels=rng.random() < 0.7)
        img = pages[0]["image"]
        row = {"text": piece.tempo_text, "expected": piece.tempo_bpm, "meter": time_token(*piece.meter)}
        for name, im in (("clean", img), ("photo", aug(img))):
            res = pipe.analyze(im, deskew=False, page_crop=False)
            bpm, source, ocr = detect_tempo(res.image, res.staves, default=-1)
            if args.meter_unit and bpm > 0:
                bpm = metronome_in_quarters(bpm, source, ocr, time_token(*piece.meter))
            if args.glyph_unit and bpm > 0:
                convention, evidence = score_glyph_convention([res])
                if TEMPO_D41C:
                    convention = local_convention(evidence, 0)
                bpm = metronome_value(bpm, source, ocr, mark_glyph(res.image, min(res.staves, key=lambda s: s.top)), convention)
            row[name] = {"bpm": bpm, "source": source, "ocr": ocr, "correct": bpm == piece.tempo_bpm}
        rows.append(row)
        print(f"{len(rows):3d} {piece.tempo_text!r:14s} expected {piece.tempo_bpm:4d}  clean -> {row['clean']['bpm']:4d} ({row['clean']['source']})"
              f"  photo -> {row['photo']['bpm']:4d} ({row['photo']['source']})", flush=True)
    summary = {"n": len(rows), "seed": args.seed, "photo": args.photo, "photo_seed": args.photo_seed, "meter_unit": args.meter_unit, "glyph_unit": args.glyph_unit,
               "clean_correct": sum(r["clean"]["correct"] for r in rows),
               "photo_correct": sum(r["photo"]["correct"] for r in rows),
               "words_correct_clean": sum(r["clean"]["correct"] for r in rows if not r["text"].startswith("q")),
               "words_total": sum(1 for r in rows if not r["text"].startswith("q")),
               "metronome_correct_clean": sum(r["clean"]["correct"] for r in rows if r["text"].startswith("q")),
               "metronome_total": sum(1 for r in rows if r["text"].startswith("q")),
               "seconds": time.time() - t0, "rows": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=1)
    print(f"clean {summary['clean_correct']}/{summary['n']}  photo {summary['photo_correct']}/{summary['n']}  "
          f"(words {summary['words_correct_clean']}/{summary['words_total']}, metronome {summary['metronome_correct_clean']}/{summary['metronome_total']})")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
