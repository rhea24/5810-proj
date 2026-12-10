"""Measure the part-sheet mode (`OMRSystem.transcribe_parts`) on synthetic pieces rendered as one sheet per player.

    python scripts/eval_part_sheets.py --n 10 --seed 31 --device cpu --out output/addons/part_sheets.json
    python scripts/eval_part_sheets.py --assets assets/examples/quartet_parts --demo output/final_demo_v3/quartet_parts
"""
import argparse
import json
import os
import random
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr import DEFAULT_CKPT  # noqa: E402
from omr.data.synth import random_piece, render_part_sheets  # noqa: E402
from omr.eval.evaluate_pages import _photo  # noqa: E402
from omr.eval.metrics import evaluate_sequences  # noqa: E402
from omr.inference.full import OMRSystem  # noqa: E402
from omr.inference.page import merge_part_tokens  # noqa: E402

CORE = ("clef-", "keySignature-", "timeSignature-", "note-", "rest-", "gracenote-", "barline", "multirest-", "tie")


def core_tokens(toks):
    return [t for t in toks if t.startswith(CORE) and t != "keySignature-CM"]


def _with_margin(img, frac: float = 0.06):
    m = int(frac * img.shape[0])
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--detector", default="runs/detect/runs/yolo_dyn_v2/weights/best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=10, help="number of synthetic pieces")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--photo", type=float, default=0.8)
    ap.add_argument("--markings", action="store_true", help="run the detector during scoring (slower on CPU)")
    ap.add_argument("--out", default="output/addons/part_sheets.json")
    ap.add_argument("--assets", default="", help="write the first 4-part piece's sheets here (README example)")
    ap.add_argument("--demo", default="", help="export prefix for the full run (MIDI, stems, MusicXML, WAV) on the asset piece")
    args = ap.parse_args()
    system = OMRSystem(args.ckpt, args.detector, device=args.device)
    rng = random.Random(args.seed)
    random.seed(args.seed)          # PhotoAugment draws from the global generators
    import numpy as np
    np.random.seed(args.seed)
    rows = []
    t_start = time.time()
    asset_done = False
    for k in range(args.n):
        n_parts = rng.choice([2, 3, 4, 4, 5])
        piece = random_piece(rng, n_parts=n_parts, n_measures=rng.randint(8, 16), p_dynamics=0.3, p_artic=0.1,
                             p_hairpin=0.1, p_slur=0.1, p_tempo=0.5)
        sheets = render_part_sheets(piece, px_per_unit=rng.uniform(0.09, 0.12))
        gt = [core_tokens(merge_part_tokens([s["tokens"] for pg in pages for s in pg["staves"]])) for pages in sheets]
        imgs_by_mode = {"clean": [[pg["image"] for pg in pages] for pages in sheets],
                        "photo": [[_photo(_with_margin(pg["image"]), args.photo, rng) for pg in pages] for pages in sheets]}
        for mode in ("clean", "photo"):
            imgs = imgs_by_mode[mode]
            t0 = time.time()
            tr = system.transcribe_parts(imgs, deskew=(mode == "photo"), tempo=100, use_markings=args.markings)
            preds = [core_tokens(toks) for toks in tr.part_tokens]
            m = evaluate_sequences(preds, gt)
            inst_ok = sum(1 for g, p in zip(tr.instruments, piece.parts) if g.program == p.program)
            from omr.music.semantic import parse_sequence
            from omr.music.sync import split_measures
            n_bars_gt = len(split_measures(parse_sequence(gt[0])))
            bars_ok = int(tr.sync_report is not None and all(c == n_bars_gt for c in tr.sync_report["measure_counts"]))
            rows.append({"piece": k, "mode": mode, "n_parts": n_parts, "n_pages": sum(len(p) for p in sheets),
                         "measures": piece.n_measures, "SER": m["SER"], "PA": m["PA"], "RA": m["RA"], "NLA": m["NLA"],
                         "instruments_ok": inst_ok, "instruments": [(g.name, g.source) for g in tr.instruments],
                         "expected": [p.name for p in piece.parts], "bar_count_ok": bars_ok, "n_bars_gt": n_bars_gt,
                         "measure_counts": tr.sync_report["measure_counts"] if tr.sync_report else None,
                         "tempo": tr.tempo_info, "tempo_expected": piece.tempo_bpm, "seconds": time.time() - t0})
            print(f"piece {k} {mode:5s} parts={n_parts} SER={m['SER']*100:.2f}% PA={m['PA']*100:.1f}% instruments {inst_ok}/{n_parts} "
                  f"bars {'ok' if bars_ok else tr.sync_report['measure_counts'] if tr.sync_report else '-'} ({time.time()-t0:.0f}s)", flush=True)
        if args.assets and not asset_done and n_parts == 4:
            os.makedirs(args.assets, exist_ok=True)
            files = []
            for pi, pages in enumerate(sheets):
                name = piece.parts[pi].name.replace(" ", "_")
                for pg_i, pg in enumerate(pages):
                    fn = os.path.join(args.assets, f"part{pi+1}_{name}" + (f"_p{pg_i+1}" if len(pages) > 1 else "") + ".png")
                    cv2.imwrite(fn, pg["image"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                    files.append(fn)
                    if pg_i == 0:
                        cv2.imwrite(fn.replace(".png", "_photo.jpg"), _photo(_with_margin(pg["image"]), args.photo, random.Random(pi)),
                                    [cv2.IMWRITE_JPEG_QUALITY, 80])
            json.dump({"parts": [{"name": p.name, "program": p.program, "transpose": p.transpose} for p in piece.parts],
                       "measures": piece.n_measures, "tempo": piece.tempo_bpm, "files": files},
                      open(os.path.join(args.assets, "meta.json"), "w"), indent=1)
            if args.demo:
                tr = system.transcribe_parts([[pg["image"] for pg in pages] for pages in sheets], deskew=False, tempo=100, use_markings=True)
                out = system.export(tr, args.demo)
                print("demo export:", {k_: (v if isinstance(v, str) else len(v)) for k_, v in out.items()})
            asset_done = True
    by_mode = {}
    for mode in ("clean", "photo"):
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        n_parts_total = sum(r["n_parts"] for r in rs)
        by_mode[mode] = {"pieces": len(rs), "parts": n_parts_total,
                         "SER_mean": sum(r["SER"] for r in rs) / len(rs), "PA_mean": sum(r["PA"] for r in rs) / len(rs),
                         "instruments_correct": sum(r["instruments_ok"] for r in rs) / max(n_parts_total, 1),
                         "bar_count_correct": sum(r["bar_count_ok"] for r in rs) / len(rs)}
    summary = {"seed": args.seed, "photo": args.photo, "markings": args.markings, "ckpt": args.ckpt, "by_mode": by_mode,
               "seconds": time.time() - t_start, "rows": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=1)
    for mode, v in by_mode.items():
        print(f"{mode}: {v['pieces']} pieces / {v['parts']} parts: mean SER {v['SER_mean']*100:.2f}%  PA {v['PA_mean']*100:.1f}%  "
              f"instruments {v['instruments_correct']*100:.0f}%  bar counts {v['bar_count_correct']*100:.0f}%")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
