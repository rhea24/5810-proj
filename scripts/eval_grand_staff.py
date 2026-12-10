"""Measure grand-staff (piano) support on synthetic pieces rendered as score pages, clean and as simulated photos.

    python scripts/eval_grand_staff.py --n 12 --seed 41 --device cpu --out output/addons/grand_staff.json
    python scripts/eval_grand_staff.py --assets assets/examples/piano --demo output/final_demo_v3/piano
"""
import argparse
import json
import os
import random
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr import DEFAULT_CKPT  # noqa: E402
from omr.data.synth import random_piece, render_pages  # noqa: E402
from omr.eval.evaluate_pages import _photo  # noqa: E402
from omr.eval.metrics import evaluate_sequences  # noqa: E402
from omr.inference.full import OMRSystem  # noqa: E402
from omr.inference.page import merge_part_tokens  # noqa: E402

CORE = ("clef-", "keySignature-", "timeSignature-", "note-", "rest-", "gracenote-", "barline", "multirest-", "tie")


def core_tokens(toks):
    return [t for t in toks if t.startswith(CORE) and t != "keySignature-CM"]


def _with_margin(img, frac=0.06):
    m = int(frac * img.shape[0])
    return cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--detector", default="runs/detect/runs/yolo_dyn_v2/weights/best.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--photo", type=float, default=0.8)
    ap.add_argument("--markings", action="store_true")
    ap.add_argument("--out", default="output/addons/grand_staff.json")
    ap.add_argument("--assets", default="", help="write the first piano-only piece's page here (README example)")
    ap.add_argument("--demo", default="", help="export prefix for the full run on the asset piece")
    args = ap.parse_args()
    system = OMRSystem(args.ckpt, args.detector, device=args.device)
    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    rows = []
    t_start = time.time()
    asset_done = False
    for k in range(args.n):
        n_parts = rng.choice([2, 2, 3, 4])
        piece = random_piece(rng, n_parts=n_parts, n_measures=rng.randint(8, 14), p_dynamics=0.3, p_artic=0.1,
                             p_hairpin=0.1, p_slur=0.1, p_tempo=0.4, grand_staff=True)
        pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.12), labels=True)
        gt = []
        for pi in range(n_parts):
            gt.append(core_tokens(merge_part_tokens([s["tokens"] for pg in pages for s in pg["staves"] if s["part"] == pi])))
        imgs_by_mode = {"clean": [pg["image"] for pg in pages],
                        "photo": [_photo(_with_margin(pg["image"]), args.photo, rng) for pg in pages]}
        for mode in ("clean", "photo"):
            t0 = time.time()
            tr = system.transcribe(imgs_by_mode[mode], deskew=(mode == "photo"), tempo=100, use_markings=args.markings)
            s = tr.summary()
            preds = [core_tokens(t) for t in tr.part_tokens]
            n = min(len(preds), len(gt))
            m = evaluate_sequences(preds[:n], gt[:n]) if n else {"SER": 1.0, "PA": 0.0, "RA": 0.0, "NLA": 0.0}
            groups = s["instrument_groups"]
            brace_ok = int(any(g["parts"] == [0, 1] for g in groups))
            piano_ok = int(len(tr.instruments) >= 2 and tr.instruments[0].program == 0 and tr.instruments[1].program == 0 and brace_ok)
            n_instruments = len(tr.instruments) - sum(len(g["parts"]) - 1 for g in groups)
            others_ok = sum(1 for gi, pi in zip(tr.instruments[2:], piece.parts[2:]) if gi.program == pi.program)
            bars_ok = int(s["sync"] is not None and len(set(s["sync"]["measure_counts"])) == 1) if n_parts > 1 else 1
            rows.append({"piece": k, "mode": mode, "n_parts": n_parts, "n_pages": len(pages), "brace_detected": brace_ok,
                         "piano_identified": piano_ok, "n_instruments": n_instruments, "n_instruments_expected": n_parts - 1,
                         "other_instruments_ok": others_ok, "parts_found": len(preds), "SER": m["SER"], "PA": m["PA"],
                         "RA": m["RA"], "NLA": m["NLA"], "bars_agree": bars_ok,
                         "measure_counts": s["sync"]["measure_counts"] if s["sync"] else None,
                         "instruments": [(g.name, g.source, g.group, g.staff_role) for g in tr.instruments],
                         "seconds": time.time() - t0})
            print(f"piece {k} {mode:5s} parts={n_parts} brace={'yes' if brace_ok else 'NO '} piano={'ok' if piano_ok else 'NO'} "
                  f"instruments {n_instruments}/{n_parts-1} SER={m['SER']*100:.2f}% PA={m['PA']*100:.1f}% ({time.time()-t0:.0f}s)", flush=True)
        if args.assets and not asset_done and n_parts == 2:
            os.makedirs(args.assets, exist_ok=True)
            cv2.imwrite(os.path.join(args.assets, "piano_page.png"), pages[0]["image"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            cv2.imwrite(os.path.join(args.assets, "piano_photo.jpg"), imgs_by_mode["photo"][0], [cv2.IMWRITE_JPEG_QUALITY, 80])
            json.dump({"parts": [{"name": p.name, "program": p.program, "clef": list(p.clef)} for p in piece.parts],
                       "measures": piece.n_measures, "tempo": piece.tempo_bpm, "braces": piece.braces},
                      open(os.path.join(args.assets, "meta.json"), "w"), indent=1)
            if args.demo:
                tr = system.transcribe([pages[0]["image"]], deskew=False, tempo=100, use_markings=True)
                out = system.export(tr, args.demo)
                print("demo export:", {k_: (v if isinstance(v, str) else len(v)) for k_, v in out.items()})
                tr = system.transcribe([imgs_by_mode["photo"][0]], deskew=True, tempo=100, use_markings=True)
                system.export(tr, args.demo + "_photo")
            asset_done = True
    by_mode = {}
    for mode in ("clean", "photo"):
        rs = [r for r in rows if r["mode"] == mode]
        if rs:
            by_mode[mode] = {"pieces": len(rs), "brace_detected": sum(r["brace_detected"] for r in rs) / len(rs),
                             "piano_identified": sum(r["piano_identified"] for r in rs) / len(rs),
                             "instrument_count_correct": sum(r["n_instruments"] == r["n_instruments_expected"] for r in rs) / len(rs),
                             "SER_mean": sum(r["SER"] for r in rs) / len(rs), "PA_mean": sum(r["PA"] for r in rs) / len(rs),
                             "bars_agree": sum(r["bars_agree"] for r in rs) / len(rs)}
    summary = {"seed": args.seed, "photo": args.photo, "markings": args.markings, "ckpt": args.ckpt, "by_mode": by_mode,
               "seconds": time.time() - t_start, "rows": rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(summary, open(args.out, "w"), indent=1)
    for mode, v in by_mode.items():
        print(f"{mode}: {v['pieces']} pieces: brace {v['brace_detected']*100:.0f}%  piano {v['piano_identified']*100:.0f}%  "
              f"instrument count {v['instrument_count_correct']*100:.0f}%  mean SER {v['SER_mean']*100:.2f}%  PA {v['PA_mean']*100:.1f}%  bars agree {v['bars_agree']*100:.0f}%")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
