"""D37 pre-check (CPU): the crop / label / register contract and the frame budget of chord columns at the reader's geometry.

    python scripts/d37_precheck.py --out output/d37 --n 50 --seed 700
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from omr.data.synth import CHORD_CAPS, CHORD_RANGE_SP, chord_page_piece, render_pages  # noqa: E402
from make_page_crops import _density  # noqa: E402

HEIGHT, WIDTH_DIV = 128, 4
SLACK = 0.8
QUANTS = (("p25", 25), ("p50", 50), ("p75", 75))


def render_set(out_dir, n_pieces, seed, range_sp, caps):
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    meta = []
    for i in range(n_pieces):
        piece = chord_page_piece(rng, range_sp=range_sp, chord_caps=caps)
        pages = render_pages(piece, px_per_unit=rng.uniform(0.085, 0.13), labels=rng.random() < 0.7)
        for pg in pages[:2]:
            fn = f"page_{i:05d}_{pg['page']}.png"
            cv2.imwrite(os.path.join(out_dir, fn), pg["image"], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            meta.append({"file": fn, "staves": pg["staves"], "boxes": pg["boxes"], "labels": pg["labels"],
                         "parts": [{"name": p.name, "abbr": p.abbr, "program": p.program, "transpose": p.transpose,
                                    "clef": list(p.clef)} for p in piece.parts]})
    path = os.path.join(out_dir, "meta.json")
    json.dump(meta, open(path, "w"))
    return path, meta


def cut(meta_path, out_dir):
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "make_page_crops.py"), "--meta", os.path.abspath(meta_path),
                    "--start", "0", "--out-dir", os.path.abspath(out_dir)], check=True)
    return json.load(open(os.path.join(out_dir, "report.json")))


def column_rows(meta, report):
    kept = {(s["file"], s["gt_index"]): s for s in report["staves"]}
    rows = []
    for item in meta:
        for gi, g in enumerate(item["staves"]):
            s = kept.get((item["file"], gi))
            if s is None:
                continue
            scale = HEIGHT / s["crop_h"]
            items = [(h["x"], h["dur"], h["measure"], True) for h in g.get("heads", []) if h["main"] and h["layer"] == 1 and not h["grace"]]
            items += [(r["x"], r["dur"], r["measure"], False) for r in g.get("rests", []) if r["layer"] == 1]
            items.sort()
            for a, b in zip(items, items[1:]):
                if not a[3] or a[2] != b[2] or b[0] - a[0] <= 0:
                    continue
                dx = b[0] - a[0]
                rows.append((_density(a[1]), dx, dx / g["spacing"], dx * scale / WIDTH_DIV, b[3] and _density(b[1]) == _density(a[1])))
    return rows


def frame_table(rows, crop_q):
    table = {}
    for cls in ("16th", "8th", "quarter"):
        sel = [r for r in rows if r[0] == cls]
        if not sel:
            continue
        runs = [r for r in sel if r[4]] or sel
        widths = np.array([r[2] for r in sel])
        frames = np.array([r[3] for r in sel])
        run_w = np.array([r[2] for r in runs])
        run_f = np.array([r[3] for r in runs])
        med_w = float(np.median(run_w))
        table[cls] = {"columns": len(sel), "columns_in_runs": len(runs),
                      "width_sp": {q: round(float(np.percentile(widths, p)), 2) for q, p in QUANTS},
                      "frames": {q: round(float(np.percentile(frames, p)), 2) for q, p in QUANTS},
                      "run_width_sp": {q: round(float(np.percentile(run_w, p)), 2) for q, p in QUANTS},
                      "run_frames": {q: round(float(np.percentile(run_f, p)), 2) for q, p in QUANTS},
                      "run_median_column_at_crop": {q: round(HEIGHT / WIDTH_DIV * med_w / crop_q[q], 2)
                                                    for q in ("p25", "p50", "p75") if crop_q.get(q)}}
    return table


def caps_from(table):
    caps = {}
    for cls, d in table.items():
        frames = min(d["run_frames"]["p25"], d["run_median_column_at_crop"].get("p50", d["run_frames"]["p25"]))
        caps[cls] = int(max(1, min(6, math.floor(SLACK * frames + 1e-9))))
    return caps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/d37")
    ap.add_argument("--n", type=int, default=50, help="chord pieces per iteration (the first two pages of each)")
    ap.add_argument("--seed", type=int, default=700, help="not a training (0/5/6), test (11/12/61) or C1 (71/72) seed")
    ap.add_argument("--range-sp", type=float, default=CHORD_RANGE_SP, help="the register bound to start from (spacings beyond the staff)")
    ap.add_argument("--max-iter", type=int, default=4)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    range_sp, caps = args.range_sp, dict(CHORD_CAPS)
    iterations = []
    t0 = time.time()
    for it in range(1, args.max_iter + 1):
        print(f"== iteration {it}: range {range_sp} sp, caps {caps}", flush=True)
        pages_dir, crops_dir = os.path.join(out, f"precheck_pages_{it}"), os.path.join(out, f"precheck_crops_{it}")
        meta_path, meta = render_set(pages_dir, args.n, args.seed, range_sp, caps)
        report = cut(meta_path, crops_dir)
        rows = column_rows(meta, report)
        table = frame_table(rows, report["crop_h_over_spacing"])
        new_caps = caps_from(table)
        n_heads = sum(len(s.get("heads", [])) for item in meta for s in item["staves"])
        rec = {"iteration": it, "range_sp": range_sp, "caps_used": dict(caps), "pieces": args.n, "pages": report["pages"],
               "staves_gt": sum(len(item["staves"]) for item in meta), "staves_kept": report["staves_kept"],
               "staves_unmatched": report["staves_unmatched"], "staves_dropped_outside_crop": report["staves_dropped_outside_crop"],
               "heads_total": n_heads, "heads_outside_crop": report["heads_outside_crop"],
               "heads_outside_crop_y": report["heads_outside_crop_y"], "heads_outside_crop_x": report["heads_outside_crop_x"],
               "staves_dropped_outside_crop_y": report["staves_dropped_outside_crop_y"],
               "staves_dropped_outside_crop_x_only": report["staves_dropped_outside_crop_x_only"],
               "crop_h_over_spacing": report["crop_h_over_spacing"], "columns": table, "caps_derived": new_caps,
               "chords": {k: v for k, v in report["chords"].items() if k != "vocab"}, "vocab": report["chords"].get("vocab")}
        iterations.append(rec)
        print(json.dumps({k: rec[k] for k in ("heads_outside_crop_y", "heads_outside_crop_x", "staves_dropped_outside_crop", "staves_kept",
                                              "crop_h_over_spacing", "caps_derived")}), flush=True)
        for cls, d in table.items():
            print(f"   {cls:8s} columns {d['columns']:5d} (in runs {d['columns_in_runs']})  width sp {d['width_sp']}  frames {d['frames']}  "
                  f"run frames {d['run_frames']}  median run column at crop {d['run_median_column_at_crop']}")
        supported = all(new_caps.get(k, 0) >= v for k, v in caps.items())
        clean = report["heads_outside_crop_y"] == 0 and supported and it > 1
        if clean:
            break
        if report["heads_outside_crop_y"] > 0:
            range_sp = round(range_sp - 0.5, 2)
        caps = new_caps if it == 1 else {k: min(caps.get(k, 6), v) for k, v in new_caps.items()}
    final = iterations[-1]
    result = {"written": time.strftime("%Y-%m-%d %H:%M"), "seed": args.seed, "pieces_per_iteration": args.n,
              "geometry": {"height": HEIGHT, "width_div": WIDTH_DIV, "crop_max_mult": 4.0, "slack": SLACK,
                           "frames": "width_px * (128 / crop_h_px) / 4; caps = floor(0.8 * min(p25 column frames, median column at the median crop))"},
              "iterations": iterations,
              "final": {"clean": final["heads_outside_crop_y"] == 0 and all(final["caps_derived"].get(k, 0) >= v for k, v in final["caps_used"].items()),
                        "range_sp": final["range_sp"], "chord_caps": final["caps_used"],
                        "crop_h_over_spacing": final["crop_h_over_spacing"], "columns": final["columns"],
                        "heads_outside_crop_y": final["heads_outside_crop_y"], "heads_outside_crop_x": final["heads_outside_crop_x"],
                        "staves_dropped_outside_crop": final["staves_dropped_outside_crop"],
                        "staves_dropped_outside_crop_x_only": final["staves_dropped_outside_crop_x_only"]},
              "module_constants": {"CHORD_CAPS": dict(CHORD_CAPS), "CHORD_RANGE_SP": CHORD_RANGE_SP},
              "seconds": round(time.time() - t0, 1)}
    result["module_constants"]["match_final"] = (dict(CHORD_CAPS) == final["caps_used"] and CHORD_RANGE_SP == final["range_sp"])
    json.dump(result, open(os.path.join(out, "precheck.json"), "w"), indent=1)
    print(f"final: range {final['range_sp']} sp, caps {final['caps_used']} (measured {final['caps_derived']}), heads above / below the "
          f"crop {final['heads_outside_crop_y']}, beyond its ends {final['heads_outside_crop_x']}, clean {result['final']['clean']}, "
          f"module constants match: {result['module_constants']['match_final']}  -> {os.path.join(out, 'precheck.json')}")
    if not result["module_constants"]["match_final"]:
        print("set CHORD_CAPS / CHORD_RANGE_SP in omr/data/synth.py to the final table and run the pre-check once more")


if __name__ == "__main__":
    main()
