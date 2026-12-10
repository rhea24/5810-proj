"""Cut training staves from synthetic pages with the page pipeline; data/synth_pages 0-79 are the P1 benchmark.

    python scripts/make_page_crops.py --meta data/synth_pages/meta.json --start 80 --out-dir data/page_crops_v5
"""
import argparse
import collections
import json
import os
import sys
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.inference.page import PagePipeline  # noqa: E402

STEP_INDEX = {s: i for i, s in enumerate("CDEFGAB")}
HOLLOW = ("whole", "half", "double_whole", "quadruple_whole")


def heads_outside(gt_staff, crop_box, scale=1.0, tol=1.0, axis=None):
    """Number of labelled heads outside the crop; crop_box is inclusive, in the analysed image (page * scale)."""
    x0, y0, x1, y1 = crop_box
    n = 0
    for h in gt_staff.get("heads") or []:
        bx0, by0, bx1, by1 = [v * scale for v in h["box"]]
        out_x = bx0 < x0 - tol or bx1 > x1 + 1 + tol
        out_y = by0 < y0 - tol or by1 > y1 + 1 + tol
        if (out_x and axis != "y") or (out_y and not out_x and axis != "x"):
            n += 1
    return n


def _diatonic(pitch):
    return int(pitch[-1]) * 7 + STEP_INDEX[pitch[0]]


def _density(dur):
    base = dur.rstrip(".").split("_fermata")[0]
    if base in ("sixteenth", "thirty_second", "sixty_fourth"):
        return "16th"
    return "8th" if base == "eighth" else "quarter"


def stacks_of(tokens):
    """(main pitch, main duration, [chord-tone pitches]) for every note of a target, in label order."""
    out = []
    for t in tokens:
        if t.startswith("note-"):
            pitch, dur = (t[5:].split("_", 1) + ["quarter"])[:2]
            out.append((pitch, dur, []))
        elif t.startswith("chord-") and out:
            out[-1][2].append(t[6:])
    return out


def chord_table(entries):
    tones = collections.Counter()
    stacks = collections.Counter()
    n_stacks = n_second = n_hollow = n_notes = 0
    for e in entries:
        for pitch, dur, chord in stacks_of(e["semantic"]):
            n_notes += 1
            if not chord:
                continue
            size, dens = 1 + len(chord), _density(dur)
            n_stacks += 1
            stacks[(size, dens)] += 1
            tones[(size, dens)] += len(chord)
            degs = sorted({_diatonic(p) for p in [pitch] + chord})
            if any(b - a == 1 for a, b in zip(degs, degs[1:])):
                n_second += 1
            if dur.rstrip(".").split("_fermata")[0] in HOLLOW:
                n_hollow += 1
    table = {"notes": n_notes, "stacks": n_stacks, "chord_tones": sum(tones.values()),
             "tones_by_size_density": {f"{k[0]}x{k[1]}": v for k, v in sorted(tones.items())},
             "stacks_by_size_density": {f"{k[0]}x{k[1]}": v for k, v in sorted(stacks.items())},
             "share_with_second": round(n_second / n_stacks, 4) if n_stacks else None,
             "share_hollow": round(n_hollow / n_stacks, 4) if n_stacks else None}
    vocab_path = os.path.join("data", "vocab", "semantic_v3.json")
    if os.path.exists(vocab_path):
        vocab = set(json.load(open(vocab_path, encoding="utf-8")))
        oov = collections.Counter(t for e in entries for t in e["semantic"] if t not in vocab)
        table["vocab"] = {"file": vocab_path, "oov_tokens": sum(oov.values()),
                          "staves_with_oov": sum(1 for e in entries if any(t not in vocab for t in e["semantic"])),
                          "oov_examples": oov.most_common(12)}
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/synth_pages/meta.json")
    ap.add_argument("--start", type=int, default=80)
    ap.add_argument("--end", type=int, default=0, help="0 = to the last page")
    ap.add_argument("--out-dir", default="data/page_crops_v5")
    ap.add_argument("--data-root", default="data")
    args = ap.parse_args()
    meta = json.load(open(args.meta))
    items = meta[args.start: (args.end or len(meta))]
    base = os.path.dirname(args.meta)
    os.makedirs(args.out_dir, exist_ok=True)
    pipe = PagePipeline(None)
    entries, staves, skipped, dropped, heads_out, t0 = [], [], 0, 0, 0, time.time()
    dropped_y = heads_out_y = 0
    n_pages = 0
    for pi, item in enumerate(items):
        img = cv2.imread(os.path.join(base, item["file"]), cv2.IMREAD_GRAYSCALE)
        gt = item["staves"]
        if img is None or not gt:
            continue
        n_pages += 1
        page = pipe.analyze(img, deskew=True)
        matched = set()
        for k, s in enumerate(page.staves):
            best, best_d = None, 1e9
            for gi, g in enumerate(gt):
                if gi in matched:
                    continue
                d = float(np.mean(np.abs(np.array(s.lines) / page.scale - np.array(g["lines"]))))
                if d < best_d:
                    best, best_d = gi, d
            if best is None or best_d >= 0.5 * gt[best]["spacing"]:
                skipped += 1
                continue
            matched.add(best)
            x0, y0, x1, y1 = s.crop_box
            outside = heads_outside(gt[best], s.crop_box, page.scale)
            if outside:
                dropped += 1
                heads_out += outside
                out_y = heads_outside(gt[best], s.crop_box, page.scale, axis="y")
                dropped_y += bool(out_y)
                heads_out_y += out_y
                continue
            crop = page.image[y0:y1 + 1, x0:x1 + 1]
            name = f"{os.path.splitext(item['file'])[0]}_s{k:02d}.png"
            cv2.imwrite(os.path.join(args.out_dir, name), crop)
            toks = [t for t in gt[best]["tokens"] if t != "keySignature-CM"]
            rel = os.path.relpath(os.path.join(args.out_dir, name), args.data_root).replace("\\", "/")
            entries.append({"id": f"pagecrop_{args.start + pi:04d}_{k:02d}", "image": rel, "semantic": toks, "agnostic": [],
                            "width": int(crop.shape[1]), "height": int(crop.shape[0])})
            staves.append({"id": entries[-1]["id"], "file": item["file"], "gt_index": best, "part": gt[best].get("part"),
                           "system": gt[best].get("system"), "spacing": gt[best]["spacing"],
                           "crop_h": (y1 - y0 + 1) / page.scale, "crop_w": (x1 - x0 + 1) / page.scale,
                           "crop_box": [v / page.scale for v in (x0, y0, x1, y1)], "n_heads": len(gt[best].get("heads") or [])})
        if pi % 50 == 0:
            print(f"page {args.start + pi}: {len(entries)} staves, {skipped} skipped, {dropped} dropped (heads outside the crop), "
                  f"{time.time() - t0:.0f}s", flush=True)
    json.dump(entries, open(os.path.join(args.out_dir, "index.json"), "w"))
    n_eighth = sum(1 for e in entries for t in e["semantic"] if t.startswith("note-") and "_eighth" in t)
    report = {"meta": args.meta, "pages": n_pages, "staves_kept": len(entries), "staves_unmatched": skipped,
              "staves_dropped_outside_crop": dropped, "heads_outside_crop": heads_out,
              "staves_dropped_outside_crop_y": dropped_y, "heads_outside_crop_y": heads_out_y,
              "staves_dropped_outside_crop_x_only": dropped - dropped_y, "heads_outside_crop_x": heads_out - heads_out_y,
              "crop_h_over_spacing": {q: round(float(np.percentile([s["crop_h"] / s["spacing"] for s in staves], p)), 3)
                                      for q, p in (("p5", 5), ("p25", 25), ("p50", 50), ("p75", 75), ("p95", 95))} if staves else {},
              "chords": chord_table(entries), "staves": staves, "seconds": round(time.time() - t0, 1)}
    json.dump(report, open(os.path.join(args.out_dir, "report.json"), "w"), indent=1)
    print(f"wrote {len(entries)} staves from {n_pages} pages ({skipped} unmatched skipped, {dropped} dropped with {heads_out} "
          f"heads outside the crop: {heads_out_y} above / below it, {heads_out - heads_out_y} beyond its ends); "
          f"eighth notes in targets: {n_eighth}; chord tones: {report['chords']['chord_tones']}")


if __name__ == "__main__":
    main()
