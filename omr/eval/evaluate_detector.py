"""Page-level evaluation of the expressive-marking detector on pages with ground-truth boxes.

    python -m omr.eval.evaluate_detector --meta data/synth_pages/meta.json --n 40
    python -m omr.eval.evaluate_detector --meta data/corpus_pages/meta.json --n 40 --photo 0.8
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict

import cv2
import numpy as np

from omr.data.augment import PhotoAugment
from omr.data.marking_classes import CLASS_NAMES
from omr.inference.dynamics import MarkingDetector


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/detect/runs/yolo_dyn_v2/weights/best.pt")
    ap.add_argument("--meta", default="data/synth_pages/meta.json")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--start", type=int, default=0, help="first page of the window (0 = the benchmark pages)")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--class-conf", default="", help="JSON {class: confidence threshold} overriding --conf per class")
    ap.add_argument("--ignore-classes", default="",
                    help="comma-separated classes left out of the score on both sides, e.g. repeatDot: the synthetic pages "
                         "draw repeat barlines but their dots are not annotated, so every detection of one counted as wrong")
    ap.add_argument("--dump", default="", help="write raw detections + ground truth per page to this JSON")
    ap.add_argument("--no-stitch", action="store_true", help="ablation: drop border-cut pieces as the detector did before D17")
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--photo", type=float, default=0.0, help="photometric degradation strength (no geometry: boxes stay valid)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--normalize", action="store_true", help="apply the pipeline's background normalisation first")
    ap.add_argument("--out", default="")
    ap.add_argument("--device", default="", help="ultralytics device: 0 (GPU, default) or cpu")
    args = ap.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed)
    ignore_cls = {c for c in args.ignore_classes.split(",") if c}
    class_conf = json.load(open(args.class_conf)) if args.class_conf else None
    if isinstance(class_conf, dict) and "thresholds" in class_conf:
        class_conf = class_conf["thresholds"]
    det = MarkingDetector(args.weights, conf=args.conf, device=(args.device or None), class_conf=class_conf, stitch=not args.no_stitch)
    meta = json.load(open(args.meta))
    base = os.path.dirname(args.meta)
    items = meta[args.start: args.start + args.n]
    dump = []
    aug = PhotoAugment(args.photo, geometry=False) if args.photo > 0 else None
    tp = fp = fn = 0
    per = defaultdict(lambda: [0, 0, 0])
    t0 = time.time()
    n_pages = 0
    for it in items:
        img = cv2.imread(os.path.join(base, it["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None or not it["staves"]:
            continue
        if aug is not None:
            img = aug(img)
        if args.normalize:
            from omr.inference.recognize import normalize_background
            img = normalize_background(img)
        sp = float(np.median([s["spacing"] for s in it["staves"]]))
        scale = float(np.clip(20.0 / sp, 0.4, 2.5))
        dets = det.detect(img, scale=scale)
        gts = [(b["cls"], b["box"]) for b in it["boxes"] if b["cls"] in CLASS_NAMES and b["cls"] not in ignore_cls]
        dets = [d for d in dets if d.cls not in ignore_cls]
        if args.dump:
            dump.append({"file": it["file"], "size": [int(img.shape[0]), int(img.shape[1])], "spacing": sp, "scale": scale,
                         "gts": [[c, list(map(float, b))] for c, b in gts],
                         "dets": [[d.cls, round(float(d.conf), 4), [round(float(v), 1) for v in d.box]] for d in dets]})
        used = set()
        for d in sorted(dets, key=lambda d: -d.conf):
            best, bi = 0.0, None
            for gi, (c, b) in enumerate(gts):
                if gi in used or c != d.cls:
                    continue
                v = iou(b, d.box)
                if v > best:
                    best, bi = v, gi
            if bi is not None and best >= args.iou:
                used.add(bi); tp += 1; per[d.cls][0] += 1
            else:
                fp += 1; per[d.cls][1] += 1
        for gi, (c, b) in enumerate(gts):
            if gi not in used:
                fn += 1; per[c][2] += 1
        n_pages += 1
    el = time.time() - t0
    res = {"pages": n_pages, "start": args.start, "photo": args.photo, "normalize": args.normalize, "meta": args.meta, "weights": args.weights,
           "conf": args.conf, "class_conf": class_conf, "ignore_classes": sorted(ignore_cls), "stitch": not args.no_stitch, "tp": tp, "fp": fp, "fn": fn,
           "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "sec_per_page": el / max(n_pages, 1),
           "per_class": {c: {"tp": v[0], "fp": v[1], "fn": v[2]} for c, v in per.items()}}
    print(f"{args.meta} n={n_pages} photo={args.photo}: precision={res['precision']:.3f} recall={res['recall']:.3f} "
          f"(tp={tp} fp={fp} fn={fn}) {res['sec_per_page']:.1f}s/page")
    for c, v in sorted(per.items(), key=lambda kv: -sum(kv[1])):
        print(f"   {c:20s} tp={v[0]:4d} fp={v[1]:3d} fn={v[2]:3d}")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1)
    if args.dump:
        os.makedirs(os.path.dirname(args.dump) or ".", exist_ok=True)
        json.dump({"meta": args.meta, "start": args.start, "n": n_pages, "photo": args.photo, "normalize": args.normalize,
                   "weights": args.weights, "conf": args.conf, "iou": args.iou, "pages": dump}, open(args.dump, "w"))
        print("wrote", args.dump)


if __name__ == "__main__":
    main()
