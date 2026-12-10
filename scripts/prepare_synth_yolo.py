"""Add synthetic Verovio pages (with exact marking boxes) to the YOLO detector set."""
import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr.data.marking_classes import CLASS_INDEX  # noqa: E402
from omr.data.augment import PhotoAugment  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prepare_deepscores_yolo import tiles_for  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/synth_pages/meta.json")
    ap.add_argument("--out", default="data/yolo_dyn")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=192)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--keep-empty", type=float, default=0.1)
    ap.add_argument("--aug-frac", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    meta = json.load(open(args.meta))
    base = Path(args.meta).parent
    out = Path(args.out)
    aug = PhotoAugment(0.6, geometry=False)
    stats = Counter()
    n_tiles = 0
    for item in meta:
        split = "val" if random.random() < args.val_frac else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        img = cv2.imread(str(base / item["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        boxes = [(CLASS_INDEX[b["cls"]], b["box"]) for b in item["boxes"] if b["cls"] in CLASS_INDEX]
        for (tx, ty) in tiles_for(w, h, args.tile, args.overlap):
            lines = []
            for ci, (x1, y1, x2, y2) in boxes:
                cx1, cy1 = max(x1, tx), max(y1, ty)
                cx2, cy2 = min(x2, tx + args.tile), min(y2, ty + args.tile)
                if cx2 <= cx1 or cy2 <= cy1:
                    continue
                area = (x2 - x1) * (y2 - y1)
                if (cx2 - cx1) * (cy2 - cy1) < 0.6 * max(area, 1):
                    continue
                lines.append(f"{ci} {((cx1+cx2)/2-tx)/args.tile:.6f} {((cy1+cy2)/2-ty)/args.tile:.6f} "
                             f"{(cx2-cx1)/args.tile:.6f} {(cy2-cy1)/args.tile:.6f}")
                stats[ci] += 1
            if not lines and random.random() > args.keep_empty:
                continue
            tile = img[ty:ty + args.tile, tx:tx + args.tile]
            if tile.shape[0] < args.tile or tile.shape[1] < args.tile:
                tile = cv2.copyMakeBorder(tile, 0, args.tile - tile.shape[0], 0, args.tile - tile.shape[1],
                                          cv2.BORDER_CONSTANT, value=255)
            if split == "train" and random.random() < args.aug_frac:
                tile = aug(tile)
            stem = f"synth_{Path(item['file']).stem}__{tx}_{ty}"
            cv2.imwrite(str(out / "images" / split / f"{stem}.png"), tile, [cv2.IMWRITE_PNG_COMPRESSION, 3])
            with open(out / "labels" / split / f"{stem}.txt", "w") as f:
                f.write("\n".join(lines))
            n_tiles += 1
    print(f"synthetic tiles: {n_tiles}; class counts: {sorted(stats.items())}")


if __name__ == "__main__":
    main()
