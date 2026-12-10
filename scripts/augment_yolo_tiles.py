"""Photo-degraded copy of the detector tiles (labels unchanged) for fine-tuning the detector on phone photos.

    python scripts/augment_yolo_tiles.py --src data/yolo_dyn --out data/yolo_dyn_photo --strength 0.7 --workers 6
"""
import argparse
import os
import random
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _work(task):
    src_img, src_lbl, out_img_dir, out_lbl_dir, strength, seed, do_aug = task
    from omr.data.augment import PhotoAugment
    from omr.inference.recognize import normalize_background
    random.seed(seed)
    import numpy as np
    np.random.seed(seed % (2 ** 31))
    img = cv2.imread(src_img, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0
    stem = Path(src_img).stem
    if do_aug:
        aug = PhotoAugment(strength, geometry=False)
        out = normalize_background(aug(img))
        stem = stem + "__ph"
    else:
        out = img
    cv2.imwrite(os.path.join(out_img_dir, stem + ".png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if os.path.exists(src_lbl):
        shutil.copyfile(src_lbl, os.path.join(out_lbl_dir, stem + ".txt"))
    else:
        open(os.path.join(out_lbl_dir, stem + ".txt"), "w").close()
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/yolo_dyn")
    ap.add_argument("--out", default="data/yolo_dyn_photo")
    ap.add_argument("--strength", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--val-aug-frac", type=float, default=0.5, help="fraction of val tiles that get a degraded copy")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    tasks = []
    for split in ("train", "val"):
        img_dir = Path(args.src) / "images" / split
        lbl_dir = Path(args.src) / "labels" / split
        out_img = Path(args.out) / "images" / split
        out_lbl = Path(args.out) / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True); out_lbl.mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(sorted(img_dir.glob("*.png"))):
            lbl = str(lbl_dir / (p.stem + ".txt"))
            tasks.append((str(p), lbl, str(out_img), str(out_lbl), args.strength, args.seed * 7919 + k, False))
            if split == "train" or random.random() < args.val_aug_frac:
                tasks.append((str(p), lbl, str(out_img), str(out_lbl), args.strength, args.seed * 7919 + k + 1, True))
    with Pool(args.workers) as pool:
        n = sum(pool.imap_unordered(_work, tasks, chunksize=16))
    src_yaml = open(Path(args.src) / "dyn.yaml").read().splitlines()
    with open(Path(args.out) / "dyn.yaml", "w") as f:
        for line in src_yaml:
            if line.startswith("path:"):
                line = f"path: {Path(args.out).resolve().as_posix()}"
            f.write(line + "\n")
    print(f"wrote {n} tiles -> {args.out}")


if __name__ == "__main__":
    main()
