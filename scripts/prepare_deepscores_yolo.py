"""Convert DeepScoresV2 (dense) page annotations into a tiled YOLO dataset for the expressive-marking detector."""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from omr.data.marking_classes import CLASS_NAMES, DS2_TO_CLASS, LETTER_OF, merge_dynamic_letters  # noqa: E402


def load_split(root: Path, name: str):
    d = json.load(open(root / f"deepscores_{name}.json"))
    cats = {k: v for k, v in d["categories"].items() if v["annotation_set"] == "deepscores"}
    anns_by_img = defaultdict(list)
    letters_by_img = defaultdict(list)
    for aid, a in d["annotations"].items():
        name = None
        for cid in a["cat_id"]:
            if cid in cats:
                name = cats[cid]["name"]
                break
        if name is None:
            continue
        if name in LETTER_OF:
            letters_by_img[str(a["img_id"])].append((LETTER_OF[name], a["a_bbox"]))
            continue
        cls = DS2_TO_CLASS.get(name)
        if cls is None:
            continue
        anns_by_img[str(a["img_id"])].append((cls, a["a_bbox"]))
    for img_id, letters in letters_by_img.items():
        anns_by_img[img_id].extend(merge_dynamic_letters(letters))
    images = [(str(im["id"]), im["filename"], im["width"], im["height"]) for im in d["images"]]
    return images, anns_by_img


def tiles_for(w: int, h: int, size: int, overlap: int):
    step = size - overlap
    xs = list(range(0, max(1, w - size + 1), step))
    ys = list(range(0, max(1, h - size + 1), step))
    if xs[-1] + size < w:
        xs.append(max(0, w - size))
    if ys[-1] + size < h:
        ys.append(max(0, h - size))
    return [(x, y) for y in ys for x in xs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/deepscores/ds2_dense")
    ap.add_argument("--out", default="data/yolo_dyn")
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=192)
    ap.add_argument("--keep-empty", type=float, default=0.15)
    ap.add_argument("--min-inside", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)
    root, out = Path(args.root), Path(args.out)
    cls_index = {n: i for i, n in enumerate(CLASS_NAMES)}

    stats = Counter()
    for split_in, split_out in (("train", "train"), ("test", "val")):
        images, anns_by_img = load_split(root, split_in)
        (out / "images" / split_out).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split_out).mkdir(parents=True, exist_ok=True)
        n_tiles = 0
        for img_id, fname, w, h in images:
            path = root / "images" / fname
            if not path.exists():
                continue
            anns = anns_by_img.get(img_id, [])
            boxes = np.array([b for _, b in anns], dtype=np.float32).reshape(-1, 4)
            classes = [cls_index[c] for c, _ in anns]
            img = None
            for (tx, ty) in tiles_for(w, h, args.tile, args.overlap):
                lines = []
                if len(boxes):
                    x1 = np.clip(boxes[:, 0], tx, tx + args.tile); y1 = np.clip(boxes[:, 1], ty, ty + args.tile)
                    x2 = np.clip(boxes[:, 2], tx, tx + args.tile); y2 = np.clip(boxes[:, 3], ty, ty + args.tile)
                    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
                    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
                    keep = inter >= args.min_inside * np.maximum(area, 1)
                    for i in np.nonzero(keep)[0]:
                        cx = ((x1[i] + x2[i]) / 2 - tx) / args.tile
                        cy = ((y1[i] + y2[i]) / 2 - ty) / args.tile
                        bw = (x2[i] - x1[i]) / args.tile
                        bh = (y2[i] - y1[i]) / args.tile
                        if bw <= 0 or bh <= 0:
                            continue
                        lines.append(f"{classes[i]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                        stats[CLASS_NAMES[classes[i]]] += 1
                if not lines and random.random() > args.keep_empty:
                    continue
                if img is None:
                    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        break
                    if img.shape[1] != w or img.shape[0] != h:
                        img = cv2.resize(img, (w, h))
                tile = img[ty:ty + args.tile, tx:tx + args.tile]
                if tile.shape[0] < args.tile or tile.shape[1] < args.tile:
                    tile = cv2.copyMakeBorder(tile, 0, args.tile - tile.shape[0], 0, args.tile - tile.shape[1],
                                              cv2.BORDER_CONSTANT, value=255)
                stem = f"{Path(fname).stem}__{tx}_{ty}"
                cv2.imwrite(str(out / "images" / split_out / f"{stem}.png"), tile, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                with open(out / "labels" / split_out / f"{stem}.txt", "w") as f:
                    f.write("\n".join(lines))
                n_tiles += 1
        print(f"{split_out}: {n_tiles} tiles")

    with open(out / "dyn.yaml", "w") as f:
        f.write(f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(CLASS_NAMES)}\nnames:\n")
        for i, n in enumerate(CLASS_NAMES):
            f.write(f"  {i}: {n}\n")
    print("class counts:", stats.most_common())
    print("wrote", out / "dyn.yaml")


if __name__ == "__main__":
    main()
