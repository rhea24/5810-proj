"""Build dataset indexes, the train/val/test split and token vocabularies.

    python scripts/build_index.py --data-root data
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.data.primus import build_index, load_index, make_split  # noqa: E402
from omr.data.vocab import Vocab  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--camera-dir", default="camera_primus/Corpus")
    args = ap.parse_args()
    root = args.data_root

    t = time.time()
    idx_path = os.path.join(root, "primus_index.json")
    if os.path.exists(idx_path):
        entries = load_index(idx_path)
        print(f"loaded existing index: {len(entries)}")
    else:
        entries = build_index(root, "primus", idx_path, image_suffixes=(".png",))
        print(f"PRIMUS index: {len(entries)} incipits ({time.time()-t:.0f}s)")

    split_path = os.path.join(root, "primus_split.json")
    if not os.path.exists(split_path):
        split = make_split([e["id"] for e in entries], split_path, seed=args.seed)
    else:
        split = json.load(open(split_path))
    print({k: len(v) for k, v in split.items()})

    # vocab from all clean data, test included: the vocabulary is closed
    vdir = os.path.join(root, "vocab")
    os.makedirs(vdir, exist_ok=True)
    sem = Vocab.build([e["semantic"] for e in entries])
    agn = Vocab.build([e["agnostic"] for e in entries])
    sem.save(os.path.join(vdir, "semantic.json"))
    agn.save(os.path.join(vdir, "agnostic.json"))
    print(f"vocab semantic={len(sem)-1} agnostic={len(agn)-1}")

    cnt = Counter(t.split("-")[0] for e in entries for t in e["semantic"])
    print("token categories:", cnt.most_common())
    lens = [len(e["semantic"]) for e in entries]
    print(f"semantic len mean={sum(lens)/len(lens):.1f} max={max(lens)}; "
          f"width mean={sum(e['width'] for e in entries)/len(entries):.0f} max={max(e['width'] for e in entries)}; "
          f"height mean={sum(e['height'] for e in entries)/len(entries):.0f}")

    cam_root = os.path.join(root, args.camera_dir)
    if os.path.isdir(cam_root):
        t = time.time()
        cam_path = os.path.join(root, "camera_primus_index.json")
        cam = build_index(root, args.camera_dir, cam_path, image_suffixes=("_distorted.jpg", "_distorted.png", ".jpg", ".png"))
        print(f"Camera-PrIMuS index: {len(cam)} ({time.time()-t:.0f}s)")
        unk = sum(1 for e in cam if any(tk not in sem for tk in e["semantic"]))
        print(f"  camera entries with tokens outside the semantic vocab: {unk}")


if __name__ == "__main__":
    main()
