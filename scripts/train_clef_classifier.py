"""Train the clef classifier that names each staff's clef from the staff's start (omr/inference/clefs.py)."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from omr.data.augment import PhotoAugment  # noqa: E402
from omr.inference.clefs import CLASSES, WIN_H, WIN_W, ClefNet, clef_window  # noqa: E402

CI = {c: i for i, c in enumerate(CLASSES)}


def first_clef(sem):
    c = next((t for t in sem if t.startswith("clef-")), None)
    return c[len("clef-"):] if c else None


def held_out(i: str) -> bool:
    return int(hashlib.md5(i.encode()).hexdigest(), 16) % 10 == 0


def collect(args):
    rng = random.Random(0)
    split = json.load(open("data/primus_split.json"))
    train_ids, val_ids = set(split["train"]), set(split["val"])
    p2_stems = {os.path.splitext(e["file"])[0].rsplit("_", 1)[0]
                for e in json.load(open("data/corpus_pages/meta.json"))[:80]}
    train, val = [], []
    for src, path, cap in (("primus", "data/primus_index.json", args.cap_primus),
                           ("camera", "data/camera_primus_index.json", args.cap_camera)):
        by = defaultdict(list)
        vby = defaultdict(list)
        for e in json.load(open(path)):
            c = first_clef(e["semantic"])
            if c not in CI:
                continue
            if e["id"] in train_ids:
                by[c].append(("data/" + e["image"], c, src))
            elif e["id"] in val_ids and src == "primus":
                vby[c].append(("data/" + e["image"], c, src))
        for c, lst in by.items():
            rng.shuffle(lst)
            train += lst[:cap]
        for c, lst in vby.items():
            rng.shuffle(lst)
            val += lst[:args.cap_val]
    dropped_p2 = 0
    for src, path in (("synth", "data/synth_incipits_v3/index.json"), ("synth", "data/synth_incipits_v4/index.json"),
                      ("rare", "data/synth_rare_clefs/index.json"),
                      ("pagecrop", "data/page_crops_v5/index.json"), ("pagecrop", "data/page_crops_v6/index.json"),
                      ("realcrop", "data/page_crops_corpus/index.json")):
        for e in json.load(open(path)):
            c = first_clef(e["semantic"])
            if c not in CI:
                continue
            if src == "realcrop" and os.path.basename(e["image"]).rsplit("_", 2)[0] in p2_stems:
                dropped_p2 += 1
                continue
            (val if held_out(e["id"]) else train).append(("data/" + e["image"], c, src))
    return train, val, dropped_p2


class Windows(Dataset):
    def __init__(self, items, train: bool):
        self.items, self.train = items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, c, src = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            img = np.full((64, 256), 255, np.uint8)
        if self.train:
            rng = random.Random()
            h = img.shape[0]
            # only the columns a window can reach
            img = img[:, : int((WIN_W + 16) * h / WIN_H) + 4]
            a, b = rng.randint(-int(0.12 * h), int(0.12 * h)), rng.randint(-int(0.12 * h), int(0.12 * h))
            if a < 0:
                img = img[-a:]
            elif a > 0:
                img = cv2.copyMakeBorder(img, a, 0, 0, 0, cv2.BORDER_CONSTANT, value=255)
            if b < 0:
                img = img[: img.shape[0] + b]
            elif b > 0:
                img = cv2.copyMakeBorder(img, 0, b, 0, 0, cv2.BORDER_CONSTANT, value=255)
            if rng.random() < 0.5:
                img = PhotoAugment(rng.uniform(0.2, 0.9), geometry=False)(img)
            x = clef_window(img, shift=rng.randint(-6, 12))
        else:
            x = clef_window(img)
        return torch.from_numpy(x[None]), CI[c]


def evaluate(model, loader, device, items):
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x.to(device)).argmax(-1).cpu())
    preds = torch.cat(preds).tolist() if preds else []
    per_cls, per_src = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for (path, c, src), p in zip(items, preds):
        ok = int(CLASSES[p] == c)
        per_cls[c][0] += ok
        per_cls[c][1] += 1
        per_src[src][0] += ok
        per_src[src][1] += 1
    acc = sum(v[0] for v in per_cls.values()) / max(1, sum(v[1] for v in per_cls.values()))
    return {"acc": acc, "per_clef": {c: v for c, v in sorted(per_cls.items())},
            "per_source": {s: v for s, v in sorted(per_src.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/clef_v1")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--per-epoch", type=int, default=40000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cap-primus", type=int, default=4000)
    ap.add_argument("--cap-camera", type=int, default=2000)
    ap.add_argument("--cap-val", type=int, default=300)
    args = ap.parse_args()
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    os.makedirs(args.out, exist_ok=True)
    train, val, dropped_p2 = collect(args)
    cnt = Counter(c for _, c, _ in train)
    print("train", len(train), dict(cnt), "| val", len(val), dict(Counter(c for _, c, _ in val)),
          "| real crops dropped as P2 pieces:", dropped_p2, flush=True)
    weights = [1.0 / cnt[c] for _, c, _ in train]
    sampler = WeightedRandomSampler(weights, num_samples=args.per_epoch, replacement=True)
    dl = DataLoader(Windows(train, True), batch_size=args.bs, sampler=sampler, num_workers=args.workers,
                    persistent_workers=args.workers > 0)
    vdl = DataLoader(Windows(val, False), batch_size=256, shuffle=False, num_workers=args.workers)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClefNet(len(CLASSES)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (args.per_epoch // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps + 10, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    log = []
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach()) * len(y)
            n += len(y)
        m = evaluate(model, vdl, device, val)
        log.append({"epoch": ep, "train_loss": tot / max(n, 1), "val": m, "seconds": time.time() - t0})
        print(f"epoch {ep}: loss {tot / max(n, 1):.4f}  val acc {m['acc'] * 100:.2f}%  "
              f"{ {c: f'{a}/{b}' for c, (a, b) in m['per_clef'].items()} }  ({time.time() - t0:.0f}s)", flush=True)
        torch.save({"classes": CLASSES, "model": model.state_dict(), "win": [WIN_H, WIN_W], "val": m, "epoch": ep,
                    "args": vars(args)}, os.path.join(args.out, "best.pt"))
    json.dump({"train_counts": dict(cnt), "val_counts": dict(Counter(c for _, c, _ in val)),
               "dropped_p2_pieces": dropped_p2, "log": log}, open(os.path.join(args.out, "log.json"), "w"), indent=1)
    print("CLEF_TRAIN_DONE", flush=True)


if __name__ == "__main__":
    main()
