"""PRIMUS / Camera-PrIMuS indexing, splitting and PyTorch datasets."""
from __future__ import annotations

import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .vocab import Vocab


def _read_tokens(path: Path) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    toks = [t.strip() for t in text.replace("\n", "\t").split("\t")]
    return [t for t in toks if t]


def _image_size(path: Path) -> Tuple[int, int]:
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def _find_image(d: Path, inc_id: str, suffixes: Sequence[str]) -> Optional[Path]:
    for suf in suffixes:
        p = d / f"{inc_id}{suf}"
        if p.exists():
            return p
    return None


def build_index(data_root: str, dataset_dir: str, out_path: str,
                image_suffixes: Sequence[str] = (".png",),
                workers: int = 16) -> List[Dict]:
    """Scan ``<data_root>/<dataset_dir>/package_*/<id>/`` and write a JSON index."""
    root = Path(data_root)
    base = root / dataset_dir
    inc_dirs: List[Path] = []
    pkgs = sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("package_"))
    if not pkgs:
        pkgs = [base]
    for pkg in pkgs:
        inc_dirs.extend(sorted(p for p in pkg.iterdir() if p.is_dir() and not p.name.startswith(".")))

    def process(d: Path) -> Optional[Dict]:
        inc_id = d.name
        sem = d / f"{inc_id}.semantic"
        agn = d / f"{inc_id}.agnostic"
        img = _find_image(d, inc_id, image_suffixes)
        if img is None or not sem.exists():
            return None
        try:
            w, h = _image_size(img)
        except Exception:
            return None
        entry = {
            "id": inc_id,
            "image": img.relative_to(root).as_posix(),
            "semantic": _read_tokens(sem),
            "agnostic": _read_tokens(agn) if agn.exists() else [],
            "width": int(w),
            "height": int(h),
        }
        if not entry["semantic"]:
            return None
        return entry

    with ThreadPoolExecutor(max_workers=workers) as ex:
        entries = [e for e in ex.map(process, inc_dirs) if e is not None]

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(entries, f)
    return entries


def load_index(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_split(ids: Sequence[str], out_path: str, seed: int = 1234,
               val_frac: float = 0.1, test_frac: float = 0.1) -> Dict[str, List[str]]:
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    split = {
        "test": sorted(ids[:n_test]),
        "val": sorted(ids[n_test:n_test + n_val]),
        "train": sorted(ids[n_test + n_val:]),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(split, f)
    return split


def load_split(path: str) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # PIL fallback (palette PNGs etc.)
        from PIL import Image
        img = np.array(Image.open(path).convert("L"))
    return img


def resize_to_height(img: np.ndarray, height: int, max_width: Optional[int] = None) -> np.ndarray:
    h, w = img.shape[:2]
    new_w = max(8, int(round(w * height / float(h))))
    if max_width is not None and new_w > max_width:
        new_w = max_width
    interp = cv2.INTER_AREA if height < h else cv2.INTER_LINEAR
    return cv2.resize(img, (new_w, height), interpolation=interp)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """uint8 white-background image to float tensor (1,H,W) with ink = 1."""
    x = 1.0 - img.astype(np.float32) / 255.0
    return torch.from_numpy(x)[None]


class StaffDataset(Dataset):
    """Single-staff images with semantic (+ optional agnostic) targets."""

    def __init__(self, entries: Sequence[Dict], data_root: str,
                 sem_vocab: Vocab, agn_vocab: Optional[Vocab] = None,
                 height: int = 128, max_width: int = 2400,
                 augment: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        # compact per-sample storage (workers receive a copy of the dataset on Windows)
        self.ids = [e["id"] for e in entries]
        self.images = [e["image"] for e in entries]
        self.sizes = np.array([(e["width"], e["height"]) for e in entries], dtype=np.int32).reshape(-1, 2)
        self.sem = [np.array(sem_vocab.encode(e["semantic"]), dtype=np.int16) for e in entries]
        if agn_vocab is not None:
            self.agn = [np.array(agn_vocab.encode(e["agnostic"]), dtype=np.int16) if e.get("agnostic") else np.zeros(0, np.int16)
                        for e in entries]
        else:
            self.agn = None
        self.data_root = data_root
        self.height = height
        self.max_width = max_width
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def est_width(self, i: int) -> int:
        w, h = self.sizes[i]
        return int(round(w * self.height / float(h)))

    def __getitem__(self, i: int):
        img = load_gray(os.path.join(self.data_root, self.images[i]))
        if self.augment is not None:
            try:
                img = self.augment(img)
            except Exception:
                pass
        img = resize_to_height(img, self.height, self.max_width)
        x = to_tensor(img)
        sem = torch.from_numpy(self.sem[i].astype(np.int64))
        if self.agn is not None:
            agn = torch.from_numpy(self.agn[i].astype(np.int64))
        else:
            agn = torch.zeros(0, dtype=torch.long)
        return x, sem, agn, self.ids[i]


def worker_init(worker_id: int) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def collate_staffs(batch):
    xs, sems, agns, ids = zip(*batch)
    H = xs[0].shape[1]
    W = max(x.shape[2] for x in xs)
    W = ((W + 63) // 64) * 64  # multiple of 64: fewer distinct shapes
    B = len(xs)
    out = torch.zeros(B, 1, H, W, dtype=torch.float32)
    widths = torch.zeros(B, dtype=torch.long)
    for i, x in enumerate(xs):
        out[i, :, :, : x.shape[2]] = x
        widths[i] = x.shape[2]
    sem_lens = torch.tensor([len(s) for s in sems], dtype=torch.long)
    agn_lens = torch.tensor([len(a) for a in agns], dtype=torch.long)
    sem_cat = torch.cat(sems) if sems else torch.zeros(0, dtype=torch.long)
    agn_cat = torch.cat(agns) if agns else torch.zeros(0, dtype=torch.long)
    return {
        "images": out, "widths": widths,
        "sem": sem_cat, "sem_lens": sem_lens,
        "agn": agn_cat, "agn_lens": agn_lens,
        "ids": list(ids),
    }


class BucketBatchSampler(Sampler[List[int]]):
    """Groups samples of similar width into batches to minimise padding."""

    def __init__(self, widths: Sequence[int], batch_size: int, shuffle: bool = True,
                 bucket_mult: int = 50, seed: int = 0, drop_last: bool = False):
        self.widths = list(widths)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.bucket_mult = bucket_mult
        self.seed = seed
        self.epoch = 0
        self.drop_last = drop_last

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _batches(self) -> List[List[int]]:
        idx = list(range(len(self.widths)))
        rng = random.Random(self.seed + self.epoch)
        if self.shuffle:
            rng.shuffle(idx)
            chunk = self.batch_size * self.bucket_mult
            batches: List[List[int]] = []
            for s in range(0, len(idx), chunk):
                part = sorted(idx[s:s + chunk], key=lambda i: self.widths[i])
                for b in range(0, len(part), self.batch_size):
                    batches.append(part[b:b + self.batch_size])
            rng.shuffle(batches)
        else:
            idx.sort(key=lambda i: self.widths[i])
            batches = [idx[b:b + self.batch_size] for b in range(0, len(idx), self.batch_size)]
        if self.drop_last:
            batches = [b for b in batches if len(b) == self.batch_size]
        return batches

    def __iter__(self):
        return iter(self._batches())

    def __len__(self) -> int:
        n = len(self.widths)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size
