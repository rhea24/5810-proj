"""Shared pieces for the model iterations that run on cached features (scripts/model_iters/cache_feats.py)."""
from __future__ import annotations

import collections
import glob
import json
import os
import random
import sys
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "final_iters"))
from omr.eval.metrics import align, edit_distance  # noqa: E402

FEATS = "output/model_iters/feats"
BUCKETS = [(0, 0, "never"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 999, "100-999"), (1000, 9999, "1,000-9,999"), (10000, 10 ** 9, "10,000+")]


def bucket(n: int) -> str:
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def manifest(name: str) -> dict:
    return json.load(open(f"{FEATS}/{name}/manifest.json"))


def vocab() -> List[str]:
    return ["<blank>"] + list(manifest("val")["vocab"])


def training_counts() -> collections.Counter:
    return collections.Counter(json.load(open("output/model_iters/train_token_counts.json")))


def shard_files(name: str) -> List[str]:
    return sorted(glob.glob(f"{FEATS}/{name}/b*.npz"))


def load_shard(path: str, keys: Sequence[str] = ("h",)):
    z = np.load(path, allow_pickle=True)
    out = {k: z[k] for k in keys}
    out["lengths"] = z["lengths"].astype(np.int64)
    out["gt"] = [list(g) for g in z["gt"]]
    return out


def batches(name: str, keys: Sequence[str] = ("h",), shards_per_batch: int = 1, shuffle: bool = False, seed: int = 0,
            device: str = "cuda", limit: int = 0) -> Iterator[dict]:
    """Batches of cached staves: ``shards_per_batch`` shards (12 staves each) padded to one tensor per key."""
    files = shard_files(name)
    if shuffle:
        random.Random(seed).shuffle(files)
    if limit:
        files = files[:limit]
    for a in range(0, len(files), shards_per_batch):
        parts = [load_shard(f, keys) for f in files[a:a + shards_per_batch]]
        T = max(p[keys[0]].shape[1] for p in parts)
        out = {"lengths": torch.from_numpy(np.concatenate([p["lengths"] for p in parts])).to(device), "gt": [g for p in parts for g in p["gt"]]}
        for k in keys:
            arrs = [np.pad(p[k], ((0, 0), (0, T - p[k].shape[1]), (0, 0))) for p in parts]
            out[k] = torch.from_numpy(np.concatenate(arrs).astype(np.float32)).to(device)
        yield out


def ctc_targets(gts: List[List[int]], device: str):
    flat = torch.tensor([t for g in gts for t in g], dtype=torch.long, device=device)
    lens = torch.tensor([len(g) for g in gts], dtype=torch.long, device=device)
    return flat, lens


def greedy(logits: torch.Tensor, lengths: torch.Tensor) -> List[List[int]]:
    arg = logits.argmax(-1).cpu().numpy()
    out = []
    for k, L in enumerate(lengths.tolist()):
        a = arg[k, :int(L)]
        if len(a) == 0:
            out.append([]); continue
        keep = np.concatenate([[True], a[1:] != a[:-1]]) & (a != 0)
        out.append(a[keep].tolist())
    return out


def value_of(tok: str) -> str:
    return tok.split("-", 1)[1].partition("_")[2].replace("_fermata", "")


def score(pairs: Sequence[Tuple[List[int], List[int]]], itos: List[str], counts) -> Dict:
    err = tok = exact = 0
    tot, bad = collections.Counter(), collections.Counter()
    dhf = [0, 0]
    for p, g in pairs:
        e = edit_distance(p, g)
        err += e; tok += len(g); exact += int(e == 0)
        m = {j: i for i, j in align(p, g)} if e else {j: j for j in range(len(g))}
        for j, t in enumerate(g):
            s = itos[t]
            if not s.startswith("note-"):
                continue
            q = itos[p[m[j]]] if j in m else None
            bk = bucket(counts.get(s, 0))
            tot[bk] += 1; bad[bk] += int(q != s)
            if s.endswith("_half._fermata"):
                dhf[1] += 1
                dhf[0] += int(not (q is not None and q.startswith("note-") and value_of(q) == "half."))
    return {"SER_pct": round(100 * err / max(tok, 1), 4), "errors": err, "tokens": tok, "staves": len(pairs), "staves_exact": exact,
            "wrong_notes": {b: [bad[b], tot[b]] for _, _, b in BUCKETS},
            "wrong_notes_under_100_examples": [sum(bad[b] for b in ("never", "1-9", "10-99")), sum(tot[b] for b in ("never", "1-9", "10-99"))],
            "wrong_notes_100_or_more": [sum(bad[b] for b in ("100-999", "1,000-9,999", "10,000+")), sum(tot[b] for b in ("100-999", "1,000-9,999", "10,000+"))],
            "dotted_half_under_a_fermata_value_wrong": dhf}


def brief(r: Dict) -> str:
    return (f"SER {r['SER_pct']:.3f} ({r['errors']} errors) | wrong notes, classes under 100 examples {r['wrong_notes_under_100_examples'][0]}/{r['wrong_notes_under_100_examples'][1]}, "
            f"100 or more {r['wrong_notes_100_or_more'][0]}/{r['wrong_notes_100_or_more'][1]} | dotted half under a fermata {r['dotted_half_under_a_fermata_value_wrong'][0]}/{r['dotted_half_under_a_fermata_value_wrong'][1]}")
