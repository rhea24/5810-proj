"""Model iterations 11-13: cache the features of reader v8's frozen front end.

    python scripts/model_iters/cache_feats.py train|val|test|dev|p2c
"""
from __future__ import annotations

import collections
import json
import os
import random
import sys
import zlib

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from omr.data.augment import PhotoAugment  # noqa: E402
from omr.data.primus import BucketBatchSampler, StaffDataset, collate_staffs, load_index, load_split, worker_init  # noqa: E402
from omr.train.train_recognizer import load_model  # noqa: E402

OUT = "output/model_iters/feats"
CK = "runs/crnn_v8/best.pt"
CROPS = "data/fonts/crops_Leipzig/index.json"


def piece_of(entry):
    name = os.path.basename(entry["image"])
    return name.rsplit("_s", 1)[0].rsplit("_", 1)[0]


def crops(part):
    ex = load_index(CROPS)
    dev = lambda e: zlib.crc32(piece_of(e).encode()) % 5 == 0   # noqa: E731
    return [e for e in ex if dev(e) == (part == "dev")]


def groups(name, vocab):
    ok = lambda ex: [e for e in ex if all(t in vocab for t in e["semantic"])]   # noqa: E731
    split = load_split("data/primus_split.json")
    if name in ("val", "test"):
        ids = set(split[name])
        return [("S1 " + name, ok([e for e in load_index("data/primus_index.json") if e["id"] in ids]), 0.0)]
    if name == "dev":
        return [("corrected real-music crops, dev pieces", ok(crops("dev")), 0.0)]
    if name == "p2c":
        return [("corrected P2 pages as the pipeline cuts them", ok(load_index("data/fonts/crops_p2c_bench/index.json")), 0.0)]
    counts = collections.Counter(json.load(open("output/model_iters/train_token_counts.json")))
    train_ids = set(split["train"])
    full = [e for e in load_index("data/primus_index_graceorder.json") if e["id"] in train_ids]
    rare = [e for e in full if min((counts.get(t, 0) for t in e["semantic"] if t.startswith(("note-", "gracenote-"))), default=10 ** 9) < 100]
    rare_ids = {e["id"] for e in rare}
    sub = [e for e in load_index("data/primus_index_graceorder_sub8k.json") if e["id"] in train_ids and e["id"] not in rare_ids]
    inc = load_index("data/synth_incipits_v4/index.json")
    pc = load_index("data/page_crops_v5/index.json")
    cr = crops("train")
    return [("PrIMuS train, staves with a rare class", ok(rare), 0.0), ("PrIMuS train, 8,000-staff subset", ok(sub), 0.0),
            ("grace-note incipits", ok(inc), 0.0), ("synthetic page crops", ok(pc), 0.0), ("corrected real-music crops", ok(cr), 0.0),
            ("PrIMuS train, staves with a rare class (augmented)", ok(rare), 0.6), ("synthetic page crops (augmented)", ok(pc), 0.6),
            ("corrected real-music crops (augmented)", ok(cr), 0.6)]


def main(name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    model, vocab, _, ck = load_model(CK, device)
    for m in model.modules():
        if isinstance(m, torch.nn.LSTM):
            m.flatten_parameters()
    feats = {}
    model.proj.register_forward_hook(lambda m, inp, out: feats.__setitem__("f", out.detach()))
    model.head_sem.register_forward_hook(lambda m, inp, out: feats.__setitem__("h", inp[0].detach()))
    d = f"{OUT}/{name}"
    os.makedirs(d, exist_ok=True)
    manifest, k = [], 0
    for gname, entries, aug in groups(name, vocab):
        hook = PhotoAugment(aug, geometry=True) if aug > 0 else None
        ds = StaffDataset(entries, "data", vocab, None, height=model.height, max_width=int(ck.get("args", {}).get("max_width", 2400)), augment=hook)
        widths = [ds.est_width(i) for i in range(len(ds))]
        loader = DataLoader(ds, batch_sampler=BucketBatchSampler(widths, 12, shuffle=False), num_workers=3, collate_fn=collate_staffs,
                            worker_init_fn=worker_init)
        n = 0
        with torch.no_grad():
            for batch in loader:
                x = batch["images"].to(device); w = batch["widths"].to(device)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                    _, _, lengths = model(x, w)
                gts, offs = [], 0
                for L in batch["sem_lens"].tolist():
                    gts.append(batch["sem"][offs: offs + L].tolist()); offs += L
                np.savez(f"{d}/b{k:06d}.npz", f=feats["f"].float().cpu().numpy().astype(np.float16), h=feats["h"].float().cpu().numpy().astype(np.float16),
                         lengths=lengths.cpu().numpy(), gt=np.array(gts + [None], dtype=object)[:-1], ids=np.array(list(batch["ids"]), dtype=object))
                k += 1; n += len(gts)
        manifest.append({"group": gname, "staves": n, "augmentation": aug})
        print(f"{name}: {gname}: {n} staves", flush=True)
    json.dump({"reader": CK, "groups": manifest, "shards": k, "vocab": list(ck["sem_vocab"])}, open(f"{d}/manifest.json", "w"), indent=1)
    print(f"{name}: {sum(g['staves'] for g in manifest)} staves in {k} shards")


if __name__ == "__main__":
    main(sys.argv[1])
