"""Model iteration 11, second part: the whole reader trained with the output layer built from parts.

    python scripts/model_iters/train_parts.py --out runs/m11_full_parts --init runs/crnn_v8p/best.pt --head parts
    python scripts/model_iters/train_parts.py --out runs/m11_full_flat  --init runs/crnn_v8/best.pt  --head flat
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cache_feats  # noqa: E402
import it11_head as H  # noqa: E402
from omr.data.primus import load_index, load_split  # noqa: E402
from omr.data.vocab import Vocab  # noqa: E402
from omr.models.crnn import CRNN  # noqa: E402
from omr.train.train_recognizer import EMA, build_loaders, evaluate  # noqa: E402

PRIMUS_INDEX = "data/primus_index_graceorder_sub8k_rare.json"
CROPS_TRAIN = "data/fonts/crops_Leipzig/index_train.json"


def write_indexes():
    if not os.path.exists(CROPS_TRAIN):
        json.dump(cache_feats.crops("train"), open(CROPS_TRAIN, "w"))
    if not os.path.exists(PRIMUS_INDEX):
        # rare-class staves go in the main index so that they keep their agnostic labels
        counts = H.train_counts()
        train_ids = set(load_split("data/primus_split.json")["train"])
        sub = load_index("data/primus_index_graceorder_sub8k.json")
        have = {e["id"] for e in sub}
        rare = [e for e in load_index("data/primus_index_graceorder.json") if e["id"] in train_ids and e["id"] not in have and
                min((counts.get(t, 0) for t in e["semantic"] if t.startswith(("note-", "gracenote-"))), default=10 ** 9) < 100]
        json.dump(sub + rare, open(PRIMUS_INDEX, "w"))


class PartsHead(nn.Module):
    """nn.Linear's place in the CRNN, with the weight written as R + X E (it11_head.PartsLayer)."""

    def __init__(self, layer: H.PartsLayer):
        super().__init__()
        self.layer = layer

    def forward(self, h):
        return self.layer(h)


def plain_state(model):
    sd = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("head_sem.")}
    if isinstance(model.head_sem, PartsHead):
        Wb = model.head_sem.layer.matrix().detach()
        sd["head_sem.weight"], sd["head_sem.bias"] = Wb[:, :-1].clone(), Wb[:, -1].clone()
    else:
        sd["head_sem.weight"], sd["head_sem.bias"] = model.head_sem.weight.detach().clone(), model.head_sem.bias.detach().clone()
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--head", choices=["parts", "flat"], default="parts")
    ap.add_argument("--keep", type=float, default=0.1, help="what is left of an unsupported per-class row after the run")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    write_indexes()
    device = "cuda"
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(a.init, map_location="cpu", weights_only=False)
    sem_vocab, agn_vocab = Vocab(ck["sem_vocab"]), Vocab(ck["agn_vocab"])
    data = argparse.Namespace(index=PRIMUS_INDEX, split="data/primus_split.json", extra_index=[], extra_frac=1.0,
                              extra_all=["data/synth_incipits_v4/index.json", "data/page_crops_v5/index.json", CROPS_TRAIN, CROPS_TRAIN],
                              limit_train=0, limit_val=1500, aug=0.6, no_geom_aug=False, xsqueeze=0.0, data_root="data", height=128, max_width=2400,
                              bs=a.bs, seed=0, workers=a.workers)
    train_loader, val_loader, sampler, n_train, n_val = build_loaders(data, sem_vocab, agn_vocab)
    model = CRNN(**ck["config"]).to(device)
    model.load_state_dict(ck["ema"] if ck.get("ema") is not None else ck["model"])
    if a.head == "parts":
        W = model.head_sem.weight.detach().cpu().numpy(); b = model.head_sem.bias.detach().cpu().numpy()
        model.head_sem = PartsHead(H.PartsLayer(W, b, ["<blank>"] + list(ck["sem_vocab"]), H.train_counts(), parts=True)).to(device)
    head_params = list(model.head_sem.parameters())
    body = [p for n, p in model.named_parameters() if not n.startswith("head_sem.")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head_params, "lr": a.head_lr}], weight_decay=1e-4, betas=(0.9, 0.98))
    total = a.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / 100 if it < 100 else
                                              0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (it - 100) / max(1, total - 100)))))
    decay = -math.log(max(a.keep, 1e-9)) / (a.head_lr * total) if (a.head == "parts" and a.keep < 1) else 0.0
    scaler = torch.amp.GradScaler("cuda")
    ema = EMA(model, 0.999)
    ctc = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    print(f"train={n_train} val={n_val} steps={total} head={a.head} decay={decay:.3f}", flush=True)
    log, best = [], float("inf")
    json.dump(vars(a), open(out / "args.json", "w"), indent=1)

    def save(name, epoch, metrics):
        plain = CRNN(**ck["config"])
        ck_out = {"model": plain_state(model), "ema": plain_state(ema.shadow), "config": plain.config(), "sem_vocab": ck["sem_vocab"],
                  "agn_vocab": ck["agn_vocab"], "epoch": epoch, "metrics": metrics, "args": dict(vars(a), max_width=2400)}
        plain.load_state_dict(ck_out["ema"])            # check: the multiplied-out layer fits an ordinary CRNN
        torch.save(ck_out, out / name)

    it = 0
    for epoch in range(a.epochs):
        model.train()
        sampler.set_epoch(epoch)
        t0 = time.time(); tot = n = 0
        for bi, batch in enumerate(train_loader):
            x = batch["images"].to(device, non_blocking=True); widths = batch["widths"].to(device)
            sem = batch["sem"].to(device); sem_lens = batch["sem_lens"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                sem_logits, agn_logits, lengths = model(x, widths)
            loss = ctc(sem_logits.float().log_softmax(-1).permute(1, 0, 2), sem, lengths, sem_lens)
            if agn_logits is not None and batch["agn_lens"].sum() > 0:
                loss = loss + 0.3 * ctc(agn_logits.float().log_softmax(-1).permute(1, 0, 2), batch["agn"].to(device), lengths, batch["agn_lens"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            if decay > 0:
                with torch.no_grad():
                    L = model.head_sem.layer
                    L.R[L.is_note] *= (1.0 - opt.param_groups[1]["lr"] * decay)
            ema.update(model)
            it += 1; tot += float(loss.detach()) * x.shape[0]; n += x.shape[0]
            if (bi + 1) % 100 == 0:
                print(f"  ep {epoch} [{bi + 1}/{len(train_loader)}] loss={tot / n:.4f} {(time.time() - t0) / (bi + 1) * 1000:.0f}ms/it", flush=True)
            if it % 500 == 0:
                save("last.pt", epoch - 1, {"iter": it})
            if os.environ.get("SMOKE") and it >= 3:
                save("last.pt", epoch - 1, {"iter": it})
                print("smoke: 3 steps and a save, loss", tot / n)
                return
        del x, sem_logits, agn_logits, loss
        torch.cuda.empty_cache()
        m = evaluate(ema.shadow, val_loader, sem_vocab, device)
        print(f"EPOCH {epoch} train_loss={tot / max(n, 1):.4f} val SER={m['SER'] * 100:.3f}% ({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_SER": m["SER"], "time_s": time.time() - t0})
        json.dump(log, open(out / "log.json", "w"), indent=1)
        save("last.pt", epoch, dict(m))
        if m["SER"] < best:
            best = m["SER"]
            save("best.pt", epoch, dict(m, best_ser=best))
    print(f"done. best val SER = {best * 100:.3f}%")


if __name__ == "__main__":
    main()
