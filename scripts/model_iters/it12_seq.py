"""Model iteration 12: the sequence model, recurrence against self-attention.

    python scripts/model_iters/it12_seq.py <arm> [--epochs 8] [--kd 1.0] [--lr 1e-3] [--tag name]
    python scripts/model_iters/it12_seq.py report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402

OUT = "output/model_iters/it12"
CK = "runs/crnn_v8/best.pt"
D = 512


class Positions(nn.Module):
    """Where a frame is: fixed sinusoids plus a learnt convolution over neighbouring frames."""

    def __init__(self, d=D, kernel=15):
        super().__init__()
        self.conv = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=16)
        self.d = d

    def forward(self, x):
        T = x.shape[1]
        pos = torch.arange(T, device=x.device, dtype=torch.float32)[:, None]
        div = torch.exp(torch.arange(0, self.d, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / self.d))
        pe = torch.zeros(T, self.d, device=x.device)
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        return x + pe[None].to(x.dtype) + torch.nn.functional.gelu(self.conv(x.transpose(1, 2))).transpose(1, 2)


class BiLSTMs(nn.Module):
    def __init__(self, layers=2, hidden=256, dropout=0.25):
        super().__init__()
        self.rnns = nn.ModuleList([nn.LSTM(D, hidden, num_layers=1, bidirectional=True, batch_first=True) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x, lengths):
        T = x.shape[1]
        out = x.float()
        with torch.autocast(device_type="cuda", enabled=False):
            for i, rnn in enumerate(self.rnns):
                if i > 0:
                    out = self.drop(out)
                packed = pack_padded_sequence(out, lengths.cpu(), batch_first=True, enforce_sorted=False)
                out, _ = rnn(packed)
                out, _ = pad_packed_sequence(out, batch_first=True, total_length=T)
        return out


class Attention(nn.Module):
    """Transformer encoder layers. ``gated``: each layer's change is scaled by a weight that starts at 0."""

    def __init__(self, layers, dropout=0.1, gated=False, positions=True):
        super().__init__()
        self.pos = Positions() if positions else None
        self.layers = nn.ModuleList([nn.TransformerEncoderLayer(D, 8, 1024, dropout=dropout, batch_first=True, norm_first=True)
                                     for _ in range(layers)])
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(layers)]) if gated else None
        self.norm = None if gated else nn.LayerNorm(D)

    def forward(self, x, lengths):
        T = x.shape[1]
        pad = torch.arange(T, device=x.device)[None] >= lengths[:, None]
        for i, layer in enumerate(self.layers):
            y = layer(self.pos(x) if (self.pos is not None and i == 0) else x, src_key_padding_mask=pad)
            x = x + self.gates[i] * (y - x) if self.gates is not None else y
        return self.norm(x) if self.norm is not None else x


class MoreRecurrence(nn.Module):
    """Further BiLSTM layers, gated as ``Attention(gated=True)``."""

    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList([BiLSTMs(1) for _ in range(layers)])
        self.gates = nn.ParameterList([nn.Parameter(torch.zeros(())) for _ in range(layers)])

    def forward(self, x, lengths):
        for i, layer in enumerate(self.layers):
            x = x + self.gates[i] * (layer(x, lengths) - x)
        return x


class SeqModel(nn.Module):
    def __init__(self, arm: str, n_out: int):
        super().__init__()
        self.arm = arm
        self.lstm = self.attn = None
        if arm in ("lstm", "v8_ft", "v8_attn", "v8_rnn"):
            self.lstm = BiLSTMs(2)
        if arm == "hybrid":
            self.lstm = BiLSTMs(1)
        if arm in ("tf2", "tf4"):
            self.attn = Attention(int(arm[2]))
        if arm == "hybrid":
            self.attn = Attention(2)
        if arm == "v8_attn":
            self.attn = Attention(2, gated=True)
        if arm == "v8_rnn":
            self.attn = MoreRecurrence(2)
        self.drop = nn.Dropout(0.25 if self.attn is None or arm in ("v8_attn", "v8_rnn") else 0.1)
        self.head = nn.Linear(D, n_out)
        if arm.startswith("v8"):
            ck = torch.load(CK, map_location="cpu", weights_only=False)
            sd = ck["ema"] if ck.get("ema") is not None else ck["model"]
            self.lstm.rnns.load_state_dict({k.split("rnns.", 1)[1]: v for k, v in sd.items() if k.startswith("rnns.")})
            self.head.load_state_dict({"weight": sd["head_sem.weight"], "bias": sd["head_sem.bias"]})

    def forward(self, f, lengths):
        x = f
        if self.lstm is not None:
            x = self.lstm(x, lengths)
        if self.attn is not None:
            x = self.attn(self.drop(x) if self.lstm is not None and self.arm not in ("v8_attn", "v8_rnn") else x, lengths)
        return self.head(self.drop(x).float())


def blank_spans(f, lengths, n=2, width=8):
    f = f.clone()
    for k, L in enumerate(lengths.tolist()):
        for _ in range(n):
            w = np.random.randint(1, width + 1)
            if L > w + 2:
                a = np.random.randint(0, L - w)
                f[k, a:a + w] = 0
    return f


@torch.no_grad()
def evaluate(model, name, itos, counts, device="cuda"):
    model.eval()
    pairs = []
    for batch in lab.batches(name, keys=("f",), shards_per_batch=4, device=device):
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(batch["f"], batch["lengths"])
        pairs += list(zip(lab.greedy(logits.float(), batch["lengths"]), batch["gt"]))
    return lab.score(pairs, itos, counts)


def run(args):
    device = "cuda"
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    itos, counts = lab.vocab(), lab.training_counts()
    model = SeqModel(args.arm, len(itos)).to(device)
    tag = args.tag or args.arm + ("_kd" if args.kd > 0 else "")
    out = f"{OUT}/{tag}"
    os.makedirs(out, exist_ok=True)
    n_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("head"))
    teacher = None
    if args.kd > 0:
        ck = torch.load(CK, map_location="cpu", weights_only=False)
        sd = ck["ema"] if ck.get("ema") is not None else ck["model"]
        teacher = nn.Linear(D, len(itos)).to(device)
        teacher.load_state_dict({"weight": sd["head_sem.weight"], "bias": sd["head_sem.bias"]})
        teacher.eval()
    added = args.arm in ("v8_attn", "v8_rnn")
    new = [p for n, p in model.named_parameters() if n.startswith("attn")] if added else []
    old = [p for n, p in model.named_parameters() if not (added and n.startswith("attn"))]
    groups = [{"params": old, "lr": args.lr}] + ([{"params": new, "lr": args.lr_new}] if new else [])
    opt = torch.optim.AdamW(groups, weight_decay=1e-4, betas=(0.9, 0.98))
    steps_per_epoch = len(lab.shard_files("train")) // 4 + 1
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / args.warmup if it < args.warmup else
                                              0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (it - args.warmup) / max(1, total - args.warmup)))))
    scaler = torch.amp.GradScaler("cuda")
    ctc = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    keys = ("f", "h") if teacher is not None else ("f",)
    log = {"arm": args.arm, "tag": tag, "weights_between_projection_and_output_layer": n_params, "epochs": args.epochs, "kd": args.kd,
           "lr": args.lr, "history": []}
    print(f"{tag}: {n_params / 1e6:.2f} M weights, {total} steps", flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = n = 0
        for batch in lab.batches("train", keys=keys, shards_per_batch=4, shuffle=True, seed=1000 * args.seed + ep, device=device):
            tgt, tl = lab.ctc_targets(batch["gt"], device)
            f = blank_spans(batch["f"], batch["lengths"])
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(f, batch["lengths"])
            lp = logits.float().log_softmax(-1)
            loss = ctc(lp.permute(1, 0, 2), tgt, batch["lengths"], tl)
            if teacher is not None:
                with torch.no_grad():
                    tp = teacher(batch["h"]).softmax(-1)
                valid = (torch.arange(lp.shape[1], device=device)[None] < batch["lengths"][:, None]).float()
                kd = (-(tp * lp).sum(-1) * valid).sum() / valid.sum()
                loss = loss + args.kd * kd
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.detach()); n += 1
            if os.environ.get("SMOKE") and n >= 5:
                break
        row = {"epoch": ep, "train_loss": round(tot / max(n, 1), 4), "minutes": round((time.time() - t0) / 60, 1)}
        if (ep + 1) % args.eval_every == 0 or ep == args.epochs - 1:
            row["val"] = evaluate(model, "dev" if os.environ.get("SMOKE") else "val", itos, counts)
            print(f"  epoch {ep}: loss {row['train_loss']}  val {lab.brief(row['val'])}  ({row['minutes']} min)", flush=True)
        else:
            print(f"  epoch {ep}: loss {row['train_loss']} ({row['minutes']} min)", flush=True)
        log["history"].append(row)
        json.dump(log, open(f"{out}/log.json", "w"), indent=1)
    log["final"] = {s: evaluate(model, s, itos, counts) for s in (("dev",) if os.environ.get("SMOKE") else ("val", "dev", "test", "p2c"))
                    if os.path.exists(f"{lab.FEATS}/{s}/manifest.json")}
    if added:
        log["gates"] = [round(float(g), 4) for g in model.attn.gates]
    model.eval().cpu().float()
    b = next(lab.batches("dev", keys=("f",), device="cpu", limit=40, shuffle=True, seed=1))
    with torch.no_grad():
        t1 = time.time()
        for k in range(len(b["gt"])):
            L = int(b["lengths"][k])
            model(b["f"][k:k + 1, :L], b["lengths"][k:k + 1])
        log["cpu_ms_per_staff"] = round(1000 * (time.time() - t1) / len(b["gt"]), 1)
    torch.save({"arm": args.arm, "state": model.state_dict()}, f"{out}/model.pt")
    json.dump(log, open(f"{out}/log.json", "w"), indent=1)
    for s, r in log["final"].items():
        print(f"  FINAL {s}: {lab.brief(r)}")
    print(f"  CPU {log['cpu_ms_per_staff']} ms per staff")


def report():
    rows = []
    for d in sorted(os.listdir(OUT)):
        p = f"{OUT}/{d}/log.json"
        if os.path.exists(p):
            L = json.load(open(p))
            if "final" in L:
                rows.append(L)
    for L in rows:
        f = L["final"]
        print(f"{L['tag']:14s} {L['weights_between_projection_and_output_layer'] / 1e6:4.1f} M  val SER {f['val']['SER_pct']:.3f}  "
              f"dev SER {f.get('dev', {}).get('SER_pct', float('nan')):.3f}  test SER {f.get('test', {}).get('SER_pct', float('nan')):.3f} ({f.get('test', {}).get('errors')})  "
              f"p2c errors {f.get('p2c', {}).get('errors')}  "
              f"CPU {L.get('cpu_ms_per_staff')} ms/staff  curve {[h['val']['SER_pct'] for h in L['history'] if 'val' in h]}")
    json.dump({L["tag"]: {"weights": L["weights_between_projection_and_output_layer"], "final": L["final"], "cpu_ms_per_staff": L.get("cpu_ms_per_staff"),
                          "val_SER_by_epoch": {h["epoch"]: h["val"]["SER_pct"] for h in L["history"] if "val" in h}, "kd": L["kd"], "epochs": L["epochs"],
                          "gates": L.get("gates")} for L in rows}, open(f"{OUT}/report.json", "w"), indent=1)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("arm", choices=["lstm", "tf2", "tf4", "hybrid", "v8_ft", "v8_attn", "v8_rnn"])
        ap.add_argument("--epochs", type=int, default=8)
        ap.add_argument("--kd", type=float, default=0.0)
        ap.add_argument("--lr", type=float, default=1e-3)
        ap.add_argument("--lr-new", type=float, default=5e-4)
        ap.add_argument("--warmup", type=int, default=500)
        ap.add_argument("--eval-every", type=int, default=2)
        ap.add_argument("--seed", type=int, default=0)
        ap.add_argument("--tag", default="")
        run(ap.parse_args())
