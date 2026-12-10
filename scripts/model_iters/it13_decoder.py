"""Model iteration 13: a second decoder that reads the same encoder.

    python scripts/model_iters/it13_decoder.py evidence
    python scripts/model_iters/it13_decoder.py train [--epochs 8] [--tag long]
    python scripts/model_iters/it13_decoder.py judge [--tag long] [--ctc v8p]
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab  # noqa: E402
from omr.eval.metrics import edit_distance  # noqa: E402

OUT = "output/model_iters/it13"
CK = "runs/crnn_v8/best.pt"
TAG = ""
CTC = ""


def v8_layer(device):
    ck = torch.load(f"runs/crnn_{CTC}/best.pt" if CTC else CK, map_location="cpu", weights_only=False)
    sd = ck["ema"] if ck.get("ema") is not None else ck["model"]
    lin = nn.Linear(512, sd["head_sem.weight"].shape[0]).to(device)
    lin.load_state_dict({"weight": sd["head_sem.weight"], "bias": sd["head_sem.bias"]})
    return lin.eval()


def sinus(T, d, device):
    pos = torch.arange(T, device=device, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
    return pe


class AttDecoder(nn.Module):
    def __init__(self, n_tokens: int, d=256, layers=3, heads=4, dropout=0.1):
        super().__init__()
        self.d, self.bos, self.eos, self.n = d, n_tokens, n_tokens + 1, n_tokens + 2
        self.mem = nn.Sequential(nn.Linear(512, d), nn.LayerNorm(d))
        self.emb = nn.Embedding(self.n, d)
        self.dec = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=dropout, batch_first=True, norm_first=True), layers,
                                         norm=nn.LayerNorm(d))
        self.out = nn.Linear(d, self.n)
        self.drop = nn.Dropout(dropout)

    def memory(self, h, lengths):
        m = self.mem(h)
        return m + sinus(m.shape[1], self.d, m.device)[None], torch.arange(h.shape[1], device=h.device)[None] >= lengths[:, None]

    def step_logits(self, memory, mpad, prefix):
        L = prefix.shape[1]
        x = self.drop(self.emb(prefix) * math.sqrt(self.d) + sinus(L, self.d, prefix.device)[None])
        causal = torch.triu(torch.ones(L, L, device=prefix.device, dtype=torch.bool), 1)
        y = self.dec(x, memory, tgt_mask=causal, memory_key_padding_mask=mpad)
        return self.out(y)

    def teacher_forced(self, h, lengths, gts):
        B = len(gts)
        L = max(len(g) for g in gts) + 1
        inp = torch.full((B, L), self.eos, dtype=torch.long, device=h.device)
        tgt = torch.full((B, L), -100, dtype=torch.long, device=h.device)
        for k, g in enumerate(gts):
            inp[k, 0] = self.bos
            if g:
                inp[k, 1:len(g) + 1] = torch.tensor(g, device=h.device)
                tgt[k, :len(g)] = torch.tensor(g, device=h.device)
            tgt[k, len(g)] = self.eos
        mem, mpad = self.memory(h, lengths)
        return self.step_logits(mem, mpad, inp), tgt

    @torch.no_grad()
    def greedy(self, h, lengths, max_len):
        B = h.shape[0]
        mem, mpad = self.memory(h, lengths)
        prefix = torch.full((B, 1), self.bos, dtype=torch.long, device=h.device)
        done = torch.zeros(B, dtype=torch.bool, device=h.device)
        for _ in range(max_len):
            nxt = self.step_logits(mem, mpad, prefix)[:, -1].argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, self.eos), nxt)
            prefix = torch.cat([prefix, nxt[:, None]], 1)
            done |= nxt == self.eos
            if bool(done.all()):
                break
        out = []
        for k in range(B):
            seq = prefix[k, 1:].tolist()
            out.append(seq[:seq.index(self.eos)] if self.eos in seq else seq)
        return out

    @torch.no_grad()
    def log_prob(self, h, lengths, seqs):
        logits, tgt = self.teacher_forced(h, lengths, seqs)
        lp = logits.float().log_softmax(-1)
        mask = tgt != -100
        return (lp.gather(-1, tgt.clamp(min=0)[..., None])[..., 0] * mask).sum(1)


def ctc_log_prob(logits, lengths, seqs):
    lp = logits.float().log_softmax(-1).permute(1, 0, 2)
    flat, tl = lab.ctc_targets([s if s else [1] for s in seqs], logits.device)
    nll = nn.functional.ctc_loss(lp, flat, lengths, tl, blank=0, reduction="none", zero_infinity=True)
    return -nll


def evidence():
    device = "cuda"
    lin = v8_layer(device)
    dist = {}
    n = wrong = 0
    with torch.no_grad():
        for batch in lab.batches("val", keys=("h",), shards_per_batch=4, device=device):
            for p, g in zip(lab.greedy(lin(batch["h"]), batch["lengths"]), batch["gt"]):
                e = edit_distance(p, g)
                n += 1
                if e:
                    wrong += 1
                    dist[min(e, 4)] = dist.get(min(e, 4), 0) + 1
    res = {"staves": n, "wrong_staves": wrong, "wrong_by_tokens_off": {("4+" if k == 4 else str(k)): v for k, v in sorted(dist.items())}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/evidence.json", "w"), indent=1)
    print(res)


def train(args):
    device = "cuda"
    torch.manual_seed(0); np.random.seed(0)
    itos = lab.vocab()
    model = AttDecoder(len(itos)).to(device)
    os.makedirs(OUT, exist_ok=True)
    steps_per_epoch = len(lab.shard_files("train")) // 4 + 1
    total = args.epochs * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / 500 if it < 500 else
                                              0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, (it - 500) / max(1, total - 500)))))
    scaler = torch.amp.GradScaler("cuda")
    log = {"weights": sum(p.numel() for p in model.parameters()), "epochs": args.epochs, "history": []}
    print(f"attention decoder: {log['weights'] / 1e6:.2f} M weights, {total} steps", flush=True)
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = n = 0
        for batch in lab.batches("train", keys=("h",), shards_per_batch=4, shuffle=True, seed=ep, device=device):
            h = nn.functional.dropout(batch["h"], 0.1)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, tgt = model.teacher_forced(h, batch["lengths"], batch["gt"])
            loss = nn.functional.cross_entropy(logits.float().reshape(-1, model.n), tgt.reshape(-1), ignore_index=-100, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss.detach()); n += 1
            if os.environ.get("SMOKE") and n >= 5:
                break
        row = {"epoch": ep, "train_loss": round(tot / max(n, 1), 4), "minutes": round((time.time() - t0) / 60, 1)}
        if (ep + 1) % 2 == 0 or ep == args.epochs - 1:
            model.eval()
            err = tok = 0
            for batch in lab.batches("val", keys=("h",), shards_per_batch=4, device=device, limit=8 if os.environ.get("SMOKE") else 120):
                dec = model.greedy(batch["h"], batch["lengths"], max(len(g) for g in batch["gt"]) + 12)
                err += sum(edit_distance(p, g) for p, g in zip(dec, batch["gt"])); tok += sum(len(g) for g in batch["gt"])
            row["val_SER_pct_first_1440_staves"] = round(100 * err / tok, 3)
        print(f"  {row}", flush=True)
        log["history"].append(row)
        torch.save(model.state_dict(), f"{OUT}/decoder{TAG}.pt")
        json.dump(log, open(f"{OUT}/train_log{TAG}.json", "w"), indent=1)


@torch.no_grad()
def read_set(model, lin, name, device="cuda"):
    rows = []
    for batch in lab.batches(name, keys=("h",), shards_per_batch=4, device=device):
        logits = lin(batch["h"])
        ctc = lab.greedy(logits, batch["lengths"])
        att = model.greedy(batch["h"], batch["lengths"], max(len(c) for c in ctc) + 12)
        conf = logits.softmax(-1).max(-1).values
        arg = logits.argmax(-1)
        s = {}
        for a, cand in (("ctc", ctc), ("att", att)):
            s[("ctc", a)] = ctc_log_prob(logits, batch["lengths"], cand).tolist()
            s[("att", a)] = model.log_prob(batch["h"], batch["lengths"], cand).tolist()
        for k, g in enumerate(batch["gt"]):
            L = int(batch["lengths"][k])
            nb = arg[k, :L] != 0
            rows.append({"gt": g, "ctc": ctc[k], "att": att[k], "ctc_of_ctc": s[("ctc", "ctc")][k], "att_of_ctc": s[("att", "ctc")][k],
                         "ctc_of_att": s[("ctc", "att")][k], "att_of_att": s[("att", "att")][k],
                         "min_conf": float(conf[k, :L][nb].min()) if bool(nb.any()) else 1.0})
    return rows


def combine(rows, w, b):
    out = []
    for r in rows:
        if r["ctc"] == r["att"]:
            out.append(r["ctc"]); continue
        sc = r["ctc_of_ctc"] + w * r["att_of_ctc"] + b * len(r["ctc"])
        sa = r["ctc_of_att"] + w * r["att_of_att"] + b * len(r["att"])
        out.append(r["att"] if sa > sc else r["ctc"])
    return out


def errors(preds, rows):
    return sum(edit_distance(p, r["gt"]) for p, r in zip(preds, rows))


def flag_table(rows):
    wrong = np.array([r["ctc"] != r["gt"] for r in rows])
    dis = np.array([r["ctc"] != r["att"] for r in rows])
    conf = np.array([r["min_conf"] for r in rows])
    k = int(dis.sum())
    low = np.zeros(len(rows), bool); low[np.argsort(conf)[:k]] = True
    return {"staves": len(rows), "wrong_staves": int(wrong.sum()), "flagged": k, "flagged_pct": round(100 * k / len(rows), 2),
            "wrong_caught_by_disagreement": int((dis & wrong).sum()), "wrong_caught_by_lowest_confidence_same_load": int((low & wrong).sum()),
            "caught_by_either": int(((dis | low) & wrong).sum())}


def judge():
    device = "cuda"
    itos, counts = lab.vocab(), lab.training_counts()
    model = AttDecoder(len(itos)).to(device)
    model.load_state_dict(torch.load(f"{OUT}/decoder{TAG}.pt", map_location=device))
    model.eval()
    lin = v8_layer(device)
    res = {}
    VAL = "dev" if os.environ.get("SMOKE") else "val"
    val = read_set(model, lin, VAL)
    best = None
    for w in (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0):
        for b in (0.0, 0.5, 1.0):
            e = errors(combine(val, w, b), val)
            if best is None or e < best[0]:
                best = (e, w, b)
    res["chosen_on_validation"] = {"weight": best[1], "length_bonus": best[2]}
    for name in (("dev",) if os.environ.get("SMOKE") else ("val", "dev", "test", "p2c")):
        if not os.path.exists(f"{lab.FEATS}/{name}/manifest.json"):
            continue
        rows = val if name == VAL else read_set(model, lin, name)
        comb = combine(rows, best[1], best[2])
        oracle = sum(min(edit_distance(r["ctc"], r["gt"]), edit_distance(r["att"], r["gt"])) for r in rows)
        tok = sum(len(r["gt"]) for r in rows)
        res[name] = {"tokens": tok, "errors": {"CTC (reader v8)": errors([r["ctc"] for r in rows], rows), "attention decoder alone": errors([r["att"] for r in rows], rows),
                                               "combined": errors(comb, rows), "the better of the two per staff (oracle)": oracle},
                     "staves_where_they_differ": sum(1 for r in rows if r["ctc"] != r["att"]),
                     "combined_scores": lab.score(list(zip(comb, [r["gt"] for r in rows])), itos, counts),
                     "ctc_scores": lab.score([(r["ctc"], r["gt"]) for r in rows], itos, counts),
                     "attention_scores": lab.score([(r["att"], r["gt"]) for r in rows], itos, counts),
                     "review_flag": flag_table(rows)}
        e = res[name]["errors"]
        print(f"{name}: CTC {e['CTC (reader v8)']}  attention {e['attention decoder alone']}  combined {e['combined']}  oracle {e['the better of the two per staff (oracle)']}  "
              f"of {tok} tokens; flag {res[name]['review_flag']}", flush=True)
        json.dump(res, open(f"{OUT}/judge{TAG}{'_' + CTC if CTC else ''}.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["evidence", "train", "judge"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tag", default="", help="a second run kept beside the first, e.g. long")
    ap.add_argument("--ctc", default="", help="judge only: the CTC layer of runs/crnn_<name> in place of v8's (same encoder), e.g. v8p")
    a = ap.parse_args()
    TAG = ("_" + a.tag) if a.tag else ""
    CTC = a.ctc
    {"evidence": evidence, "judge": judge}[a.cmd]() if a.cmd != "train" else train(a)
