"""Train the CRNN-CTC staff recognizer on PRIMUS (optionally + Camera-PrIMuS).

    python -m omr.train.train_recognizer --out runs/crnn_v1 --epochs 30 --bs 24 --aug 0.3
"""
from __future__ import annotations

import argparse
import copy
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "2")
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from omr.data.augment import PhotoAugment
from omr.data.primus import (BucketBatchSampler, StaffDataset, collate_staffs, load_index, load_split, worker_init)
from omr.data.vocab import Vocab
from omr.eval.metrics import evaluate_sequences
from omr.models.crnn import CRNN, ctc_greedy_decode


class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)
        for m in self.shadow.modules():
            if isinstance(m, nn.LSTM):
                m.flatten_parameters()

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1 - self.decay)
            else:
                v.copy_(msd[k])


def transfer_heads(sd: Dict, model: CRNN, old_sem: Vocab, new_sem: Vocab, old_agn: Optional[Vocab], new_agn: Optional[Vocab],
                   chord_rows_from_notes: bool = False) -> Dict:
    sd = dict(sd)
    msd = model.state_dict()

    def remap(prefix: str, old_v: Vocab, new_v: Vocab):
        for suffix in ("weight", "bias"):
            k = f"{prefix}.{suffix}"
            if k not in sd or k not in msd:
                continue
            old_w, new_w = sd[k], msd[k].clone()
            if old_w.shape == new_w.shape and old_v.itos == new_v.itos:
                continue
            # new rows must start improbable: a default row (logit ~ 0) would outscore every real token
            if suffix == "weight":
                new_w.zero_()
            else:
                new_w.fill_(float(old_w.min()) - 20.0)
            n = 0
            for i, tok in enumerate(new_v.itos):
                j = old_v.stoi.get(tok)
                if j is not None and j < old_w.shape[0]:
                    new_w[i] = old_w[j]
                    n += 1
            sd[k] = new_w
            print(f"  {k}: transferred {n}/{len(new_v.itos)} rows (new rows start at logit {float(old_w.min()) - 20.0:.1f})"
                  if suffix == "bias" else f"  {k}: transferred {n}/{len(new_v.itos)} rows")

    remap("head_sem", old_sem, new_sem)
    if chord_rows_from_notes and "head_sem.weight" in sd and "head_sem.bias" in sd:
        w, b = sd["head_sem.weight"], sd["head_sem.bias"]
        n = 0
        for i, tok in enumerate(new_sem.itos):
            if not tok.startswith("chord-") or tok in old_sem.stoi:
                continue
            pitch = tok[len("chord-"):]
            rows = [j for t, j in new_sem.stoi.items() if t.startswith(f"note-{pitch}_") and t in old_sem.stoi]
            if not rows:
                continue
            w[i] = w[rows].mean(dim=0)
            b[i] = b[rows].mean() - 3.0
            n += 1
        print(f"  head_sem: {n} chord rows started from their pitch's note rows (bias 3 nats below)")
    if old_agn is not None and new_agn is not None:
        remap("head_agn", old_agn, new_agn)
    else:
        for k in list(sd.keys()):
            if k.startswith("head_agn") and (new_agn is None or k not in msd or sd[k].shape != msd[k].shape):
                sd.pop(k)
    return sd


def save_checkpoint(path: str, model: CRNN, ema: Optional[EMA], sem_vocab: Vocab, agn_vocab: Optional[Vocab],
                    epoch: int, metrics: Dict, args: Dict, optimizer=None, scheduler=None):
    ckpt = {
        "model": model.state_dict(),
        "ema": ema.shadow.state_dict() if ema is not None else None,
        "config": model.config(),
        "sem_vocab": sem_vocab.itos[1:],
        "agn_vocab": agn_vocab.itos[1:] if agn_vocab is not None else None,
        "epoch": epoch,
        "metrics": metrics,
        "args": args,
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    torch.save(ckpt, path)


def load_model(path: str, device: str = "cpu", use_ema: bool = True):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = CRNN(**ckpt["config"]).to(device)
    sd = ckpt["ema"] if (use_ema and ckpt.get("ema") is not None) else ckpt["model"]
    model.load_state_dict(sd)
    model.eval()
    sem_vocab = Vocab(ckpt["sem_vocab"])
    agn_vocab = Vocab(ckpt["agn_vocab"]) if ckpt.get("agn_vocab") else None
    return model, sem_vocab, agn_vocab, ckpt


def _forward_decode(model: CRNN, x: torch.Tensor, widths: torch.Tensor, device: str):
    try:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            sem_logits, _, lengths = model(x, widths)
        return ctc_greedy_decode(sem_logits.float(), lengths)
    except torch.OutOfMemoryError:
        if x.shape[0] == 1:
            raise
        torch.cuda.empty_cache()
        h = x.shape[0] // 2
        return _forward_decode(model, x[:h], widths[:h], device) + _forward_decode(model, x[h:], widths[h:], device)


@torch.no_grad()
def evaluate(model: CRNN, loader: DataLoader, sem_vocab: Vocab, device: str, max_batches: Optional[int] = None,
             return_preds: bool = False):
    model.eval()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    preds: List[List[str]] = []
    gts: List[List[str]] = []
    ids: List[str] = []
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x = batch["images"].to(device, non_blocking=True)
        widths = batch["widths"].to(device)
        dec = _forward_decode(model, x, widths, device)
        offs = 0
        for i, L in enumerate(batch["sem_lens"].tolist()):
            gt = batch["sem"][offs: offs + L].tolist()
            offs += L
            gts.append(sem_vocab.decode(gt))
            preds.append(sem_vocab.decode(dec[i]))
            ids.append(batch["ids"][i])
    metrics = evaluate_sequences(preds, gts)
    if return_preds:
        return metrics, preds, gts, ids
    return metrics


def build_loaders(args, sem_vocab: Vocab, agn_vocab: Optional[Vocab]):
    entries = load_index(args.index)
    split = load_split(args.split)
    by_id = {e["id"]: e for e in entries}
    train_entries = [by_id[i] for i in split["train"] if i in by_id]
    val_entries = [by_id[i] for i in split["val"] if i in by_id]

    extra_train = []
    for extra_index in args.extra_index:
        ex = load_index(extra_index)
        # train-split ids only: Camera-PrIMuS shares ids with PRIMUS
        train_ids = set(split["train"])
        ex = [e for e in ex if e["id"] in train_ids and all(t in sem_vocab for t in e["semantic"])
              and (agn_vocab is None or all(t in agn_vocab for t in e["agnostic"]))]
        if args.extra_frac < 1.0:
            rng = random.Random(args.seed)
            rng.shuffle(ex)
            ex = ex[: int(len(ex) * args.extra_frac)]
        extra_train.extend(ex)
        print(f"  extra train data from {extra_index}: {len(ex)} samples")
    for extra_index in args.extra_all:
        ex = load_index(extra_index)
        ex = [e for e in ex if all(t in sem_vocab for t in e["semantic"])]
        for e in ex:
            e["agnostic"] = []
        extra_train.extend(ex)
        print(f"  extra (all) train data from {extra_index}: {len(ex)} samples")
    train_entries = train_entries + extra_train

    if args.limit_train:
        train_entries = train_entries[: args.limit_train]
    if args.limit_val:
        val_entries = val_entries[: args.limit_val]

    aug = PhotoAugment(args.aug, geometry=not args.no_geom_aug, xsqueeze=args.xsqueeze) if args.aug > 0 else None
    train_ds = StaffDataset(train_entries, args.data_root, sem_vocab, agn_vocab, height=args.height,
                            max_width=args.max_width, augment=aug)
    val_ds = StaffDataset(val_entries, args.data_root, sem_vocab, agn_vocab, height=args.height,
                          max_width=args.max_width, augment=None)
    train_widths = [train_ds.est_width(i) for i in range(len(train_ds))]
    val_widths = [val_ds.est_width(i) for i in range(len(val_ds))]
    train_sampler = BucketBatchSampler(train_widths, args.bs, shuffle=True, seed=args.seed, drop_last=True)
    val_sampler = BucketBatchSampler(val_widths, args.bs, shuffle=False)
    kw = dict(num_workers=args.workers, pin_memory=True, collate_fn=collate_staffs, worker_init_fn=worker_init,
              persistent_workers=args.workers > 0, prefetch_factor=2 if args.workers > 0 else None)
    train_loader = DataLoader(train_ds, batch_sampler=train_sampler, **kw)
    # validation: few, non-persistent workers (each spawned worker costs ~1 GB of RAM on Windows)
    vw = min(2, args.workers)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, num_workers=vw, pin_memory=True, collate_fn=collate_staffs,
                            worker_init_fn=worker_init, persistent_workers=False, prefetch_factor=2 if vw > 0 else None)
    return train_loader, val_loader, train_sampler, len(train_entries), len(val_entries)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data")
    p.add_argument("--index", default="data/primus_index.json")
    p.add_argument("--extra-index", action="append", default=[], help="additional index files (train split only)")
    p.add_argument("--split", default="data/primus_split.json")
    p.add_argument("--vocab-dir", default="data/vocab")
    p.add_argument("--sem-vocab", default="semantic.json", help="semantic vocab file inside --vocab-dir")
    p.add_argument("--extra-all", action="append", default=[], help="index files used entirely for training (synthetic data)")
    p.add_argument("--extra-frac", type=float, default=1.0, help="fraction of each --extra-index (camera) to use per run")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--bs", type=int, default=24)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500, help="warm-up iterations")
    p.add_argument("--height", type=int, default=128)
    p.add_argument("--max-width", type=int, default=2400)
    p.add_argument("--channels", default="32,64,128,256")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--rnn-hidden", type=int, default=256)
    p.add_argument("--rnn-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--agn-weight", type=float, default=0.3, help="weight of the auxiliary agnostic CTC loss (0 disables)")
    p.add_argument("--aug", type=float, default=0.3, help="PhotoAugment strength for training")
    p.add_argument("--xsqueeze", type=float, default=0.0,
                   help="D49: chance per training staff of a horizontal squeeze by 0.55-1.1 (0 = off)")
    p.add_argument("--no-geom-aug", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--resume", default="")
    p.add_argument("--init", default="", help="initialise weights from a checkpoint (fine-tuning)")
    p.add_argument("--chord-rows-from-notes", action="store_true",
                   help="D53: new chord-<pitch> rows start from their pitch's note rows (see transfer_heads)")
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=1000, help="also save last.pt every N iterations (0 = off)")
    p.add_argument("--save-epochs", action="store_true",
                   help="also keep epoch_<k>.pt (the EMA weights after each validated epoch) - D37 chooses the epoch on a "
                        "second development set that the trainer does not see (chord recall on C1-synth seed 72)")
    p.add_argument("--device", default="", help="force 'cpu' or 'cuda' (default: cuda if available)")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False  # variable widths: autotuning per shape is far too slow
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sem_vocab = Vocab.load(os.path.join(args.vocab_dir, args.sem_vocab))
    agn_vocab = Vocab.load(os.path.join(args.vocab_dir, "agnostic.json")) if args.agn_weight > 0 else None
    print(f"vocab: semantic={len(sem_vocab)} agnostic={len(agn_vocab) if agn_vocab else 0}")

    train_loader, val_loader, train_sampler, n_train, n_val = build_loaders(args, sem_vocab, agn_vocab)
    print(f"train={n_train} val={n_val} batches/epoch={len(train_loader)} device={device}")

    channels = [int(c) for c in args.channels.split(",")]
    model = CRNN(len(sem_vocab), len(agn_vocab) if agn_vocab else 0, height=args.height, channels=channels,
                 d_model=args.d_model, rnn_hidden=args.rnn_hidden, rnn_layers=args.rnn_layers,
                 dropout=args.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params/1e6:.2f}M")

    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        sd = ck["ema"] if ck.get("ema") is not None else ck["model"]
        sd = transfer_heads(sd, model, Vocab(ck["sem_vocab"]), sem_vocab,
                            Vocab(ck["agn_vocab"]) if ck.get("agn_vocab") else None, agn_vocab,
                            chord_rows_from_notes=args.chord_rows_from_notes)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"init from {args.init}: missing={len(missing)} unexpected={len(unexpected)}")

    ctc = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    total_iters = args.epochs * len(train_loader)

    def lr_lambda(it):
        if it < args.warmup:
            return (it + 1) / args.warmup
        prog = (it - args.warmup) / max(1, total_iters - args.warmup)
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(args.amp) and device == "cuda")
    ema = EMA(model, args.ema) if args.ema > 0 else None

    start_epoch, best_ser, history = 0, float("inf"), []
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if ema is not None and ck.get("ema") is not None:
            ema.shadow.load_state_dict(ck["ema"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        if "scheduler" in ck:
            sched.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_ser = ck.get("metrics", {}).get("best_ser", float("inf"))
        hist_path = out / "log.json"
        if hist_path.exists():
            history = json.load(open(hist_path))
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    log_csv = out / "log.csv"
    if not log_csv.exists():
        with open(log_csv, "w", newline="") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "val_SER", "val_SeqER", "val_PA", "val_RA", "val_NLA", "lr", "time_s"])
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)

    it = start_epoch * len(train_loader)
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_sampler.set_epoch(epoch)
        t0 = time.time()
        tot_loss, tot_n = 0.0, 0
        for bi, batch in enumerate(train_loader):
            x = batch["images"].to(device, non_blocking=True)
            widths = batch["widths"].to(device)
            sem = batch["sem"].to(device)
            sem_lens = batch["sem_lens"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                sem_logits, agn_logits, lengths = model(x, widths)
            lp = sem_logits.float().log_softmax(-1).permute(1, 0, 2)  # T,B,V
            loss = ctc(lp, sem, lengths, sem_lens)
            if agn_logits is not None and args.agn_weight > 0 and batch["agn_lens"].sum() > 0:
                agn = batch["agn"].to(device)
                agn_lens = batch["agn_lens"].to(device)
                lpa = agn_logits.float().log_softmax(-1).permute(1, 0, 2)
                loss = loss + args.agn_weight * ctc(lpa, agn, lengths, agn_lens)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            if ema is not None:
                ema.update(model)
            it += 1
            tot_loss += float(loss.detach()) * x.shape[0]
            tot_n += x.shape[0]
            if args.save_every and it % args.save_every == 0:
                save_checkpoint(str(out / "last.pt"), model, ema, sem_vocab, agn_vocab, epoch - 1,
                                {"best_ser": best_ser, "iter": it}, vars(args), opt, sched)
            if (bi + 1) % args.log_every == 0:
                el = time.time() - t0
                print(f"  ep {epoch} [{bi+1}/{len(train_loader)}] loss={tot_loss/tot_n:.4f} gn={float(gn):.2f} "
                      f"lr={sched.get_last_lr()[0]:.2e} {el/(bi+1)*1000:.0f}ms/it", flush=True)
        train_loss = tot_loss / max(1, tot_n)
        el = time.time() - t0
        # checkpoint before validation so an evaluation failure never loses the epoch
        save_checkpoint(str(out / "last.pt"), model, ema, sem_vocab, agn_vocab, epoch,
                        {"best_ser": best_ser}, vars(args), opt, sched)
        del x, sem_logits, agn_logits, lp, loss
        if device == "cuda":
            torch.cuda.empty_cache()

        metrics = {}
        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            eval_model = ema.shadow if ema is not None else model
            metrics = evaluate(eval_model, val_loader, sem_vocab, device)
            print(f"EPOCH {epoch} train_loss={train_loss:.4f} val SER={metrics['SER']*100:.3f}% "
                  f"SeqER={metrics['SeqER']*100:.2f}% PA={metrics['PA']*100:.2f}% RA={metrics['RA']*100:.2f}% "
                  f"NLA={metrics['NLA']*100:.2f}%  ({el:.0f}s)", flush=True)
            if metrics["SER"] < best_ser:
                best_ser = metrics["SER"]
                save_checkpoint(str(out / "best.pt"), model, ema, sem_vocab, agn_vocab, epoch,
                                {**metrics, "best_ser": best_ser}, vars(args))
                print(f"  saved best.pt (SER {best_ser*100:.3f}%)")
            if args.save_epochs:
                save_checkpoint(str(out / f"epoch_{epoch}.pt"), model, ema, sem_vocab, agn_vocab, epoch,
                                {**metrics, "best_ser": best_ser}, vars(args))
                print(f"  saved epoch_{epoch}.pt (SER {metrics['SER']*100:.3f}%)")
        else:
            print(f"EPOCH {epoch} train_loss={train_loss:.4f} ({el:.0f}s)", flush=True)

        history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in metrics.items()},
                        "lr": sched.get_last_lr()[0], "time_s": el})
        json.dump(history, open(out / "log.json", "w"), indent=1)
        with open(log_csv, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{train_loss:.5f}", metrics.get("SER", ""), metrics.get("SeqER", ""),
                                    metrics.get("PA", ""), metrics.get("RA", ""), metrics.get("NLA", ""),
                                    f"{sched.get_last_lr()[0]:.3e}", f"{el:.0f}"])
        save_checkpoint(str(out / "last.pt"), model, ema, sem_vocab, agn_vocab, epoch,
                        {**metrics, "best_ser": best_ser}, vars(args), opt, sched)
    print(f"done. best val SER = {best_ser*100:.3f}%")


if __name__ == "__main__":
    main()
