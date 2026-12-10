"""Posterior averaging over recognizers and over vertically shifted copies of each staff (test-time augmentation).

    python scripts/eval_ensemble_tta.py --split val --out output/ensemble/val.json \
        --models v2=runs/crnn_v2/best.pt,v3=runs/crnn_v3/best.pt,v4=runs/crnn_v4/best.pt \
        --configs "v4=v4@0;v4_tta4=v4@-4,0,4;v3v4=v3+v4@0"
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.data.primus import BucketBatchSampler, StaffDataset, collate_staffs, load_index, load_split  # noqa: E402
from omr.eval.metrics import evaluate_sequences, per_category_errors, staff_level_summary  # noqa: E402
from omr.inference.postprocess import load_tie_params, rescore_ties  # noqa: E402
from omr.train.train_recognizer import load_model  # noqa: E402

CATS = ("note", "gracenote", "barline", "tie", "timeSignature", "clef", "keySignature", "rest", "multirest")


def shift_rows(x: torch.Tensor, s: int) -> torch.Tensor:
    if s == 0:
        return x
    out = torch.zeros_like(x)
    if s > 0:
        out[:, :, s:, :] = x[:, :, :-s, :]
    else:
        out[:, :, :s, :] = x[:, :, -s:, :]
    return out


def greedy_with_conf(probs: torch.Tensor, lengths: torch.Tensor, tie_id: int, blank: int = 0):
    pmax, best = probs.max(-1)
    tie_col = probs[..., tie_id]
    best, pmax, tie_col, lengths = best.cpu(), pmax.cpu(), tie_col.cpu(), lengths.cpu()
    res = []
    for b in range(best.shape[0]):
        L = int(lengths[b])
        seq = best[b, :L].tolist()
        pm = pmax[b, :L].tolist()
        toks, confs, frames = [], [], []
        prev = blank
        for t_idx, t in enumerate(seq):
            if t != blank and t != prev:
                toks.append(t); confs.append(pm[t_idx]); frames.append(t_idx)
            elif t != blank and t == prev and toks:
                confs[-1] = max(confs[-1], pm[t_idx])
            prev = t
        col = tie_col[b]
        bounds = [-1] + frames + [L]
        gaps = [float(col[a + 1: c].max()) if c > a + 1 else 0.0 for a, c in zip(bounds[:-1], bounds[1:])]
        res.append((toks, confs, frames, gaps))
    return res


def parse_configs(spec: str):
    out = {}
    for part in [p for p in spec.split(";") if p.strip()]:
        name, rhs = part.split("=", 1)
        models, shifts = rhs.split("@")
        out[name.strip()] = ([m for m in models.split("+") if m], [int(s) for s in shifts.split(",") if s.strip()])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="key=checkpoint,... (all must share a vocabulary and input height)")
    ap.add_argument("--configs", required=True, help="name=key+key@shift,shift;...")
    ap.add_argument("--split", default="val")
    ap.add_argument("--index", default="data/primus_index.json")
    ap.add_argument("--split-file", default="data/primus_split.json")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--tie-rescoring", default="assets/recognizer/tie_rescoring_v4.json")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dump", default="", help="write per-staff predictions and confidences of every configuration")
    args = ap.parse_args()
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = dict(kv.split("=", 1) for kv in args.models.split(","))
    configs = parse_configs(args.configs)
    models, vocab = {}, None
    for k, p in paths.items():
        m, sv, _, _ = load_model(p, device, use_ema=True)
        m.eval()
        for mod in m.modules():
            if isinstance(mod, torch.nn.LSTM):
                mod.flatten_parameters()
        if vocab is None:
            vocab = sv
        assert list(sv.itos) == list(vocab.itos), f"{p}: vocabulary differs"
        models[k] = m
    height = next(iter(models.values())).height
    assert all(m.height == height for m in models.values())
    views = sorted({(k, s) for ks, ss in configs.values() for k in ks for s in ss})
    entries = load_index(args.index)
    if args.split != "all":
        ids = set(load_split(args.split_file)[args.split])
        entries = [e for e in entries if e["id"] in ids]
    entries = [e for e in entries if all(t in vocab for t in e["semantic"])]
    if args.limit:
        entries = entries[: args.limit]
    ds = StaffDataset(entries, args.data_root, vocab, None, height=height)
    widths = [ds.est_width(i) for i in range(len(ds))]
    loader = DataLoader(ds, batch_sampler=BucketBatchSampler(widths, args.bs, shuffle=False), num_workers=0,
                        collate_fn=collate_staffs)
    tie_id = vocab.stoi["tie"]
    tie_params = load_tie_params(args.tie_rescoring or None)
    preds = {c: [] for c in configs}
    dumps = {c: [] for c in configs}
    gts, ids_out = [], []
    t0 = time.time()
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            x = batch["images"].to(device, non_blocking=True)
            w = batch["widths"].to(device)
            probs, lengths = {}, None
            for k, s in views:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                    lg, _, ln = models[k](shift_rows(x, s), w)
                probs[(k, s)] = lg.float().softmax(-1)
                lengths = ln
            offs = 0
            batch_gts = []
            for L in batch["sem_lens"].tolist():
                batch_gts.append(vocab.decode(batch["sem"][offs: offs + L].tolist()))
                offs += L
            gts += batch_gts
            ids_out += list(batch["ids"])
            decoded = {}
            for c, (ks, ss) in configs.items():
                if c.startswith("pick"):
                    # averaging CTC posteriors of different readers misplaces spikes; picking keeps each alignment
                    per = []
                    for k in ks:
                        if (k, ss[0]) not in decoded:
                            decoded[(k, ss[0])] = greedy_with_conf(probs[(k, ss[0])], lengths, tie_id)
                        per.append(decoded[(k, ss[0])])
                    import math
                    outs = []
                    for i in range(len(per[0])):
                        score = lambda r: sum(math.log(max(v, 1e-6)) for v in r[1]) / max(1, len(r[1]))
                        outs.append(max((d[i] for d in per), key=score))
                else:
                    p = sum(probs[(k, s)] for k in ks for s in ss) / (len(ks) * len(ss))
                    outs = greedy_with_conf(p, lengths, tie_id)
                for i, (toks, conf, _, gaps) in enumerate(outs):
                    toks = vocab.decode(toks)
                    pred = rescore_ties(toks, conf, gaps, **tie_params) if tie_params else toks
                    preds[c].append(pred)
                    if args.dump:
                        dumps[c].append({"id": batch["ids"][i], "pred": pred, "conf": [round(v, 4) for v in conf]})
            del probs
            if bi % 100 == 0:
                print(f"batch {bi} staves {len(gts)} {time.time() - t0:.0f}s", flush=True)
    el = time.time() - t0
    res = {"split": args.split, "n": len(gts), "seconds": round(el, 1), "models": paths, "tie_rescoring": args.tie_rescoring,
           "configs": {}}
    for c, (ks, ss) in configs.items():
        met = evaluate_sequences(preds[c], gts)
        cats = per_category_errors(preds[c], gts)
        staff = staff_level_summary(preds[c], gts)
        strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
        met2 = evaluate_sequences([strip(q) for q in preds[c]], [strip(g) for g in gts])
        row = {"models": ks, "shifts": ss, "SER": met["SER"], "SeqER": met["SeqER"], "NLA": met["NLA"], "PA": met["PA"], "RA": met["RA"],
               "SER_final_barline_set_aside": met2["SER"], "SeqER_final_barline_set_aside": met2["SeqER"],
               "errors": {k: (cats[k]["sub"] + cats[k]["del"] + cats[k]["ins"]) if k in cats else 0 for k in CATS},
               "categories": cats, "staff_exact": staff["frac_exact"], "staff_audible": staff["frac_audible"], "staff_level": staff}
        res["configs"][c] = row
        print(c, json.dumps({k: row[k] for k in ("SER", "SER_final_barline_set_aside", "NLA", "staff_audible", "errors")}))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=1)
    if args.dump:
        json.dump({"split": args.split, "ids": ids_out, "gts": gts, "configs": dumps}, open(args.dump, "w"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
