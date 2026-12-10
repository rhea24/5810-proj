"""Evaluate a recognizer checkpoint on an index/split (PRIMUS clean, Camera-PrIMuS, synthetic).

    python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/primus_index.json --split test
    python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/camera_primus_index.json --split test --normalize
    python -m omr.eval.evaluate_recognizer --ckpt runs/crnn_v1/best.pt --index data/synth_incipits/index.json --split all
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import List

import numpy as np
import torch
from torch.utils.data import DataLoader

from omr.data.primus import BucketBatchSampler, StaffDataset, collate_staffs, load_index, load_split, worker_init
from omr.data.augment import PhotoAugment
from omr.eval.metrics import evaluate_sequences, per_category_errors, edit_distance, staff_level_summary
from omr.inference.recognize import normalize_background
from omr.models.crnn import ctc_greedy_decode, ctc_greedy_decode_with_conf, ctc_beam_search
from omr.models.ngram import TokenNGram
from omr.train.train_recognizer import load_model


class _Normalize:
    def __init__(self, normalize: bool, aug: float):
        self.normalize = normalize
        self.aug = PhotoAugment(aug) if aug > 0 else None

    def __call__(self, img):
        if self.aug is not None:
            img = self.aug(img)
        if self.normalize:
            img = normalize_background(img)
        return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--index", default="data/primus_index.json")
    ap.add_argument("--split-file", default="data/primus_split.json")
    ap.add_argument("--split", default="test", help="train|val|test|all")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--normalize", action="store_true", help="apply photo background normalisation before recognition")
    ap.add_argument("--aug", type=float, default=0.0, help="apply PhotoAugment of this strength (robustness test)")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--beam", type=int, default=0, help="CTC beam width (0 = greedy)")
    ap.add_argument("--lm", default="", help="token n-gram LM json for shallow fusion")
    ap.add_argument("--lm-weight", type=float, default=0.1)
    ap.add_argument("--len-bonus", type=float, default=0.1)
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="", help="cuda|cpu (default: cuda if available)")
    ap.add_argument("--ignore-tokens", default="",
                    help="comma-separated tokens dropped from both prediction and ground truth before scoring "
                         "(e.g. keySignature-CM: PRIMUS and the current generator do not write an initial C major)")
    ap.add_argument("--dump-preds", default="",
                    help="also write every (id, prediction, ground truth) to this JSON, so that decoding / post-processing "
                         "changes can be scored offline on exactly the same staves")
    ap.add_argument("--tie-rescoring", default="",
                    help="JSON thresholds of the context-dependent tie rule (D18); applied after greedy decoding")
    ap.add_argument("--dump-tie-scores", default="",
                    help="greedy decoding only: also write, per staff, each token's confidence and the highest 'tie' "
                         "probability in every gap between emitted tokens (for tuning tie rescoring offline)")
    args = ap.parse_args(argv)

    import random
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ignore = {t for t in args.ignore_tokens.split(",") if t}
    model, sem_vocab, agn_vocab, ckpt = load_model(args.ckpt, device, use_ema=not args.no_ema)
    for m in model.modules():
        if isinstance(m, torch.nn.LSTM):
            m.flatten_parameters()
    lm = TokenNGram.load(args.lm) if (args.lm and os.path.exists(args.lm)) else None
    entries = load_index(args.index)
    if args.split != "all":
        split = load_split(args.split_file)
        ids = set(split[args.split])
        entries = [e for e in entries if e["id"] in ids]
    entries = [e for e in entries if all(t in sem_vocab for t in e["semantic"])]
    if args.limit:
        entries = entries[: args.limit]
    hook = _Normalize(args.normalize, args.aug) if (args.normalize or args.aug > 0) else None
    ds = StaffDataset(entries, args.data_root, sem_vocab, None, height=model.height,
                      max_width=int(ckpt.get("args", {}).get("max_width", 2400)), augment=hook)
    widths = [ds.est_width(i) for i in range(len(ds))]
    loader = DataLoader(ds, batch_sampler=BucketBatchSampler(widths, args.bs, shuffle=False), num_workers=args.workers,
                        collate_fn=collate_staffs, worker_init_fn=worker_init, pin_memory=(device == "cuda"))
    preds: List[List[str]] = []
    gts: List[List[str]] = []
    ids_out: List[str] = []
    tie_id = sem_vocab.stoi.get("tie")
    tie_rows: List[dict] = []
    from omr.inference.postprocess import load_tie_params, rescore_ties
    tie_params = load_tie_params(args.tie_rescoring or None)
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            x = batch["images"].to(device, non_blocking=True)
            w = batch["widths"].to(device)
            try:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                    logits, _, lengths = model(x, w)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                halves = []
                for xs_, ws_ in ((x[: len(x) // 2], w[: len(w) // 2]), (x[len(x) // 2:], w[len(w) // 2:])):
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                        lg, _, ln = model(xs_, ws_)
                    halves.append((lg, ln))
                T = max(h[0].shape[1] for h in halves)
                logits = torch.cat([torch.nn.functional.pad(h[0], (0, 0, 0, T - h[0].shape[1])) for h in halves])
                lengths = torch.cat([h[1] for h in halves])
            if args.beam > 0:
                lps = logits.float().log_softmax(-1)
                dec = [ctc_beam_search(lps[i], int(lengths[i]), beam=args.beam, lm=lm, lm_weight=args.lm_weight,
                                       len_bonus=args.len_bonus) for i in range(lps.shape[0])]
            else:
                dec = ctc_greedy_decode(logits.float(), lengths)
            scores = None
            if (args.dump_tie_scores or tie_params) and tie_id is not None and args.beam == 0:
                dec4 = ctc_greedy_decode_with_conf(logits.float(), lengths, gap_token=tie_id)
                scores = [{"conf": [round(c, 4) for c in d[1]], "tie_gap": [round(g, 4) for g in d[3]]} for d in dec4]
            offs = 0
            for i, L in enumerate(batch["sem_lens"].tolist()):
                gts.append(sem_vocab.decode(batch["sem"][offs: offs + L].tolist()))
                offs += L
                pred = sem_vocab.decode(dec[i])
                if scores is not None and args.dump_tie_scores:
                    tie_rows.append({"id": batch["ids"][i], "pred": pred, "gt": gts[-1], **scores[i]})
                if scores is not None and tie_params:
                    pred = rescore_ties(pred, scores[i]["conf"], scores[i]["tie_gap"], **tie_params)
                preds.append(pred)
                ids_out.append(batch["ids"][i])
    el = time.time() - t0
    if ignore:
        preds = [[t for t in p if t not in ignore] for p in preds]
        gts = [[t for t in g if t not in ignore] for g in gts]
    metrics = evaluate_sequences(preds, gts)
    cats = per_category_errors(preds, gts)
    staff = staff_level_summary(preds, gts)
    worst = sorted(((edit_distance(p, g) / max(len(g), 1), i) for i, (p, g) in enumerate(zip(preds, gts))), reverse=True)[:25]
    print(f"{args.index} [{args.split}] n={len(gts)} normalize={args.normalize} aug={args.aug} beam={args.beam} lm={'yes' if lm else 'no'}  ({el:.0f}s, {len(gts)/el:.1f} seq/s)")
    print(f"  SER={metrics['SER']*100:.3f}%  SeqER={metrics['SeqER']*100:.2f}%  PA={metrics['PA']*100:.2f}%  "
          f"RA={metrics['RA']*100:.2f}%  NLA={metrics['NLA']*100:.2f}%")
    print(f"  staves exact={staff['frac_exact']*100:.2f}%  with an audible (pitch/rhythm) error={staff['frac_audible']*100:.2f}%  "
          f"tie only={staff['frac_tie_only']*100:.2f}%  notation only={staff['frac_notation_only']*100:.2f}%")
    for c, d in sorted(cats.items(), key=lambda kv: -(kv[1]["sub"] + kv[1]["del"] + kv[1]["ins"])):
        err = d["sub"] + d["del"] + d["ins"]
        print(f"    {c:14s} total={d['total']:7d} sub={d['sub']:5d} del={d['del']:5d} ins={d['ins']:5d}  err/total={err/max(d['total'],1)*100:.2f}%")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"args": vars(args), "metrics": metrics, "categories": cats, "staff_level": staff, "n": len(gts), "seconds": el,
                   "worst": [{"id": ids_out[i], "ser": s, "pred": preds[i], "gt": gts[i]} for s, i in worst]},
                  open(args.out, "w"), indent=1)
        print("wrote", args.out)
    if args.dump_tie_scores and tie_rows:
        os.makedirs(os.path.dirname(args.dump_tie_scores) or ".", exist_ok=True)
        json.dump({"ckpt": args.ckpt, "index": args.index, "split": args.split, "ignore": sorted(ignore), "n": len(tie_rows),
                   "items": tie_rows}, open(args.dump_tie_scores, "w"))
        print("wrote", args.dump_tie_scores)
    if args.dump_preds:
        os.makedirs(os.path.dirname(args.dump_preds) or ".", exist_ok=True)
        json.dump({"ckpt": args.ckpt, "index": args.index, "split": args.split, "n": len(gts),
                   "items": [{"id": i, "pred": p, "gt": g} for i, p, g in zip(ids_out, preds, gts)]},
                  open(args.dump_preds, "w"))
        print("wrote", args.dump_preds)


if __name__ == "__main__":
    main()
