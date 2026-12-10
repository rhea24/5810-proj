"""Turn a trained reader into a starting point for a taller input height."""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def convert(sd: dict, channels: int, old_rows: int, new_rows: int) -> dict:
    sd = dict(sd)
    w = sd["proj.0.weight"]  # [d_model, C*old_rows]
    d = w.shape[0]
    w3 = w.reshape(d, channels, old_rows)
    w_new = F.interpolate(w3, size=new_rows, mode="linear", align_corners=True) * (old_rows / new_rows)
    sd["proj.0.weight"] = w_new.reshape(d, channels * new_rows).contiguous()
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/crnn_v4/best.pt")
    ap.add_argument("--height", type=int, default=192)
    ap.add_argument("--out", default="runs/crnn_v4/init_h192.pt")
    args = ap.parse_args()
    assert args.height % 16 == 0
    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    old_rows, new_rows, ch = cfg["height"] // 16, args.height // 16, cfg["channels"][-1]
    ck["model"] = convert(ck["model"], ch, old_rows, new_rows)
    if ck.get("ema") is not None:
        ck["ema"] = convert(ck["ema"], ch, old_rows, new_rows)
    cfg["height"] = args.height
    ck["config"] = cfg
    ck.setdefault("args", {})
    ck["args"] = {**ck["args"], "height": args.height, "upsized_from": args.src}
    for k in ("optimizer", "scheduler"):
        ck.pop(k, None)
    torch.save(ck, args.out)
    print(f"{args.src}: height {old_rows * 16} -> {args.height} (feature rows {old_rows} -> {new_rows}); wrote {args.out}")


if __name__ == "__main__":
    main()
