"""Train the expressive-marking detector (YOLO, ultralytics) on DeepScoresV2 tiles + synthetic pages.

    python -m omr.train.train_detector --data data/yolo_dyn/dyn.yaml --name yolo_dyn_v1 --epochs 40
"""
from __future__ import annotations

import argparse
import os


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo_dyn/dyn.yaml")
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--name", default="yolo_dyn_v1")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr0", type=float, default=2e-3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "2")
    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        device=0, project="runs", name=args.name, exist_ok=True, resume=args.resume, fraction=args.fraction,
        optimizer="AdamW", lr0=args.lr0, lrf=0.05, cos_lr=True, warmup_epochs=2, weight_decay=5e-4,
        fliplr=0.0, flipud=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.3, degrees=1.5, translate=0.05, scale=0.25, shear=0.0,
        perspective=0.0, mosaic=0.6, mixup=0.0, close_mosaic=6, copy_paste=0.0, erasing=0.0,
        patience=20, amp=True, plots=True, verbose=True, cache=False, seed=0, deterministic=False,
    )


if __name__ == "__main__":
    main()
