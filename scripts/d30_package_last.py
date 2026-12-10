"""D30 (reader v7): package the final weights of runs/crnn_v7 as best.pt after the trainer's own validation failed.

    python scripts/d30_package_last.py [--force]
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

KEEP = ("model", "ema", "config", "sem_vocab", "agn_vocab", "epoch", "metrics", "args")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="runs/crnn_v7")
    ap.add_argument("--force", action="store_true", help="overwrite an existing best.pt")
    args = ap.parse_args()
    run = os.path.join(ROOT, args.run)
    last, best = os.path.join(run, "last.pt"), os.path.join(run, "best.pt")
    if not os.path.exists(last):
        print(f"no {last}", file=sys.stderr)
        return 2
    if os.path.exists(best) and not args.force:
        print(f"{best} exists - not overwriting (use --force)", file=sys.stderr)
        return 1
    ck = torch.load(last, map_location="cpu", weights_only=False)
    epochs = int(ck["args"]["epochs"])
    missing = [k for k in KEEP if k not in ck]
    if missing:
        print(f"last.pt lacks {missing}", file=sys.stderr)
        return 2
    if ck["epoch"] != epochs - 1:
        print(f"last.pt is at epoch {ck['epoch']} of {epochs}: training did not finish - refusing", file=sys.stderr)
        return 2
    if ck.get("ema") is None:
        print("last.pt carries no EMA - refusing (every other reader's best.pt is its EMA)", file=sys.stderr)
        return 2
    n_model = sum(int(v.numel()) for v in ck["model"].values())
    n_ema = sum(int(v.numel()) for v in ck["ema"].values())
    out = {k: ck[k] for k in KEEP}
    out["metrics"] = dict(ck.get("metrics") or {})
    out["metrics"]["packaged_from_last_pt"] = ("the trainer's end-of-epoch validation hit a driver-level CUDA OOM twice "
                                              "(scripts/d30_package_last.py); validation SER: output/eval_v7/primus_val.json")
    torch.save(out, best)
    st = os.stat(last)
    prov = {
        "best_pt": os.path.relpath(best, ROOT).replace("\\", "/"),
        "packaged_from": os.path.relpath(last, ROOT).replace("\\", "/"),
        "last_pt_sha256": sha256(last), "last_pt_bytes": st.st_size,
        "last_pt_mtime": dt.datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        "packaged_at": dt.datetime.now().isoformat(timespec="seconds"),
        "epoch": int(ck["epoch"]), "epochs": epochs, "has_ema": True,
        "model_params": n_model, "ema_params": n_ema, "init": ck["args"].get("init"), "resume": ck["args"].get("resume"),
        "keys_dropped": sorted(k for k in ck if k not in KEEP),
        "why": "trainer validation crashed twice with torch.AcceleratorError: CUDA error: out of memory (runs/crnn_v7/train.log, "
               "train_resume1.log); an Ollama llama-server was resident on the GPU; no epoch selection took place",
        "best_pt_sha256": sha256(best), "best_pt_bytes": os.stat(best).st_size,
    }
    with open(os.path.join(run, "best_pt_provenance.json"), "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2)
    print(json.dumps(prov, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
