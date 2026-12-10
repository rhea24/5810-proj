"""D37: choose v9's epoch on the two DEVELOPMENT sets, by a rule written before the training (scripts/d37_verdict.py
quotes it): PRIMUS validation SER (the trainer's own validation, kept in each epoch_<k>.pt) and the chord-tone rows of
C1-synth seed 72 (scripts/eval_chords.py c1 --set synth-dev). No held-out set is read here.

The rule.  An epoch is eligible when its validation SER is at most v8's (runs/crnn_v8/best.pt's metrics) + 0.02 points
- the chord training must not cost the monophonic reader. Among the eligible epochs, the one with the highest seed-72
chord-tone recall at chord-tone precision >= 0.80; when no eligible epoch reaches that precision, the eligible one with
the highest recall; when none is eligible, the epoch with the lowest validation SER. Ties go to the later epoch.
The chosen epoch is copied to <run>/best.pt (the trainer's own lowest-SER checkpoint is kept as best_valser.pt).

    python scripts/d37_pick_epoch.py --run runs/crnn_v9 --dev-dir output/eval_v9/dev --out output/eval_v9/epoch_choice.json
"""
import argparse
import glob
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_VAL_SER_RISE = 0.02 / 100
MIN_PRECISION = 0.80


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="runs/crnn_v9")
    ap.add_argument("--base", default="runs/crnn_v8/best.pt")
    ap.add_argument("--dev-dir", default="output/eval_v9/dev", help="holds c1_dev_epoch<k>.json for every epoch_<k>.pt")
    ap.add_argument("--out", default="output/eval_v9/epoch_choice.json")
    args = ap.parse_args()
    import torch
    run = os.path.join(ROOT, args.run)
    base = torch.load(os.path.join(ROOT, args.base), map_location="cpu", weights_only=False)
    base_ser = float(base["metrics"]["SER"])
    rows = []
    for path in sorted(glob.glob(os.path.join(run, "epoch_*.pt")), key=lambda p: int(re.findall(r"epoch_(\d+)", p)[0])):
        k = int(re.findall(r"epoch_(\d+)", path)[0])
        ck = torch.load(path, map_location="cpu", weights_only=False)
        dev_p = os.path.join(ROOT, args.dev_dir, f"c1_dev_epoch{k}.json")
        dev = json.load(open(dev_p, encoding="utf-8")) if os.path.exists(dev_p) else None
        off = (dev or {}).get("official") or {}
        rows.append({"epoch": k, "checkpoint": os.path.relpath(path, ROOT).replace("\\", "/"), "val_SER": float(ck["metrics"]["SER"]),
                     "dev_chord_recall": off.get("chord_recall"), "dev_chord_precision": off.get("chord_precision"),
                     "dev_SER": off.get("SER"), "dev_bar_pitch_f1": off.get("bar_pitch_f1"),
                     "dev_cell_4plus_hollow": (dev or {}).get("cell_4plus_hollow"), "dev_file": os.path.relpath(dev_p, ROOT).replace("\\", "/") if dev else None})
    if not rows:
        print("no epoch_<k>.pt in", args.run)
        return 2
    if any(r["dev_chord_recall"] is None for r in rows):
        print("missing development reads:", [r["epoch"] for r in rows if r["dev_chord_recall"] is None])
        return 2
    eligible = [r for r in rows if r["val_SER"] <= base_ser + MAX_VAL_SER_RISE]
    precise = [r for r in eligible if (r["dev_chord_precision"] or 0) >= MIN_PRECISION]
    if precise:
        pick, why = max(precise, key=lambda r: (r["dev_chord_recall"], r["epoch"])), "eligible, precision >= 0.80, highest seed-72 chord recall"
    elif eligible:
        pick, why = max(eligible, key=lambda r: (r["dev_chord_recall"], r["epoch"])), "eligible, no epoch reached precision 0.80: highest recall"
    else:
        pick, why = min(rows, key=lambda r: (r["val_SER"], -r["epoch"])), "no epoch eligible: lowest validation SER"
    best = os.path.join(run, "best.pt")
    if os.path.exists(best) and not os.path.exists(os.path.join(run, "best_valser.pt")):
        shutil.copyfile(best, os.path.join(run, "best_valser.pt"))
    shutil.copyfile(os.path.join(ROOT, pick["checkpoint"]), best)
    out = {"rule": __doc__.split("The rule.")[1].split("    python")[0].strip(), "base_val_SER": base_ser,
           "max_val_SER": base_ser + MAX_VAL_SER_RISE, "epochs": rows, "eligible": [r["epoch"] for r in eligible],
           "chosen_epoch": pick["epoch"], "why": why, "best_pt": os.path.relpath(best, ROOT).replace("\\", "/")}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for r in rows:
        print(f"epoch {r['epoch']}: val SER {100*r['val_SER']:.4f} % (max {100*(base_ser+MAX_VAL_SER_RISE):.4f}), seed-72 chord recall {r['dev_chord_recall']}, precision {r['dev_chord_precision']}")
    print(f"chosen epoch {pick['epoch']} ({why}) -> {out['best_pt']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
