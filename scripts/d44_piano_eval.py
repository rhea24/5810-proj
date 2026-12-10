"""D44: read concerto pages with a reader checkpoint and score their piano staves against a typed truth (C2 protocol).

    python scripts/d44_piano_eval.py read  --tag v10p_e2 --ckpt runs/crnn_v10p/epoch_2.pt --tie assets/recognizer/tie_rescoring_v9.json --pages 1 5 41 47 50
    python scripts/d44_piano_eval.py score --tag v10p_e2 --pages 1 5 41 47 50 [--snap] --out output/d44/dev_v10p_e2.json
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TRUTH = {1: "assets/benchmarks/rach2_piano_chords.json", 5: "assets/benchmarks/rach2_piano_chords.json",
         50: "assets/benchmarks/rach2_piano_chords.json", 41: "assets/benchmarks/rach2_piano_chords_d43.json",
         47: "assets/benchmarks/rach2_piano_chords_d43.json", 20: "assets/benchmarks/rach2_piano_c2c.json",
         55: "assets/benchmarks/rach2_piano_c2c.json", 74: "assets/benchmarks/rach2_piano_c2c.json",
         37: "assets/benchmarks/rach2_piano_c2c2.json", 63: "assets/benchmarks/rach2_piano_c2c2.json",
         77: "assets/benchmarks/rach2_piano_c2c2.json"}


def rdir(tag):
    d = os.path.join(ROOT, "output", "d44", "reads", tag)
    os.makedirs(d, exist_ok=True)
    return d


def read(args):
    import cv2
    from omr.inference.page import PagePipeline
    from omr.inference.recognize import StaffRecognizer
    os.environ["OMR_CHORD_SNAP"] = "0"
    pipe = PagePipeline(StaffRecognizer(os.path.join(ROOT, args.ckpt), device=args.device,
                                        tie_rescoring=os.path.join(ROOT, args.tie) if args.tie else None))
    d = rdir(args.tag)
    for pg in args.pages:
        img = cv2.imread(os.path.join(ROOT, "data/scores/rach2/pages", f"p{pg:03d}.png"), cv2.IMREAD_GRAYSCALE)
        page = pipe.run(img, deskew=True)
        cv2.imwrite(os.path.join(d, f"p{pg:03d}_binary.png"), page.binary)
        json.dump(page.to_json(), open(os.path.join(d, f"p{pg:03d}_page.json"), "w"))
        print(args.tag, "read page", pg, flush=True)


def score(args):
    import cv2
    import omr.inference.chord_snap as cs
    from omr.inference.page import _aligned_after_snap
    d = rdir(args.tag)
    rows = {}
    for pg in args.pages:
        page = json.load(open(os.path.join(d, f"p{pg:03d}_page.json")))
        if args.snap:
            b = cv2.imread(os.path.join(d, f"p{pg:03d}_binary.png"), cv2.IMREAD_GRAYSCALE)
            for s in page["staves"]:
                if any(t.startswith("chord-") for t in s["tokens"]):
                    ot, ox, oc = s["tokens"], s["x_positions"], s["confidences"]
                    s["tokens"] = cs.snap_staff(ot, ox, b, s["lines"], s["spacing"])
                    s["x_positions"], s["confidences"] = _aligned_after_snap(ot, ox, oc, s["tokens"])
        name = f"{args.tag}{'_snap' if args.snap else ''}"
        run = os.path.join(d, f"run_{name}_p{pg:03d}.json")
        json.dump({"pages": [page]}, open(run, "w"))
        res = os.path.join(d, f"c2_{name}_p{pg:03d}.json")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/eval_chords.py"), "c2", "--truth", TRUTH[pg], "--run", f"{run}:{pg}",
                            "--pages", f"p{pg:03d}", "--out", res], cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(res):
            print(p.stdout[-800:], p.stderr[-800:])
            raise SystemExit(f"scoring page {pg} failed")
        r = json.load(open(res, encoding="utf-8"))
        rows[pg] = dict({k: r["pages"].get(f"p{pg:03d}", {}).get(k) for k in ("bar_pitch_f1", "top_note_acc", "chord_recall", "chord_precision")},
                        truth_sha256=r.get("truth_sha256"))
    mean = sum((r["bar_pitch_f1"] or 0) for r in rows.values()) / len(rows)
    out = {"tag": args.tag, "snap": bool(args.snap), "pages": rows, "mean_bar_pitch_f1": mean}
    f3 = lambda v: "  -  " if v is None else f"{v:.3f}"
    print(f"{name}: mean bar F1 {mean:.3f} | " + " | ".join(f"p{pg} {f3(r['bar_pitch_f1'])} (top {f3(r['top_note_acc'])}, chords "
                                                            f"{f3(r['chord_recall'])}/{f3(r['chord_precision'])})" for pg, r in rows.items()))
    if args.out:
        os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
        json.dump(out, open(os.path.join(ROOT, args.out), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["read", "score"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tie", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pages", type=int, nargs="+", required=True)
    ap.add_argument("--snap", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    read(args) if args.cmd == "read" else score(args)


if __name__ == "__main__":
    main()
