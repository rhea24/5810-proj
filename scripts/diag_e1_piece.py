"""Diagnosis of one E1 piece read by two recognizers: metre decisions, time-signature tokens and part end times.

    python scripts/diag_e1_piece.py --piece 1 --ckpt runs/crnn_v3/best.pt runs/crnn_v4/best.pt
"""
import argparse
import json
import os
import random
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", type=int, default=1)
    ap.add_argument("--ckpt", nargs="+", default=["runs/crnn_v3/best.pt", "runs/crnn_v4/best.pt"])
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--measures", type=int, default=16)
    ap.add_argument("--scale", type=int, default=32)
    ap.add_argument("--out", default="output/addons/symphony_final_versions/diag_piece.json")
    args = ap.parse_args()
    import cv2
    from omr.data.synth import random_symphony_piece, render_pages
    from omr.inference.full import OMRSystem
    from omr.music.timeline import build_timeline
    from scripts.eval_symphony import gt_score

    rng = random.Random(args.seed)
    piece = None
    for k in range(args.piece + 1):
        piece = random_symphony_piece(rng, n_measures=args.measures)
    pages = render_pages(piece, scale=args.scale)
    imgs = [cv2.cvtColor(p["image"], cv2.COLOR_GRAY2BGR) for p in pages]
    meta = {k: v for k, v in vars(piece).items() if k not in ("parts",) and isinstance(v, (str, int, float, list, tuple))}
    print("piece", args.piece, "pages", len(pages), "meta", json.dumps(meta, default=str)[:400])
    def part_ends(tl):
        ends = {}
        for n in getattr(tl, "notes", []) or []:
            p = getattr(n, "part", None)
            try:
                ends[p] = max(ends.get(p, 0.0), float(n.start + n.duration))
            except Exception:
                pass
        return {k: round(v, 2) for k, v in sorted(ends.items(), key=lambda kv: (kv[0] is None, kv[0]))}

    gt = build_timeline(gt_score(piece), expand=False)
    gt_end = part_ends(gt)
    print("GT part ends (quarters):", gt_end, "measures:", len(getattr(gt, "measures", []) or []))

    report = {"piece": args.piece, "pages": len(pages), "meta": meta, "systems": {}}
    for ck in args.ckpt:
        system = OMRSystem(ck, None)
        tr = system.transcribe(imgs, use_markings=False, condensed="on", detect_tempo_marks=False)
        sym = tr.symphony or {}
        md = sym.get("meter_decisions")
        print("\n==", ck)
        print("meter decisions:", json.dumps(md, default=str)[:1500])
        ts = []
        for pi, pr in enumerate(tr.pages):
            for si, s in enumerate(pr.staves):
                toks = getattr(s, "tokens", None) or []
                t = [x for x in toks if x.startswith("timeSignature")]
                if t:
                    ts.append((pi, si, t))
        print("time-signature tokens read (page, staff, tokens):", ts[:40])
        cnt = Counter(x for _, _, tt in ts for x in tt)
        print("time-signature token counts:", dict(cnt))
        pred = build_timeline(tr.score, expand=False)
        ends = part_ends(pred)
        print("predicted part ends:", ends, "measures:", len(getattr(pred, "measures", []) or []))
        report["systems"][ck] = {"meter_decisions": md, "time_signature_tokens": ts, "counts": dict(cnt), "part_ends": ends, "gt_part_ends": gt_end}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=1, default=str)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
