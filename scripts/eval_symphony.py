"""Symphony mode on condensed orchestral scores (held-out synthetic data).

    python scripts/eval_symphony.py --n 4 --out output/addons/symphony.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def gt_score(piece):
    from omr.music.midi import Part, Score
    from omr.music.semantic import parse_sequence
    from omr.data.synth import MAJOR_NAME, time_token
    parts = []
    for p in piece.parts:
        toks = [f"clef-{p.clef[0]}{p.clef[1]}"]
        if piece.fifths:
            toks.append(f"keySignature-{MAJOR_NAME[piece.fifths]}")
        toks.append(time_token(*piece.meter))
        for m in p.measures:
            toks += m.tokens()
        parts.append(Part(name=p.name, events=parse_sequence(toks), program=p.program, transpose=p.transpose))
    return Score(parts=parts, tempo=piece.tempo_bpm or 100)


def onset_f1(pred_notes, gt_notes, tol=Fraction(1, 16)):
    from collections import defaultdict
    gt_by = defaultdict(list)
    for n in gt_notes:
        gt_by[n.written].append(n.start)
    tp = 0
    used = set()
    for n in pred_notes:
        for k, t in enumerate(gt_by.get(n.written, [])):
            if (n.written, k) not in used and abs(t - n.start) <= tol:
                used.add((n.written, k))
                tp += 1
                break
    p = tp / max(1, len(pred_notes))
    r = tp / max(1, len(gt_notes))
    return 2 * p * r / max(1e-9, p + r)


from omr import DEFAULT_CKPT  # noqa: E402
from omr.eval.metrics import bar_pitch_f1  # noqa: E402,F401


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--measures", type=int, default=20)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--scale", type=int, default=32)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="output/addons/symphony.json")
    ap.add_argument("--save-example", default="assets/examples/symphony")
    ap.add_argument("--tie-rescoring", default="auto",
                    help="thresholds of the context-dependent tie rule (D18) handed to OMRSystem: a JSON path, 'auto' for "
                         "the shipped default in assets/recognizer, 'none' for plain greedy decoding")
    args = ap.parse_args(argv)
    import cv2
    from omr.data.synth import random_symphony_piece, render_pages
    from omr.inference.full import OMRSystem
    from omr.music.timeline import build_timeline

    tie = None if str(args.tie_rescoring).lower() in ("", "none", "off") else args.tie_rescoring
    system = OMRSystem(args.ckpt, None, device=args.device, tie_rescoring=tie)
    rng = random.Random(args.seed)
    results = {"position": Counter(), "symphony": Counter()}
    per_piece = []
    t0 = time.time()
    for k in range(args.n):
        piece = random_symphony_piece(rng, n_measures=args.measures)
        pages = render_pages(piece, scale=args.scale)
        imgs = [cv2.cvtColor(p["image"], cv2.COLOR_GRAY2BGR) for p in pages]
        if k == 0 and args.save_example:
            os.makedirs(args.save_example, exist_ok=True)
            for i, im in enumerate(imgs):
                cv2.imwrite(os.path.join(args.save_example, f"symphony_p{i + 1}.png"), im)
            with open(os.path.join(args.save_example, "meta.json"), "w", encoding="utf-8") as f:
                json.dump({"seed": args.seed, "instruments": [p.name for p in piece.parts], "pages": len(pages),
                           "tempo": piece.tempo_text, "measures": args.measures}, f, indent=1)
        gt = build_timeline(gt_score(piece), expand=False)
        row = {"piece": k, "pages": len(pages)}
        for mode, flag in (("position", "off"), ("symphony", "on")):
            tr = system.transcribe(imgs, use_markings=False, condensed=flag, detect_tempo_marks=False)
            correct = total = 0
            for pi, (pg, pr) in enumerate(zip(pages, tr.pages)):
                gts = [(st["lines"][0], st["part"], st["system"]) for st in pg["staves"]]
                if mode == "symphony":
                    amap = {}
                    for a in (tr.symphony or {}).get("assignments", []):
                        if a["page"] == pi:
                            for si, r in zip(a["staves"], a["roster"]):
                                amap[si] = r
                for si, s in enumerate(pr.staves):
                    y = s.lines[0] / pr.scale
                    best = min(gts, key=lambda g: abs(g[0] - y)) if gts else None
                    if best is None or abs(best[0] - y) > 2 * s.spacing / pr.scale:
                        continue
                    total += 1
                    pred = amap.get(si, -1) if mode == "symphony" else s.index_in_system
                    correct += int(pred == best[1])
            pred_tl = build_timeline(tr.score, expand=False)
            f1s, bar_f1s = [], []
            for p_i in range(len(piece.parts)):
                gn = [n for n in gt.notes if n.part == p_i]
                pn = [n for n in pred_tl.notes if n.part == p_i] if p_i < len(pred_tl.parts) else []
                f1s.append(onset_f1(pn, gn))
                bar_f1s.append(bar_pitch_f1(pn, gn))
            from omr.music.midi import render_part
            lengths = [render_part(p.events, expand=False, fermata_mult=Fraction(1))[2] for p in tr.score.parts]
            gt_len = gt.length
            ends_ok = sum(1 for L in lengths if abs(L - gt_len) <= 1) if lengths else 0
            res = results[mode]
            res["staves"] += total
            res["correct"] += correct
            res["f1_sum"] += sum(f1s)
            res["bar_f1_sum"] += sum(bar_f1s)
            res["parts"] += len(piece.parts)
            res["pred_parts"] += len(tr.score.parts)
            res["ends_ok"] += ends_ok
            # the generated pieces have no chords: every chord event read here is an insertion
            n_chord = sum(1 for p in tr.score.parts for e in p.events if e.kind == "chord")
            res["chord_tokens"] += n_chord
            row[mode] = {"assign_acc": round(correct / max(1, total), 4), "mean_onset_f1": round(sum(f1s) / max(1, len(f1s)), 4),
                         "mean_bar_pitch_f1": round(sum(bar_f1s) / max(1, len(bar_f1s)), 4),
                         "parts_ending_on_time": ends_ok, "chord_tokens_emitted": n_chord,
                         "n_parts": len(tr.score.parts), "instruments": [g.name for g in tr.instruments],
                         "per_part_f1": [round(x, 3) for x in f1s]}
        per_piece.append(row)
        print(json.dumps({kk: (v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != 'per_part_f1'}) for kk, v in row.items()}))
    out = {"seed": args.seed, "n": args.n, "measures": args.measures, "seconds": round(time.time() - t0, 1),
           "ckpt": args.ckpt, "tie_rescoring": tie or "none"}
    for mode, res in results.items():
        out[mode] = {"assign_acc": round(res["correct"] / max(1, res["staves"]), 4),
                     "mean_onset_f1": round(res["f1_sum"] / max(1, res["parts"]), 4),
                     "mean_bar_pitch_f1": round(res["bar_f1_sum"] / max(1, res["parts"]), 4),
                     "parts_ending_on_time": res["ends_ok"], "chord_tokens_emitted": res["chord_tokens"],
                     "staves": res["staves"], "parts_found": res["pred_parts"], "parts_gt": res["parts"]}
    out["per_piece"] = per_piece
    print(json.dumps({k: v for k, v in out.items() if k != "per_piece"}, indent=1))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
