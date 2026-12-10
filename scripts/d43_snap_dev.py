"""D43 development: chord tones snapped to the printed heads (omr/inference/chord_snap.py), tuned on development pages only.

    python scripts/d43_snap_dev.py cache --meta data/synth_chords_dev/meta.json --out output/d43/dev_cache --device cpu
    python scripts/d43_snap_dev.py score --cache output/d43/dev_cache [--grid]
"""
import argparse
import collections
import itertools
import json
import os
import re
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

HELD_OUT_GUARD = ("synth_chords_test", "corpus_chords_test", "p041", "p047", "p005", "p050", "c1_snap_test")


def cache(args):
    from omr.inference.page import PagePipeline
    from omr.inference.recognize import StaffRecognizer
    assert not any(h in args.meta for h in HELD_OUT_GUARD), "development data only"
    meta = json.load(open(os.path.join(ROOT, args.meta)))[: args.n or None]
    base = os.path.dirname(os.path.join(ROOT, args.meta))
    pipe = PagePipeline(StaffRecognizer(os.path.join(ROOT, args.ckpt), device=args.device,
                                        tie_rescoring=os.path.join(ROOT, args.tie_rescoring) if args.tie_rescoring else None))
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    staves = []
    for pi, item in enumerate(meta):
        img = cv2.imread(os.path.join(base, item["file"]), cv2.IMREAD_GRAYSCALE)
        page = pipe.run(img, deskew=True)
        cv2.imwrite(os.path.join(out, f"page{pi:03d}.png"), page.binary)
        matched = set()
        for s in page.staves:
            best, best_d = None, 1e9
            for gi, g in enumerate(item["staves"]):
                if gi in matched:
                    continue
                d = float(np.mean(np.abs(np.array(s.lines) / page.scale - np.array(g["lines"]))))
                if d < best_d:
                    best, best_d = gi, d
            if best is None or best_d >= 0.5 * item["staves"][best]["spacing"]:
                continue
            matched.add(best)
            g = item["staves"][best]
            staves.append({"page": pi, "lines": [float(v) for v in s.lines], "spacing": float(s.spacing), "scale": page.scale,
                           "angle": page.angle, "tokens": s.tokens, "x_positions": [float(v) for v in s.x_positions],
                           "gt": g["tokens"], "gt_heads": g.get("heads", []), "gt_lines": g["lines"]})
        print(f"page {pi}: {len(matched)} staves", flush=True)
    json.dump({"meta": args.meta, "ckpt": args.ckpt, "tie_rescoring": args.tie_rescoring, "staves": staves},
              open(os.path.join(out, "staves.json"), "w"))
    print("cached", len(staves), "staves ->", out)


LETTERS = "CDEFGAB"


def _step(p):
    m = re.match(r"([A-G])([#b]*)(-?\d+)", p)
    return int(m.group(3)) * 7 + LETTERS.index(m.group(1)) if m else None


def stacks(toks):
    out = []
    for t in toks:
        if t.startswith("note-"):
            out.append([t.split("-", 1)[1].split("_")[0], []])
        elif t.startswith("chord-") and out:
            out[-1][1].append(t.split("-", 1)[1])
    return out


def offsets(preds, gts):
    offs = collections.Counter()
    for p, g in zip(preds, gts):
        sp, sg = stacks(p), stacks(g)
        if len(sp) != len(sg):
            continue
        for (pm, pc), (gm, gc) in zip(sp, sg):
            if len(pc) == len(gc) and pc:
                for a, b in zip(pc, gc):
                    if _step(a) is not None and _step(b) is not None:
                        offs[_step(a) - _step(b)] += 1
    return offs


def x_offset(staves):
    d = []
    for s in staves:
        heads = [h for h in s["gt_heads"] if h.get("main") and not h.get("grace")]
        notes = [(t, x) for t, x in zip(s["tokens"], s["x_positions"]) if t.startswith("note-")]
        sc = s["scale"]
        for t, x in notes:
            pitch = t.split("-", 1)[1].split("_")[0]
            cand = [h for h in heads if h["pitch"] == pitch]
            if not cand:
                continue
            h = min(cand, key=lambda h: abs(h["x"] * sc - x))
            if abs(h["x"] * sc - x) < 3 * s["spacing"]:
                d.append((h["x"] * sc - x) / s["spacing"])
    return float(np.median(d)) if d else None, len(d)


def score_once(staves, images, report=None):
    import importlib
    import omr.inference.chord_snap as cs
    importlib.reload(cs)
    from omr.eval.metrics import evaluate_sequences
    preds, gts = [], []
    rep = {} if report is None else report
    for s in staves:
        toks = s["tokens"]
        if os.environ.get("OMR_CHORD_SNAP", "1") == "1":
            toks = cs.snap_staff(toks, s["x_positions"], images[s["page"]], s["lines"], s["spacing"], report=rep)
        preds.append([t for t in toks if t != "keySignature-CM"])
        gts.append([t for t in s["gt"] if t != "keySignature-CM"])
    m = evaluate_sequences(preds, gts)
    return m, preds, gts


def score(args):
    path = os.path.join(ROOT, args.cache)
    C = json.load(open(os.path.join(path, "staves.json")))
    staves = C["staves"]
    images = {}
    for s in staves:
        if s["page"] not in images:
            images[s["page"]] = cv2.imread(os.path.join(path, f"page{s['page']:03d}.png"), cv2.IMREAD_GRAYSCALE)
    xo = x_offset(staves)
    print(f"reader x -> truth head x: median {xo[0]} spacings over {xo[1]} main notes")
    rows = []
    settings = [{}]
    if args.grid:
        keys = {"OMR_CHORD_SNAP_X_OFFSET": ["0.0", f"{xo[0]:.2f}" if xo[0] is not None else "0.0"],
                "OMR_CHORD_SNAP_MIN_INK": ["0.0", "0.25", "0.35", "0.45"],
                "OMR_CHORD_SNAP_WINDOW": ["1", "2"],
                "OMR_CHORD_SNAP_MOVE_COST": ["0.02", "0.06"]}
        settings = [dict(zip(keys, v)) for v in itertools.product(*keys.values())]
    os.environ["OMR_CHORD_SNAP"] = "0"
    m0, p0, g0 = score_once(staves, images)
    o0 = offsets(p0, g0)
    print(f"reader alone: SER {m0['SER']:.4f} chord recall {m0.get('chord_recall')} precision {m0.get('chord_precision')} "
          f"bar F1 {m0.get('bar_pitch_f1')}  offsets {sorted(o0.items(), key=lambda kv: -kv[1])[:7]}")
    rows.append({"setting": "reader alone", **{k: m0.get(k) for k in ("SER", "chord_recall", "chord_precision", "bar_pitch_f1")}})
    os.environ["OMR_CHORD_SNAP"] = "1"
    for st in settings:
        for k, v in st.items():
            os.environ[k] = v
        rep = {}
        m, p, g = score_once(staves, images, rep)
        o = offsets(p, g)
        print(f"{st}: SER {m['SER']:.4f} recall {m.get('chord_recall'):.4f} precision {m.get('chord_precision'):.4f} "
              f"bar F1 {m.get('bar_pitch_f1')} {rep} offsets {sorted(o.items(), key=lambda kv: -kv[1])[:5]}", flush=True)
        rows.append({"setting": st, "report": rep, **{k: m.get(k) for k in ("SER", "chord_recall", "chord_precision", "bar_pitch_f1")}})
    if args.out:
        json.dump({"cache": args.cache, "x_offset": xo, "rows": rows}, open(os.path.join(ROOT, args.out), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("cache")
    a.add_argument("--meta", default="data/synth_chords_dev/meta.json")
    a.add_argument("--ckpt", default="runs/crnn_v9/best.pt")
    a.add_argument("--tie-rescoring", default="assets/recognizer/tie_rescoring_v9.json")
    a.add_argument("--device", default="cpu")
    a.add_argument("--n", type=int, default=0)
    a.add_argument("--out", default="output/d43/dev_cache")
    b = sub.add_parser("score")
    b.add_argument("--cache", default="output/d43/dev_cache")
    b.add_argument("--grid", action="store_true")
    b.add_argument("--out", default="")
    args = ap.parse_args()
    cache(args) if args.cmd == "cache" else score(args)


if __name__ == "__main__":
    main()
