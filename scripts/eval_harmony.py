"""Evaluate the music-theory analysis against expert annotations (the Riemenschneider chorale analyses in music21).

    python scripts/eval_harmony.py --split test --out output/addons/harmony_test.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TRIAD = {"maj": "major", "dom7": "major", "maj7": "major", "min": "minor", "min7": "minor", "dim": "diminished",
         "hdim7": "diminished", "dim7": "diminished", "aug": "augmented"}


def gt_triad(rn) -> str:
    q = rn.quality
    if q in ("major", "minor", "diminished", "augmented"):
        return q
    if q == "half-diminished":
        return "diminished"
    if q == "other":
        try:
            if rn.isDominantSeventh():
                return "major"
        except Exception:
            pass
    return q


def evaluate_one(num: int, verbose: bool = False):
    from music21 import converter, corpus
    from music21.corpus import chorales
    from omr.music.analysis import analyze
    from omr.music.convert import score_from_music21
    from omr.music.timeline import build_timeline

    paths = [p for p in corpus.getPaths(fileExtensions=("rntxt",)) if f"riemenschneider{num:03d}" in str(p)]
    if not paths:
        return None
    rn = converter.parse(paths[0], format="romanText")
    gt = [(float(e.offset), float(e.offset + e.quarterLength), e) for e in rn.flatten().getElementsByClass("RomanNumeral")]
    it = chorales.Iterator(num, num, numberingSystem="riemenschneider", returnType="stream")
    s = next(iter(it), None)
    if s is None:
        return None
    score = score_from_music21(s)
    tl = build_timeline(score, expand=False)
    a = analyze(tl, use_fermatas=False)
    end = min(float(tl.length), max(e for _, e, _ in gt))
    res = Counter()
    t = 0.0
    import bisect
    gstarts = [g[0] for g in gt]
    lowest = {}
    for n in tl.notes:
        lowest[float(n.start)] = min(lowest.get(float(n.start), 999), n.pitch)
    votes = Counter()
    for g0, g1, g in gt:
        if g0 in lowest:
            for k in range(12):
                votes[k] += int((g.bass().pitchClass + k) % 12 == lowest[g0] % 12)
    shift = max(range(12), key=lambda k: (votes[k], -min(k, 12 - k))) if votes else 0
    res["transposed"] = int(shift != 0)
    res["length_mismatch"] = int(abs(float(tl.length) - max(e for _, e, _ in gt)) > 4.0)
    while t < end - 1e-6:
        k = bisect.bisect_right(gstarts, t + 1e-6) - 1
        if k < 0:
            t += 1.0
            continue
        _, g_end, g = gt[k]
        c = a.chord_at(t)
        kk = a.keys[tl.measure_at(t)] if a.keys else None
        if c is None or kk is None:
            t += 1.0
            continue
        res["beats"] += 1
        gkey = g.key
        g_tonic = (gkey.tonic.pitchClass + shift) % 12
        g_mode = gkey.mode
        key_ok = (kk.tonic == g_tonic and kk.mode == g_mode)
        res["key"] += key_ok
        ks_major = (tl.measures[0].fifths * 7) % 12 if tl.measures else 0
        res["base_key"] += int(ks_major == g_tonic and g_mode == "major")
        res["base_root"] += int(ks_major == (g.root().pitchClass + shift) % 12)
        g_root = (g.root().pitchClass + shift) % 12
        root_ok = c.root == g_root
        res["root"] += root_ok
        qual_ok = root_ok and TRIAD.get(c.quality) == gt_triad(g)
        res["root_quality"] += qual_ok
        res["roman"] += qual_ok and (c.key.tonic == g_tonic and c.key.mode == g_mode)
        if root_ok:
            res["root_beats"] += 1
            res["bass"] += c.bass == (g.bass().pitchClass + shift) % 12
        t += 1.0
    g0 = gt[0][2].key
    res["global_key"] = int(a.key.tonic == (g0.tonic.pitchClass + shift) % 12 and a.key.mode == g0.mode)
    sop = [n for n in tl.notes if n.part == 0 and not n.grace]
    ferm_bounds = sorted({float(n.end) for n in sop if n.fermata and float(n.end) < float(tl.length) - 1e-6})
    pred = [p.end for p in a.phrases[:-1]]
    tp = 0
    used = set()
    for b in ferm_bounds:
        best = None
        for j, pb in enumerate(pred):
            if j not in used and abs(pb - b) <= 1.0 + 1e-6 and (best is None or abs(pb - b) < abs(pred[best] - b)):
                best = j
        if best is not None:
            used.add(best)
            tp += 1
    res["phr_tp"] += tp
    res["phr_pred"] += len(pred)
    res["phr_gt"] += len(ferm_bounds)
    if verbose:
        print(num, dict(res))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="test")
    ap.add_argument("--out", default="")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--untuned", action="store_true",
                    help="score the analyser with its initial parameter values (before tuning on chorales 1-10)")
    args = ap.parse_args(argv)
    if args.untuned:
        from omr.music import analysis as _an
        _an.PARAMS.update({"key_window": 2, "key_change_cost": 0.12, "key_home_bonus": 0.06, "key_distance_slope": 0.6,
                           "seventh_min_share": 0.25, "seventh_weak_penalty": 0.3,
                           "phrase_boundary_cost": 0.6, "phrase_length_lambda": 0.35})
        _an._KEY_BONUS.clear()
    nums = {"dev": range(1, 11), "test": range(11, 21), "all": range(1, 21)}[args.split]
    per_piece = {}
    t0 = time.time()
    for n in nums:
        try:
            r = evaluate_one(n, args.v)
        except Exception as e:
            print(f"chorale {n}: {type(e).__name__}: {e}")
            continue
        if r is not None:
            per_piece[n] = {k: int(v) for k, v in r.items()}

    def aggregate(keys):
        tot = Counter()
        for k in keys:
            tot.update({a: b for a, b in per_piece[k].items()})
        b = max(1, tot["beats"])
        prec = tot["phr_tp"] / max(1, tot["phr_pred"])
        rec = tot["phr_tp"] / max(1, tot["phr_gt"])
        return {"pieces": len(keys), "beats": tot["beats"],
                "global_key_acc": round(tot["global_key"] / max(1, len(keys)), 4),
                "local_key_acc": round(tot["key"] / b, 4),
                "baseline_key_signature_key_acc": round(tot["base_key"] / b, 4),
                "baseline_tonic_root_acc": round(tot["base_root"] / b, 4),
                "root_acc": round(tot["root"] / b, 4),
                "root_quality_acc": round(tot["root_quality"] / b, 4),
                "roman_acc": round(tot["roman"] / b, 4),
                "bass_acc_given_root": round(tot["bass"] / max(1, tot["root_beats"]), 4),
                "phrase_precision": round(prec, 4), "phrase_recall": round(rec, 4),
                "phrase_f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
                "transposed_annotations": int(tot["transposed"])}

    clean = [k for k, v in per_piece.items() if not v.get("length_mismatch")]
    out = {"split": args.split, "parameters": "initial (untuned)" if args.untuned else "tuned on chorales 1-10",
           **aggregate(list(per_piece)),
           "excluding_mismatched_annotations": aggregate(clean),
           "mismatched_annotations": [k for k in per_piece if k not in clean],
           "seconds": round(time.time() - t0, 1), "per_piece": per_piece}
    print(json.dumps({k: v for k, v in out.items() if k != "per_piece"}, indent=1))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
