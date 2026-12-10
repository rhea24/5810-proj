"""Evaluation of the AI musician (style learning, harmonisation, embellishment) on held-out Riemenschneider chorales.

    python scripts/eval_music_ai.py --out output/addons/music_ai.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import replace
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PARAMS = ["tempo_scale", "phrase_rubato", "final_ritard", "cadence_ritard", "tension_tempo", "phrase_dynamics",
          "tension_dynamics", "metric_accent", "melody_lead", "legato"]
SATB = [(59, 84), (52, 77), (47, 72), (38, 66)]


def chorale(num):
    from music21.corpus import chorales
    from omr.music.convert import score_from_music21
    s = next(iter(chorales.Iterator(num, num, numberingSystem="riemenschneider", returnType="stream")))
    return score_from_music21(s)


def random_profile(rng):
    from omr.music.performance import STYLES
    p = replace(STYLES["natural"])
    p.name = "random"
    p.tempo_scale = rng.uniform(0.8, 1.2)
    p.phrase_rubato = rng.uniform(0.0, 0.12)
    p.final_ritard = rng.uniform(0.0, 0.5)
    p.cadence_ritard = rng.uniform(0.0, 0.15)
    p.tension_tempo = rng.uniform(0.0, 0.06)
    p.phrase_dynamics = rng.uniform(0, 18)
    p.tension_dynamics = rng.uniform(0, 12)
    p.metric_accent = rng.uniform(0, 10)
    p.melody_lead = rng.uniform(0, 12)
    p.legato = rng.uniform(-0.4, 0.8)
    return p


def perf_distance(tl, pa, pb):
    on = [abs(pa.note_times(tl, i)[0] - pb.note_times(tl, i)[0]) for i in range(len(tl.notes))]
    vel = [abs(pa.velocity[i] - pb.velocity[i]) for i in range(len(tl.notes))]
    return 1000 * float(np.mean(on)), float(np.mean(vel))


def eval_learning(pieces, seed=0, legacy=False):
    import tempfile
    from omr.music.analysis import analyze
    from omr.music.performance import STYLES, learn_profile, perform
    from omr.music.timeline import build_timeline, write_performance_midi
    rng = random.Random(seed)
    rows = []
    tmp = tempfile.mkdtemp()
    for num in pieces:
        tl = build_timeline(chorale(num))
        an = analyze(tl)
        targets = [replace(STYLES[s]) for s in ("romantic", "classical", "baroque", "cinematic")] + [random_profile(rng) for _ in range(2)]
        for tgt in targets:
            for cond in ("clean", "human"):
                t = replace(tgt, timing_jitter_ms=0.0 if cond == "clean" else 8.0, velocity_jitter=0.0 if cond == "clean" else 4.0,
                            melody_lead_ms=0.0, chord_spread_ms=0.0, swing=0.0, inegale=0.0, seed=rng.randint(0, 10 ** 6))
                ptrue = perform(tl, t, analysis=an)
                path = os.path.join(tmp, f"{num}_{tgt.name}_{cond}.mid")
                write_performance_midi(tl, ptrue, path)
                learned, rep = learn_profile(tl, path, analysis=an, legacy=legacy)
                plearn = perform(tl, replace(learned, timing_jitter_ms=0.0, velocity_jitter=0.0), analysis=an)
                pdef = perform(tl, replace(STYLES["natural"], timing_jitter_ms=0.0, velocity_jitter=0.0), analysis=an)
                d_learn = perf_distance(tl, ptrue, plearn)
                d_def = perf_distance(tl, ptrue, pdef)
                rows.append({"piece": num, "target": tgt.name, "condition": cond,
                             "matched": rep["matched_notes"] / max(1, len(tl.notes)),
                             "tempo_r2": rep.get("tempo_r2"), "velocity_r2": rep.get("velocity_r2"),
                             "abs_err": {p: abs(getattr(learned, p) - getattr(t, p)) for p in PARAMS},
                             "onset_ms_learned": d_learn[0], "velocity_learned": d_learn[1],
                             "onset_ms_default": d_def[0], "velocity_default": d_def[1]})
    out = {}
    for cond in ("clean", "human"):
        rs = [r for r in rows if r["condition"] == cond]
        out[cond] = {
            "runs": len(rs),
            "matched_notes": round(float(np.mean([r["matched"] for r in rs])), 4),
            "tempo_r2": round(float(np.mean([r["tempo_r2"] for r in rs if r["tempo_r2"] is not None])), 4),
            "velocity_r2": round(float(np.mean([r["velocity_r2"] for r in rs if r["velocity_r2"] is not None])), 4),
            "mean_abs_param_error": {p: round(float(np.mean([r["abs_err"][p] for r in rs])), 4) for p in PARAMS},
            "reperformance_onset_ms": {"learned": round(float(np.mean([r["onset_ms_learned"] for r in rs])), 1),
                                       "default_natural": round(float(np.mean([r["onset_ms_default"] for r in rs])), 1)},
            "reperformance_velocity": {"learned": round(float(np.mean([r["velocity_learned"] for r in rs])), 2),
                                       "default_natural": round(float(np.mean([r["velocity_default"] for r in rs])), 2)},
        }
    return out, rows


def eval_harmonisation(pieces, harmonic_rhythm: str = "auto"):
    from omr.music.analysis import analyze
    from omr.music.arrange import harmonize
    from omr.music.midi import Score, render_part
    from omr.music.timeline import build_timeline
    agg = Counter()
    per = []
    for num in pieces:
        sc = chorale(num)
        mel = Score(parts=[sc.parts[0]], tempo=80)
        h, rep = harmonize(mel, 0, "chorale", harmonic_rhythm=harmonic_rhythm)
        bach = analyze(build_timeline(sc, expand=False))
        ours = analyze(build_timeline(h, expand=False))
        prog = rep["progression"]
        root_ok = func_ok = 0
        from omr.music.arrange import FUNC, MAJOR_CHORDS, MINOR_CHORDS
        for r in prog:
            c = bach.chord_at(r["start"])
            if c is None:
                continue
            key = c.key
            voc = MAJOR_CHORDS if key.mode == "major" else MINOR_CHORDS
            rel = next(((rr, q) for rr, q, rn in voc if rn == r["roman"]), None)
            from omr.music.analysis import KEYS
            ok_key = next((k for k in KEYS if k.short == r["key"]), key)
            vocab = MAJOR_CHORDS if ok_key.mode == "major" else MINOR_CHORDS
            rel = next(((rr, q) for rr, q, rn in vocab if rn == r["roman"]), (0, "maj"))
            our_root = (ok_key.tonic + rel[0]) % 12
            root_ok += int(our_root == c.root)
            fo = {"DD": "D", "Dvi": "D", "DIV": "D"}.get(FUNC.get(r["roman"], "T"), FUNC.get(r["roman"], "T"))
            func_ok += int(fo == c.function or (fo == "D" and c.function == "D"))
        n = len(prog)
        lens = {render_part(p.events, fermata_mult=Fraction(1))[2] for p in h.parts}
        in_range = total = 0
        for vi, p in enumerate(h.parts[1:], start=1):
            lo, hi = SATB[vi]
            for e in p.events:
                if e.kind == "note":
                    total += 1
                    in_range += int(lo <= e.midi <= hi)
        row = {"piece": num, "chords": n, "root_agree": root_ok / max(1, n), "function_agree": func_ok / max(1, n),
               "parallels_ours": len(ours.parallels), "parallels_bach": len(bach.parallels),
               "final_tonic": int(prog[-1]["roman"] in ("I", "i")), "penult_dominant": int(len(prog) > 1 and prog[-2]["roman"] in ("V", "V7")),
               "aligned": int(len(lens) == 1), "voices_in_range": in_range / max(1, total)}
        per.append(row)
        for k, v in row.items():
            if k != "piece":
                agg[k] += v
    N = max(1, len(per))
    out = {"pieces": len(per),
           "root_agreement_with_bach": round(agg["root_agree"] / N, 4),
           "function_agreement_with_bach": round(agg["function_agree"] / N, 4),
           "parallels_total": {"ours": int(agg["parallels_ours"]), "bach": int(agg["parallels_bach"])},
           "final_chord_tonic": round(agg["final_tonic"] / N, 4), "penultimate_dominant": round(agg["penult_dominant"] / N, 4),
           "bar_grid_aligned": round(agg["aligned"] / N, 4), "voices_in_satb_range": round(agg["voices_in_range"] / N, 4)}
    return out, per


def eval_embellishment(pieces):
    from omr.music.analysis import analyze
    from omr.music.arrange import embellish
    from omr.music.midi import Score, render_part
    from omr.music.timeline import build_timeline
    out = {}
    for style in ("baroque", "classical", "romantic", "folk", "jazz"):
        added = bars = kept = n_pieces = in_key = n_added_pitched = 0
        kinds = Counter()
        for num in pieces:
            sc = chorale(num)
            mel = Score(parts=[sc.parts[0]], tempo=80)
            an = analyze(build_timeline(mel, expand=False))
            e, applied = embellish(mel, 0, style, 0.6, seed=num, analysis=an)
            n_pieces += 1
            added += len(applied)
            kinds.update(a["kind"] for a in applied)
            bars += sum(1 for ev in mel.parts[0].events if ev.kind == "barline")
            kept += int(render_part(e.parts[0].events, fermata_mult=Fraction(1))[2] == render_part(mel.parts[0].events, fermata_mult=Fraction(1))[2])
            tl = build_timeline(e, expand=False)
            for nn in tl.notes:
                if nn.added and not nn.grace:
                    n_added_pitched += 1
                    k = an.keys[min(len(an.keys) - 1, nn.measure)] if an.keys else an.key
                    in_key += int(nn.pitch % 12 in k.pcs())
        out[style] = {"embellishments_per_bar": round(added / max(1, bars), 3), "rhythm_preserved": round(kept / max(1, n_pieces), 4),
                      "added_notes_in_key": round(in_key / max(1, n_added_pitched), 4), "kinds": dict(kinds.most_common())}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", type=int, default=21)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--learn-n", type=int, default=6, help="pieces used for the (slower) style-learning study")
    ap.add_argument("--out", default="output/addons/music_ai.json")
    ap.add_argument("--harmonic-rhythm", default="auto", choices=["auto", "bar"],
                    help="'bar' re-measures the half-bar / bar harmonic rhythm of the first harmoniser (ablation)")
    ap.add_argument("--only", default="", choices=["", "harmonisation", "embellishment", "learning"])
    ap.add_argument("--estimator", default="final", choices=["final", "v0"],
                    help="'v0' re-enables the first style estimator's two defects (design record D14 ablation)")
    args = ap.parse_args(argv)
    pieces = list(range(args.first, args.first + args.n))
    t0 = time.time()
    res = {"pieces": pieces, "harmonic_rhythm": args.harmonic_rhythm, "estimator": args.estimator}
    per_h, rows = [], []
    if args.only in ("", "harmonisation"):
        res["harmonisation"], per_h = eval_harmonisation(pieces, args.harmonic_rhythm)
        print("harmonisation", json.dumps(res["harmonisation"]))
    if args.only in ("", "embellishment"):
        res["embellishment"] = eval_embellishment(pieces)
        print("embellishment", json.dumps(res["embellishment"]))
    if args.only in ("", "learning"):
        res["style_learning"], rows = eval_learning(pieces[: args.learn_n], legacy=args.estimator == "v0")
        print("style_learning", json.dumps(res["style_learning"], indent=1))
    res["seconds"] = round(time.time() - t0, 1)
    res["per_piece_harmonisation"] = per_h
    res["style_learning_runs"] = rows
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)


if __name__ == "__main__":
    main()
