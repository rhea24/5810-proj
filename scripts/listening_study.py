"""Listening study kit: builds blind A/B pairs from held-out chorales and analyses the returned rating sheets.

    python scripts/listening_study.py make --n 6
    python scripts/listening_study.py analyse --ratings output/addons/listening_study/ratings.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROTOCOL = """# Listening study - protocol (10 minutes per participant)

You will hear {n_pairs} pairs of short clips (about a minute each). In every pair the two clips are the same piece of
music; one of them was produced by our system, the other is the reference. You do not know which is which.

For each pair, in `ratings.csv`:
* `preferred`: A, B or same;
* `rating_A`, `rating_B`: how musical does each clip sound, 1 (mechanical / wrong) to 5 (a convincing performance);
* `comment`: anything you noticed (timing, dynamics, harmony, wrong notes).

Please rate every pair, listen to each clip once (twice at most), and do not discuss with other participants until
you have handed in the sheet. Enter one row per pair with your participant id in the first column.

Pairs of type `performance` compare two renderings of the same notes; pairs of type `harmonisation` compare two
four-part settings of the same melody. Clips: `clip_<pair>_A.wav` / `clip_<pair>_B.wav` (`.mid` next to them).

Analysis: `python scripts/listening_study.py analyse --out <this folder> --ratings ratings.csv` reports, per type, how
often the system's clip was preferred (with a two-sided sign test) and the mean rating difference.
"""


def chorale(num):
    from music21.corpus import chorales
    from omr.music.convert import score_from_music21
    s = next(iter(chorales.Iterator(num, num, numberingSystem="riemenschneider", returnType="stream")))
    return score_from_music21(s)


def render(score, perf, tl, midi_path, wav_path, soundfont):
    from omr.music.audio import render_midi_soundfont, score_to_wav
    from omr.music.timeline import write_performance_midi
    write_performance_midi(tl, perf, midi_path, markers=False)
    try:
        render_midi_soundfont(midi_path, wav_path, soundfont)
        return "soundfont"
    except Exception:
        score_to_wav(score, wav_path)
        return "builtin (literal only)"


def make(args):
    from omr.music.arrange import harmonize
    from omr.music.audio import find_soundfont
    from omr.music.midi import Score
    from omr.music.performance import perform
    from omr.music.timeline import build_timeline, literal_performance
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    soundfont = find_soundfont(args.soundfont)
    pairs, key = [], {}
    k = 0
    for num in range(args.first, args.first + args.n):
        try:
            sc = chorale(num)
        except Exception as e:
            print("skip", num, e)
            continue
        sc.tempo = args.tempo
        tl = build_timeline(sc)
        clips = {"system": (sc, perform(tl, args.style), tl), "reference": (sc, literal_performance(tl), tl)}
        for kind, items in (("performance", clips), ("harmonisation", None)):
            if kind == "harmonisation":
                mel = Score(parts=[sc.parts[0]], tempo=args.tempo)
                h, _ = harmonize(mel, 0, "chorale")
                h.tempo = args.tempo
                tl_h = build_timeline(h)
                items = {"system": (h, literal_performance(tl_h), tl_h), "reference": (sc, literal_performance(tl), tl)}
            k += 1
            pid = f"{k:02d}"
            order = ["system", "reference"]
            rng.shuffle(order)
            files = {}
            for letter, who in zip("AB", order):
                s_, p_, t_ = items[who]
                midi = os.path.join(args.out, f"clip_{pid}_{letter}.mid")
                wav = os.path.join(args.out, f"clip_{pid}_{letter}.wav")
                engine = render(s_, p_, t_, midi, wav, soundfont)
                files[letter] = {"midi": os.path.basename(midi), "wav": os.path.basename(wav), "engine": engine}
            pairs.append({"pair": pid, "type": kind, "chorale": num, "seconds": round(float(tl.length) * 60.0 / args.tempo, 1), **{f"clip_{L}": files[L]["wav"] for L in "AB"}})
            key[pid] = {"type": kind, "chorale": num, "system": "A" if order[0] == "system" else "B", "files": files}
            print(f"pair {pid} {kind:13s} chorale {num}: {files['A']['engine']}")
    with open(os.path.join(args.out, "pairs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pair", "type", "chorale", "seconds", "clip_A", "clip_B"])
        w.writeheader(); w.writerows(pairs)
    with open(os.path.join(args.out, "ratings_template.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant", "pair", "preferred", "rating_A", "rating_B", "comment"])
        for p in pairs:
            w.writerow(["", p["pair"], "", "", "", ""])
    json.dump({"seed": args.seed, "style": args.style, "tempo": args.tempo, "soundfont": soundfont, "pairs": key},
              open(os.path.join(args.out, "key.json"), "w"), indent=1)
    with open(os.path.join(args.out, "PROTOCOL.md"), "w", encoding="utf-8") as f:
        f.write(PROTOCOL.format(n_pairs=len(pairs)))
    print(f"wrote {len(pairs)} pairs to {args.out} (key.json is the answer key - keep it from participants)")


def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def analyse(args):
    key = json.load(open(os.path.join(args.out, "key.json")))["pairs"]
    rows = list(csv.DictReader(open(args.ratings, newline="", encoding="utf-8")))
    rows = [r for r in rows if r.get("pair") in key and (r.get("preferred") or r.get("rating_A"))]
    out = {}
    for kind in sorted({v["type"] for v in key.values()}):
        wins = losses = ties = 0
        diffs = []
        for r in rows:
            k = key[r["pair"]]
            if k["type"] != kind:
                continue
            sysl, refl = k["system"], ("B" if k["system"] == "A" else "A")
            pref = (r.get("preferred") or "").strip().upper()
            if pref == sysl:
                wins += 1
            elif pref == refl:
                losses += 1
            elif pref:
                ties += 1
            try:
                diffs.append(float(r[f"rating_{sysl}"]) - float(r[f"rating_{refl}"]))
            except (TypeError, ValueError):
                pass
        mean = sum(diffs) / len(diffs) if diffs else None
        sd = (sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5 if diffs and len(diffs) > 1 else None
        out[kind] = {"ratings": wins + losses + ties, "system_preferred": wins, "reference_preferred": losses, "same": ties,
                     "sign_test_p": sign_test(wins, losses), "mean_rating_difference_system_minus_reference": mean,
                     "rating_difference_sd": sd, "n_rating_pairs": len(diffs)}
        print(f"{kind}: {wins + losses + ties} ratings - system preferred {wins}, reference {losses}, same {ties} (sign test p = {out[kind]['sign_test_p']:.3f}); "
              f"mean rating difference {mean if mean is None else round(mean, 2)} (n = {len(diffs)})")
    json.dump({"ratings_file": args.ratings, "participants": len({r.get('participant') for r in rows}), "results": out},
              open(os.path.join(args.out, "results.json"), "w"), indent=1)
    print("wrote", os.path.join(args.out, "results.json"))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="output/addons/listening_study")
    m.add_argument("--n", type=int, default=6, help="number of chorales (two pairs each)")
    m.add_argument("--first", type=int, default=21, help="first Riemenschneider number (21-40 = the held-out set M2)")
    m.add_argument("--style", default="natural")
    m.add_argument("--tempo", type=int, default=80)
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("--soundfont", default="")
    a = sub.add_parser("analyse")
    a.add_argument("--out", default="output/addons/listening_study")
    a.add_argument("--ratings", required=True)
    args = ap.parse_args(argv)
    (make if args.cmd == "make" else analyse)(args)


if __name__ == "__main__":
    main()
