"""D37 chord benchmarks: C1 (rendered chordal pages) and C2 (the concerto's piano staves), plus the C1 manifest.

    python scripts/eval_chords.py c1 --set synth-test --ckpt runs/crnn_v8/best.pt --device cpu --out output/d37/c1_synth_test_v8.json
    python scripts/eval_chords.py c2 --run output/rach2/v8_d36b_p1_8/score.json:1 --out output/d37/c2_v8.json --allow-unreconciled
    python scripts/eval_chords.py manifest
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from omr.data.synth import CLEF_BOTTOM, STEPS  # noqa: E402
from omr.eval.metrics import align_bars, chord_cell, chord_tone_cells, token_bar_pitch_f1  # noqa: E402
from omr.music.semantic import pitch_to_midi  # noqa: E402

C1_SETS = {"synth-test": "data/synth_chords_test/meta.json", "synth-dev": "data/synth_chords_dev/meta.json",
           "real": "data/corpus_chords_test/meta.json"}
TRUTH = "assets/benchmarks/rach2_piano_chords.json"
MANIFEST = "assets/benchmarks/c1_chords.json"
CROP_SP = 3.5          # spacings beyond the staff; further out a head is cropped


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ratio(a, b):
    return round(a / b, 4) if b else None


def c1(args):
    from omr.eval import evaluate_pages
    meta = args.meta or C1_SETS[args.set]
    n = args.n or len(json.load(open(os.path.join(ROOT, meta))))
    tmp = tempfile.mkdtemp(prefix="c1_")
    res_path, dump_path = os.path.join(tmp, "res.json"), os.path.join(tmp, "staves.json")
    argv = ["--meta", meta, "--ckpt", args.ckpt, "--n", str(n), "--seed", str(args.seed), "--ignore-tokens", "keySignature-CM",
            "--out", res_path, "--dump-staves", dump_path]
    if args.device:
        argv += ["--device", args.device]
    if args.tie_rescoring:
        argv += ["--tie-rescoring", args.tie_rescoring]
    if args.photo:
        argv += ["--photo", str(args.photo)]
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        evaluate_pages.main(argv)
    finally:
        os.chdir(cwd)
    res = json.load(open(res_path))
    items = json.load(open(dump_path))["items"]
    preds, gts = [it["pred"] for it in items], [it["gt"] for it in items]
    cells = chord_tone_cells(preds, gts)
    table = {k: {"n_gt": v["n_gt"], "recall": ratio(v["tp_recall"], v["n_gt"]), "n_pred": v["n_pred"],
                 "precision": ratio(v["tp_precision"], v["n_pred"])} for k, v in cells.items()}
    big_hollow = cells.get("4+xhalf+", {"n_gt": 0, "tp_recall": 0, "n_pred": 0, "tp_precision": 0})
    chordal = [(p, g) for p, g in zip(preds, gts) if any(t.startswith("chord-") for t in g)]
    f1s = [token_bar_pitch_f1(p, g)[0] for p, g in chordal]
    out = {"benchmark": "C1", "set": args.set or meta, "meta": meta, "meta_sha256": sha256(os.path.join(ROOT, meta)),
           "ckpt": args.ckpt, "tie_rescoring": args.tie_rescoring or "default", "device": args.device, "photo": args.photo, "seed": args.seed,
           "pages": res["pages"], "staves_matched": len(items), "staff_recall": res["staff_recall"],
           "official": {k: res["staff_level"].get(k) for k in ("SER", "PA", "RA", "NLA", "n_notes", "chord_recall", "chord_precision",
                                                              "n_chord_gt", "n_chord_pred", "SER_orderfree", "chord_errors",
                                                              "chord_errors_orderfree", "chord_order_errors", "bar_pitch_f1", "bars_realigned")},
           "staff_kinds": res.get("staff_kinds"), "staff_categories_chord": (res.get("staff_categories") or {}).get("chord"),
           "cells": table,
           "cell_4plus_hollow": {"n_gt": big_hollow["n_gt"], "recall": ratio(big_hollow["tp_recall"], big_hollow["n_gt"]),
                                 "n_pred": big_hollow["n_pred"], "precision": ratio(big_hollow["tp_precision"], big_hollow["n_pred"])},
           "chordal_staves": {"n": len(chordal), "mean_bar_pitch_f1": ratio(sum(f1s), len(f1s))},
           "sec_per_page": res["sec_per_page"], "created": dt.datetime.now().isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    o = out["official"]
    print(f"C1 {out['set']}: {out['pages']} pages, {out['staves_matched']} staves; SER {o['SER']}, chord recall {o['chord_recall']} "
          f"({o['n_chord_gt']} truth tones), precision {o['chord_precision']} ({o['n_chord_pred']} emitted); order-free SER {o['SER_orderfree']}; "
          f"bar pitch F1 {o['bar_pitch_f1']} (chordal staves {out['chordal_staves']['mean_bar_pitch_f1']}); "
          f"(>= 4, half/whole) recall {out['cell_4plus_hollow']['recall']} of {out['cell_4plus_hollow']['n_gt']}")
    for k, v in table.items():
        print(f"   {k:>10}: recall {v['recall']} of {v['n_gt']:5d}   precision {v['precision']} of {v['n_pred']}")
    print("->", args.out)


def spelled_outside(spelled, clef):
    step, octv = spelled[0], int(spelled[-1])
    d = octv * 7 + STEPS.index(step)
    k = d - CLEF_BOTTOM[(clef[0], int(clef[1]))]
    if k < 0:
        return -k / 2.0
    if k > 8:
        return (k - 8) / 2.0
    return 0.0


def read_onsets(tokens, xs, bars):
    """The read onsets of one staff assigned to the truth's bars by x: [{bar, x, main, pitches}]."""
    out = []
    held = set()
    pending_tie = False
    cur = None
    for tok, x in zip(tokens, xs):
        if tok == "tie":
            pending_tie = True
            continue
        if tok.startswith("note-"):
            m = pitch_to_midi(tok.split("-", 1)[1].split("_", 1)[0])
            bar = next((i for i, b in enumerate(bars) if b["x0"] <= x < b["x1"]), None)
            if bar is None:
                bar = 0 if x < bars[0]["x0"] else len(bars) - 1
            continuing = pending_tie and m in held
            pending_tie = False
            cur = {"bar": bar, "x": int(x), "main": m, "pitches": [] if continuing else [m], "held": set(held) if continuing else set(),
                   "continuation": continuing}
            held = set(held) if continuing else set()
            if m is not None:
                held.add(m)
            out.append(cur)
        elif tok.startswith("chord-"):
            m = pitch_to_midi(tok.split("-", 1)[1])
            if cur is not None and m is not None:
                if not (cur["continuation"] and m in cur["held"]):
                    cur["pitches"].append(m)
                held.add(m)
        elif tok.startswith(("rest-", "multirest-", "gracenote-", "barline")):
            cur = None
            pending_tie = False
    return [o for o in out if o["pitches"]]


def score_staff(truth_staff, run_staff, scale):
    bars = truth_staff["bars"]
    onsets = read_onsets(run_staff["tokens"], [x / scale for x in run_staff["x_positions"]], bars) if run_staff else []
    agg = Counter()
    bar_rows = []
    pred_bar_pitches, gt_bar_pitches, gt_bar_pitches_in = Counter(), Counter(), Counter()
    for bi, bar in enumerate(bars):
        clef = bar.get("clef", truth_staff.get("clef", "G2"))
        g_on = [o for o in bar["onsets"] if o.get("midi")]
        p_on = [o for o in onsets if o["bar"] == bi]
        g_sets = [Counter(o["midi"]) for o in g_on]
        p_sets = [Counter(o["pitches"]) for o in p_on]
        pairs = align_bars(p_sets, g_sets) if p_sets and g_sets else []
        row = Counter()
        row["truth_onsets"] = len(g_on)
        row["read_onsets"] = len(p_on)
        row["aligned"] = len(pairs)
        row["truth_pitches"] = sum(len(o["midi"]) for o in g_on)
        row["truth_chord_tones"] = sum(len(o["midi"]) - 1 for o in g_on)
        row["read_chord_tokens"] = sum(len(o["pitches"]) - 1 for o in p_on)
        in_crop = []
        for o in g_on:
            sp_names = o.get("spelled") or []
            flags = [spelled_outside(s, o.get("clef", clef)) <= CROP_SP for s in sp_names] if len(sp_names) == len(o["midi"]) else [True] * len(o["midi"])
            in_crop.append(flags)
        row["truth_pitches_in_crop"] = sum(sum(f) for f in in_crop)
        row["truth_chord_tones_in_crop"] = sum(max(0, sum(f[1:]) if len(f) > 1 else 0) for o, f in zip(g_on, in_crop))
        for i, j in pairs:
            P, G = p_sets[i], g_sets[j]
            both = sum((P & G).values())
            top = max(G.elements())
            main = p_on[i]["main"]
            row["top_hits"] += int(top in P)
            row["onset_hits"] += int(both > 0)
            row["chord_tp_recall"] += max(0, both - int(main in G))
            row["chord_tp_precision"] += max(0, both - int(main in G))
            Gi = Counter(m for m, f in zip(g_on[j]["midi"], in_crop[j]) if f)
            if Gi:
                both_i = sum((P & Gi).values())
                top_i = max(Gi.elements())
                row["chord_tp_recall_in_crop"] += max(0, both_i - int(main in Gi))
                row["top_hits_in_crop"] += int(top_i in P)
        row["truth_onsets_in_crop"] = sum(1 for f in in_crop if any(f))
        for o in g_on:
            for m in o["midi"]:
                gt_bar_pitches[(bi, m)] += 1
        for o, f in zip(g_on, in_crop):
            for m, keep in zip(o["midi"], f):
                if keep:
                    gt_bar_pitches_in[(bi, m)] += 1
        for o in p_on:
            for m in o["pitches"]:
                pred_bar_pitches[(bi, m)] += 1
        agg.update(row)
        bar_rows.append({"bar": bar.get("bar", bi + 1), **{k: int(v) for k, v in row.items()},
                         "chord_recall": ratio(row["chord_tp_recall"], row["truth_chord_tones"]),
                         "bar_pitch_f1": f1_of(Counter({k: v for k, v in pred_bar_pitches.items() if k[0] == bi}),
                                               Counter({k: v for k, v in gt_bar_pitches.items() if k[0] == bi}))})
    return {"counts": {k: int(v) for k, v in agg.items()}, "bars": bar_rows,
            "pred_bar_pitches": pred_bar_pitches, "gt_bar_pitches": gt_bar_pitches, "gt_bar_pitches_in_crop": gt_bar_pitches_in,
            "read_onsets": [{"bar": o["bar"] + 1, "x": o["x"], "pitches": o["pitches"]} for o in onsets]}


def f1_of(pc, gc):
    tp = sum((pc & gc).values())
    p = tp / max(1, sum(pc.values()))
    r = tp / max(1, sum(gc.values()))
    return round(2 * p * r / max(1e-9, p + r), 4)


def summarise(counts, pred_bp, gt_bp, gt_bp_in):
    c = Counter(counts)
    return {"truth_onsets": c["truth_onsets"], "read_onsets": c["read_onsets"], "aligned": c["aligned"],
            "truth_pitches": c["truth_pitches"], "truth_chord_tones": c["truth_chord_tones"], "read_chord_tokens": c["read_chord_tokens"],
            "chord_recall": ratio(c["chord_tp_recall"], c["truth_chord_tones"]),
            "chord_precision": ratio(c["chord_tp_precision"], c["read_chord_tokens"]),
            "top_note_acc": ratio(c["top_hits"], c["truth_onsets"]), "onset_recall": ratio(c["onset_hits"], c["truth_onsets"]),
            "bar_pitch_f1": f1_of(pred_bp, gt_bp),
            "in_crop": {"truth_pitches": c["truth_pitches_in_crop"], "truth_chord_tones": c["truth_chord_tones_in_crop"],
                        "chord_recall": ratio(c["chord_tp_recall_in_crop"], c["truth_chord_tones_in_crop"]),
                        "top_note_acc": ratio(c["top_hits_in_crop"], c["truth_onsets_in_crop"]),
                        "bar_pitch_f1": f1_of(pred_bp, gt_bp_in)}}


def match_staff(run_page, lines, spacing):
    best, best_d = None, 1e9
    scale = run_page.get("scale", 1.0)
    for s in run_page["staves"]:
        d = sum(abs(a / scale - b) for a, b in zip(s["lines"], lines)) / 5.0
        if d < best_d:
            best, best_d = s, d
    return (best, best_d) if best is not None and best_d < 0.5 * spacing else (None, best_d)


def c2(args):
    truth_path = os.path.join(ROOT, args.truth)
    truth = json.load(open(truth_path, encoding="utf-8"))
    digest = sha256(truth_path)
    reconciled = truth.get("typing", {}).get("reconciled_by")
    if not reconciled and not args.allow_unreconciled:
        print(f"refusing: {args.truth} has no 'typing.reconciled_by' (the second typing is not reconciled); "
              f"--allow-unreconciled is for the base reader's own read and dry runs")
        return 2
    runs = {}
    for spec in args.run:
        path, first = spec.rsplit(":", 1)
        runs[path] = int(first)
    pages_out = {}
    for path, first in runs.items():
        run = json.load(open(os.path.join(ROOT, path), encoding="utf-8"))
        for k, run_page in enumerate(run["pages"]):
            key = f"p{first + k:03d}"
            if key not in truth["pages"] or (args.pages and key not in args.pages):
                continue
            tp = truth["pages"][key]
            page_counts = Counter()
            pbp, gbp, gbpi = Counter(), Counter(), Counter()
            staves_out = []
            for si, system in enumerate(tp["systems"]):
                for role in ("upper", "lower"):
                    ts = system["staves"][role]
                    rs, dist = match_staff(run_page, ts["lines"], ts["spacing"])
                    r = score_staff(ts, rs, run_page.get("scale", 1.0))
                    tag = f"s{system['system']}_{role}"
                    for (b, m), v in r["pred_bar_pitches"].items():
                        pbp[(tag, b, m)] += v
                    for (b, m), v in r["gt_bar_pitches"].items():
                        gbp[(tag, b, m)] += v
                    for (b, m), v in r["gt_bar_pitches_in_crop"].items():
                        gbpi[(tag, b, m)] += v
                    page_counts.update(r["counts"])
                    staves_out.append({"system": system["system"], "role": role, "truth_lines": ts["lines"],
                                       "run_staff_lines": rs["lines"] if rs else None, "line_distance": round(dist, 2), "matched": rs is not None,
                                       **summarise(r["counts"], r["pred_bar_pitches"], r["gt_bar_pitches"], r["gt_bar_pitches_in_crop"]),
                                       "bars": r["bars"], "read_onsets": r["read_onsets"] if args.verbose else None})
            pages_out[key] = {"run": path, "run_page_index": k, "role": "development" if key in truth.get("split", {}).get("development", []) else "held_out",
                              **summarise(page_counts, pbp, gbp, gbpi), "staves": staves_out,
                              "bars_with_both_staves_f1_ge_0_6": bars_both_staves(staves_out, 0.6)}
    out = {"benchmark": "C2", "truth": args.truth, "truth_sha256": digest, "reconciled_by": reconciled, "runs": runs,
           "created": dt.datetime.now().isoformat(timespec="seconds"), "pages": pages_out}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    for key, p in pages_out.items():
        print(f"C2 {key} ({p['role']}): onsets {p['truth_onsets']} truth / {p['read_onsets']} read; chord-tone recall {p['chord_recall']} "
              f"of {p['truth_chord_tones']}, precision {p['chord_precision']} of {p['read_chord_tokens']}; top-note acc {p['top_note_acc']}; "
              f"bar pitch F1 {p['bar_pitch_f1']} (in-crop {p['in_crop']['bar_pitch_f1']}); bars with both staves F1 >= 0.6: {p['bars_with_both_staves_f1_ge_0_6']}")
        for s in p["staves"]:
            print(f"   s{s['system']} {s['role']:5}: matched {s['matched']} (d {s['line_distance']}); chord recall {s['chord_recall']} / precision {s['chord_precision']}; "
                  f"top {s['top_note_acc']}; bar F1 {s['bar_pitch_f1']}; per bar F1 {[b['bar_pitch_f1'] for b in s['bars']]}")
    print("->", args.out)
    return 0


def bars_both_staves(staves_out, thr):
    by = collections.defaultdict(dict)
    for s in staves_out:
        for b in s["bars"]:
            by[(s["system"], b["bar"])][s["role"]] = b["bar_pitch_f1"]
    return sum(1 for v in by.values() if len(v) == 2 and min(v.values()) >= thr)


def manifest(args):
    from make_page_crops import stacks_of
    sets = {}
    for name, meta_rel in C1_SETS.items():
        meta_path = os.path.join(ROOT, meta_rel)
        if not os.path.exists(meta_path):
            sets[name] = {"missing": meta_rel}
            continue
        meta = json.load(open(meta_path))
        cells = Counter()
        per_source = collections.defaultdict(Counter)
        staves = chordal = 0
        for e in meta:
            src = e.get("source", "synthetic")
            for s in e["staves"]:
                staves += 1
                has = False
                for pitch, dur, chord in stacks_of(s["tokens"]):
                    if chord:
                        has = True
                        c = chord_cell(f"note-{pitch}_{dur}", len(chord))
                        cells[c] += len(chord)
                        per_source[src][c] += len(chord)
                chordal += int(has)
        windows = sorted({(e.get("source", ""), tuple(e.get("window", []))) for e in meta if "window" in e})
        sets[name] = {"meta": meta_rel, "meta_sha256": sha256(meta_path), "pages": len(meta), "staves": staves, "chordal_staves": chordal,
                      "chord_tones": sum(cells.values()), "tones_by_cell": dict(sorted(cells.items())),
                      "cell_4plus_hollow": cells.get("4+xhalf+", 0),
                      "sources": sorted({e.get("source", "synthetic") for e in meta}),
                      "windows": [{"source": s, "bars": list(w)} for s, w in windows] if windows else None,
                      "tones_by_source": {k: dict(sorted(v.items())) for k, v in sorted(per_source.items())} if windows else None}
    out = {"name": "C1 - chordal pages rendered with exact truth (D37)", "created": dt.date.today().isoformat(),
           "truth": "the same MeasureEv.tokens() that writes P1 / P2 truth: chord-<pitch> tokens after the main (top) note, top-down; "
                    "chordified homorhythmic voices (omr.data.corpus, D37 stage 2), tuplet-free windows of supported bars",
           "cells": "stack size (main note + tones: 2 / 3 / 4+) x column density of the main note's written value "
                    "(16th: sixteenth and shorter; 8th; quarter; half+: half and whole, the hollow stacks)",
           "synth": {"generator": "scripts/gen_synthetic.py pages --p-chord 0.35 --grand-staff-frac 0.6 --n 30 --workers 6 (chunk seeds = seed * 1000003 + start; "
                                  "pages sorted by file name, the first 40 kept, the rest deleted)",
                     "test_seed": 71, "dev_seed": 72,
                     "note": "seed 71 is the reserved test seed (read once per rule); seed 72 the development set for epoch choice and thresholds; "
                             "training seeds 0 / 5 / 6, other test seeds 11 / 12 / 61"},
           "real": {"render": "scripts/render_corpus.py --chords --only-keys <keys> --seed 71 --pages-per-window 2: the seven keyboard / chordal works with "
                              "--max-windows 8 --min-chords 4 --min-measures 2, then beethoven/opus18no4 with --max-windows 1 --min-chords 40 --min-measures 4 "
                              "(its first window with >= 40 chord tones: bars 1-17)",
                    "held_out_keys": "assets/benchmarks/c1_real_keys.txt (qualified piece keys, excluded from every chord training render; "
                                     "P2's 80 pieces excluded by piece key; bwv846 is P2's)",
                    "cell_4plus_hollow_requirement": {"required": 300, "note": "see pool_census"}},
           "pool_census": {"date": "2026-11-03",
                           "question": "which works of the local music21 corpus, not in P2, not in the v8 training render (data/corpus_pages_train) and not in the "
                                       "D37 chord training render (data/corpus_chords_v9), carry (>= 4 tones, half / whole) stacks under the stage-2 conversion "
                                       "(homorhythmic chordify, register A1-F6, tuplet-free windows)?",
                           "result": "every Monteverdi madrigal realisation (49 works) and every Riemenschneider chorale realisation (20) is already used "
                                     "(P2 19 + 6, v8 train 27 + 13, chord train 30 + 14); of the 44 remaining free chordal works scanned (Beethoven / Haydn / Mozart "
                                     "quartets, Schoenberg op. 19 no. 6, Schumann, Verdi, Webern, Beach, Corelli, Johnson, Lusitano) the cell holds 6 tones in all "
                                     "(mozart/k156/movement3); the eight C1-real works hold 3. The cell cannot reach 300 real tones from this corpus: the "
                                     "(>= 4, half / whole) floor of clause (a) therefore reads the C1-synth test cell (seed 71: 565 tones) and the real cell is "
                                     "reported, not ruled - recorded here before any run (scratchpad census: pool_census2.py / census_c1_real.py)."},
           "sets": sets}
    path = os.path.join(ROOT, MANIFEST)
    json.dump(out, open(path, "w", encoding="utf-8"), indent=1)
    for name, s in sets.items():
        if "pages" in s:
            print(f"{name}: {s['pages']} pages, {s['staves']} staves ({s['chordal_staves']} chordal), {s['chord_tones']} chord tones, "
                  f"(>= 4, half/whole) {s['cell_4plus_hollow']}; cells {s['tones_by_cell']}")
    print("->", MANIFEST)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("c1")
    a.add_argument("--set", choices=sorted(C1_SETS))
    a.add_argument("--meta", default="")
    a.add_argument("--ckpt", default="runs/crnn_v8/best.pt")
    a.add_argument("--tie-rescoring", default="")
    a.add_argument("--device", default=None)
    a.add_argument("--n", type=int, default=0, help="pages (0 = all)")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--photo", type=float, default=0.0)
    a.add_argument("--out", required=True)
    b = sub.add_parser("c2")
    b.add_argument("--truth", default=TRUTH)
    b.add_argument("--run", action="append", required=True, help="score.json:FIRST_PRINTED_PAGE (repeatable)")
    b.add_argument("--pages", nargs="*", default=None)
    b.add_argument("--out", required=True)
    b.add_argument("--allow-unreconciled", action="store_true")
    b.add_argument("--verbose", action="store_true", help="keep every read onset in the JSON")
    sub.add_parser("manifest")
    args = ap.parse_args()
    if args.cmd == "c1":
        if not (args.set or args.meta):
            ap.error("c1 needs --set or --meta")
        c1(args)
    elif args.cmd == "c2":
        sys.exit(c2(args))
    else:
        manifest(args)


if __name__ == "__main__":
    main()
