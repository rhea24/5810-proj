"""Benchmark M1: mixed-instrument sheets (staves of different clefs, a piano over two braced staves), read end to end.

    python scripts/eval_mixed_sheets.py --seed 51 --n 24 --configs before braces full --out output/eval_iter5b/m1_dev.json
"""
import argparse
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from omr import DEFAULT_CKPT, DEFAULT_TIE_RESCORING  # noqa: E402
from omr.data.synth import random_piece, render_pages  # noqa: E402
from omr.eval.evaluate_pages import _photo  # noqa: E402
from omr.eval.metrics import evaluate_sequences  # noqa: E402
from omr.inference.page import merge_part_tokens  # noqa: E402

spec = importlib.util.spec_from_file_location("h192_facts", os.path.join(ROOT, "scripts", "h192_facts.py"))
facts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(facts)

CORE = ("clef-", "keySignature-", "timeSignature-", "note-", "rest-", "gracenote-", "barline", "multirest-", "tie")
CONFIGS = {"before": {"OMR_BRACES": "0", "OMR_CLEF_CHECK": "0"},
           "braces": {"OMR_BRACES": "1", "OMR_CLEF_CHECK": "0"},
           "full": {"OMR_BRACES": "1", "OMR_CLEF_CHECK": "1"}}
PIANO = [("Piano", "Pno.", ("G", 2), 0, 0), ("Piano", "Pno.", ("F", 4), 0, 0)]
TREBLE = [("Violin", "Vln.", ("G", 2), 40, 0), ("Flute", "Fl.", ("G", 2), 73, 0), ("Oboe", "Ob.", ("G", 2), 68, 0),
          ("Clarinet in Bb", "Cl.", ("G", 2), 71, -2), ("Horn in F", "Hn.", ("G", 2), 60, -7),
          ("Soprano", "S.", ("G", 2), 52, 0)]
ALTO = [("Viola", "Vla.", ("C", 3), 41, 0)]
LOW = [("Violoncello", "Vc.", 42), ("Bassoon", "Bsn.", 70), ("Trombone", "Tbn.", 57)]


def low(rng, name=None):
    n, a, prog = next(x for x in LOW if x[0] == name) if name else rng.choice(LOW)
    return (n, a, ("C", 4) if rng.random() < 0.4 else ("F", 4), prog, 0)


def solo(rng):
    r = rng.random()
    if r < 0.45:
        return rng.choice(TREBLE)
    if r < 0.65:
        return ALTO[0]
    if r < 0.9:
        return low(rng)
    return ("Bass", "B.", ("F", 4), 52, 0)


def ensemble(rng):
    kind = rng.choices(["piano", "solo+piano", "trio", "quartet", "duo", "voices"], weights=[2, 4, 2, 2, 2, 1])[0]
    if kind == "piano":
        return kind, list(PIANO), 0
    if kind == "solo+piano":
        return kind, [solo(rng)] + list(PIANO), 1
    if kind == "trio":
        return kind, [TREBLE[0], ALTO[0], low(rng, "Violoncello")], None
    if kind == "quartet":
        return kind, [("Violin I", "Vln. I", ("G", 2), 40, 0), ("Violin II", "Vln. II", ("G", 2), 40, 0), ALTO[0],
                      low(rng, "Violoncello")], None
    if kind == "duo":
        a = solo(rng)
        b = solo(rng)
        while b[0] == a[0]:
            b = solo(rng)
        return kind, [a, b], None
    tenor = ("Tenor", "T.", ("C", 4) if rng.random() < 0.5 else ("G", 2), 52, 0)
    return kind, [("Soprano", "S.", ("G", 2), 52, 0), ("Alto", "A.", ("G", 2), 52, 0), tenor, ("Bass", "B.", ("F", 4), 52, 0)], None


def make_sheets(seed, n):
    rng = random.Random(seed)
    sheets = []
    for k in range(n):
        kind, insts, piano = ensemble(rng)
        piece = random_piece(rng, n_parts=len(insts), n_measures=rng.randint(8, 16), instruments=insts, keep_clef=True,
                             p_dynamics=0.3, p_artic=0.1, p_hairpin=0.1, p_slur=0.1, p_tempo=0.4)
        if piano is not None:
            piece.braces = [(piano, piano + 1)]
        pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.12), labels=True)
        sheets.append({"k": k, "kind": kind, "piano": piano, "parts": [(p.name, "".join(map(str, p.clef))) for p in piece.parts],
                       "pages": pages})
    return sheets


def core(toks):
    return [t for t in toks if t.startswith(CORE) and t != "keySignature-CM"]


def first_clef(toks):
    return next((t for t in toks if t.startswith("clef-")), None)


def match_staves(tr_pages, gt_pages, mode):
    pairs = []
    for page, g in zip(tr_pages, gt_pages):
        gts = sorted(g["staves"], key=lambda s: s["lines"][0])
        if mode == "clean":
            used = set()
            for s in page.staves:
                best, bd = None, 1e9
                for gi, gs in enumerate(gts):
                    if gi in used:
                        continue
                    d = float(np.mean(np.abs(np.array(s.lines) / page.scale - np.array(gs["lines"]))))
                    if d < bd:
                        best, bd = gi, d
                if best is not None and bd < 0.5 * gts[best]["spacing"]:
                    used.add(best)
                    pairs.append((s, gts[best]))
        elif len(page.staves) == len(gts):
            pairs += list(zip(sorted(page.staves, key=lambda s: s.top), gts))
    return pairs


def run(system, sheets, configs, photo_strength, seed):
    rng = random.Random(seed + 1000)
    random.seed(seed)
    np.random.seed(seed)
    imgs = {}
    for sh in sheets:
        imgs[(sh["k"], "clean")] = [pg["image"] for pg in sh["pages"]]
        imgs[(sh["k"], "photo")] = [_photo(cv2.copyMakeBorder(pg["image"], *(4 * [int(0.06 * pg["image"].shape[0])]),
                                                              cv2.BORDER_CONSTANT, value=255), photo_strength, rng)
                                    for pg in sh["pages"]]
    rows = []
    for cfg in configs:
        os.environ.update(CONFIGS[cfg])
        for sh in sheets:
            gt_parts = [core(merge_part_tokens([s["tokens"] for pg in sh["pages"] for s in sorted(pg["staves"], key=lambda s: s["system"])
                                                if s["part"] == pi])) for pi in range(len(sh["parts"]))]
            n_expected = len(sh["parts"]) - (1 if sh["piano"] is not None else 0)
            for mode in ("clean", "photo"):
                t0 = time.time()
                tr = system.transcribe(imgs[(sh["k"], mode)], deskew=(mode == "photo"), tempo=100, use_markings=False)
                summ = tr.summary()
                groups = summ.get("instrument_groups") or []
                n_inst = len(tr.instruments) - sum(len(g["parts"]) - 1 for g in groups)
                piano_ok = None
                if sh["piano"] is not None:
                    piano_ok = int(any(g["parts"] == [sh["piano"], sh["piano"] + 1] for g in groups))
                pairs = match_staves(tr.pages, sh["pages"], mode)
                staff = []
                for s, g in pairs:
                    pc, gc = first_clef(s.tokens), first_clef(g["tokens"])
                    cls = facts.classify([{"pred": core(s.tokens), "gt": core(g["tokens"])}])[0]
                    rec = {"part": g["part"], "gt_clef": gc, "pred_clef": pc, "pitch": cls.get("note_pitch", 0),
                           "notes": cls.get("notes", 0), "pred": core(s.tokens), "gt": core(g["tokens"])}
                    if s.clef_check is not None:
                        cc = dict(s.clef_check)
                        rec["clef_check"] = {k: v for k, v in cc.items() if k != "raw"}
                        rec["raw"] = cc.get("raw", [])
                    staff.append(rec)
                preds = [core(t) for t in tr.part_tokens]
                n = min(len(preds), len(gt_parts))
                pm = evaluate_sequences(preds[:n], gt_parts[:n]) if n else {"SER": 1.0, "NLA": 0.0}
                rows.append({"config": cfg, "sheet": sh["k"], "kind": sh["kind"], "mode": mode, "parts": sh["parts"],
                             "n_pages": len(sh["pages"]), "n_staves_gt": sum(len(pg["staves"]) for pg in sh["pages"]),
                             "n_instruments": n_inst, "n_instruments_expected": n_expected, "piano_grouped": piano_ok,
                             "parts_found": len(preds), "part_SER": pm["SER"], "part_NLA": pm.get("NLA"),
                             "staves": staff, "seconds": round(time.time() - t0, 1)})
                print(f"{cfg:6s} sheet {sh['k']:2d} {sh['kind']:10s} {mode:5s} instruments {n_inst}/{n_expected}"
                      f"{'' if piano_ok is None else ' piano ' + ('ok' if piano_ok else 'SPLIT')} staves {len(pairs)} "
                      f"clefs wrong {sum(1 for r in staff if r['pred_clef'] != r['gt_clef'])} pitch {sum(r['pitch'] for r in staff)} "
                      f"({time.time() - t0:.0f}s)", flush=True)
    return rows


def summarize(rows):
    out = {}
    for cfg in sorted({r["config"] for r in rows}):
        for mode in ("clean", "photo"):
            rs = [r for r in rows if r["config"] == cfg and r["mode"] == mode]
            if not rs:
                continue
            st = [s for r in rs for s in r["staves"]]
            by_clef = Counter(s["gt_clef"] for s in st)
            right = Counter(s["gt_clef"] for s in st if s["pred_clef"] == s["gt_clef"])
            pianos = [r for r in rs if r["piano_grouped"] is not None]
            seq = evaluate_sequences([s["pred"] for s in st], [s["gt"] for s in st]) if st else {}
            out[f"{cfg}/{mode}"] = {
                "sheets": len(rs), "staves_gt": sum(r["n_staves_gt"] for r in rs), "staves_matched": len(st),
                "instruments_right": sum(r["n_instruments"] == r["n_instruments_expected"] for r in rs),
                "pianos": len(pianos), "pianos_grouped": sum(r["piano_grouped"] for r in pianos),
                "clefs_right": sum(right.values()), "clefs_by_kind": {k: [right[k], v] for k, v in sorted(by_clef.items())},
                "note_pitch_errors": sum(s["pitch"] for s in st), "notes": sum(s["notes"] for s in st),
                "staff_SER": seq.get("SER"), "staff_NLA": seq.get("NLA"),
                "part_SER_mean": sum(r["part_SER"] for r in rs) / len(rs)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--tie-rescoring", default=DEFAULT_TIE_RESCORING)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--photo", type=float, default=0.8)
    ap.add_argument("--configs", nargs="+", default=["before", "braces", "full"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from omr.inference.full import OMRSystem
    t0 = time.time()
    sheets = make_sheets(args.seed, args.n)
    print(f"{len(sheets)} sheets generated ({time.time() - t0:.0f}s):", dict(Counter(s["kind"] for s in sheets)), flush=True)
    system = OMRSystem(args.ckpt, None, device=args.device, tie_rescoring=args.tie_rescoring)
    rows = run(system, sheets, args.configs, args.photo, args.seed)
    summ = summarize(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"seed": args.seed, "n": args.n, "photo": args.photo, "ckpt": args.ckpt, "tie_rescoring": args.tie_rescoring,
               "clef_tau": os.environ.get("OMR_CLEF_TAU", "0.9"), "clef_ckpt": os.environ.get("OMR_CLEF_CKPT", "runs/clef_v1/best.pt"),
               "summary": summ, "rows": rows, "seconds": time.time() - t0}, open(args.out, "w"))
    for k, v in summ.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if kk != "clefs_by_kind"}), v["clefs_by_kind"])


if __name__ == "__main__":
    main()
