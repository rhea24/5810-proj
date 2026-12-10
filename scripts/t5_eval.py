"""Read Tchaikovsky 5 pages and score the page analysis and the staff-to-instrument assignment against the truth.

    OMR_PAGE_TILT=1 OMR_PAGE_TRUE_LEFT=1 python scripts/t5_eval.py --pages 9-16 --mode slots --out output/d46/heldout_slots.json
    python scripts/t5_eval.py --pages 9-16 --mode base --out output/d46/heldout_base.json
"""
import argparse
import json
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from t5_slots_eval import MAP, fam_of_truth  # noqa: E402

NAME_FAM = [("flute", "flute"), ("piccolo", "piccolo"), ("oboe", "oboe"), ("english", "english horn"),
            ("bass clarinet", "bass clarinet"), ("clarinet", "clarinet"), ("contrabassoon", "contrabassoon"),
            ("bassoon", "bassoon"), ("horn", "horn"), ("trumpet", "trumpet"), ("trombone", "trombone"), ("tuba", "tuba"),
            ("timpani", "timpani"), ("violin", "violin"), ("viola", "viola"), ("cello", "cello"),
            ("contrabass", "contrabass"), ("piano", "piano"), ("harp", "harp")]


def name_family(name):
    n = (name or "").lower()
    for k, f in NAME_FAM:
        if k in n:
            return f
    return n


def match(truth, got_slot, got_fam):
    if truth == "Vc/Kb":
        return got_slot in ("Vc", "Kb"), got_fam in ("cello", "contrabass")
    return got_slot == truth, got_fam == fam_of_truth(truth)


def parse_pages(spec):
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--mode", choices=["slots", "base"], required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--truth", default="assets/benchmarks/tchaik5_systems.json")
    args = ap.parse_args()
    T = json.load(open(os.path.join(ROOT, args.truth), encoding="utf-8"))["pages"]
    pages_n = parse_pages(args.pages)
    imgs = [cv2.imread(os.path.join(ROOT, f"data/scores/tchaik5/pages/p{k:03d}.png"), cv2.IMREAD_GRAYSCALE) for k in pages_n]
    from omr.inference.full import OMRSystem
    system = OMRSystem(os.path.join(ROOT, "runs/crnn_v8/best.pt"), None, device=args.device,
                       tie_rescoring=os.path.join(ROOT, "assets/recognizer/tie_rescoring_v8.json"))
    if args.mode == "slots":
        os.environ["OMR_SLOTS"] = "1"
    tr = system.transcribe(imgs, use_markings=False, condensed="on", detect_tempo_marks=False)
    rep = tr.symphony or {}
    names = [g.name for g in tr.instruments]
    keys = [g.text for g in tr.instruments]
    layout_rows, n = [], 0
    slot_ok = fam_ok = 0
    sys_rows = []
    for idx, k in enumerate(pages_n):
        pg = tr.pages[idx]
        by = {}
        for i, s in enumerate(pg.staves):
            by.setdefault(s.system, []).append(i)
        order = sorted(by, key=lambda q: min(pg.staves[i].top for i in by[q]))
        got = [len(by[q]) for q in order]
        want = [len(s) for s in T[str(k)]]
        layout_rows.append({"page": k, "got": got, "truth": want, "exact": got == want})
        asg = {a["system"]: a for a in rep.get("assignments", []) if a["page"] == idx}
        for si, truth in enumerate(T[str(k)]):
            n += len(truth)
            if si >= len(order) or len(by[order[si]]) != len(truth):
                sys_rows.append({"page": k, "system": si, "truth": truth, "got": None})
                continue
            a = asg.get(order[si])
            if a is None:
                sys_rows.append({"page": k, "system": si, "truth": truth, "got": None})
                continue
            if args.mode == "slots":
                got_slots = [MAP.get(keys[r], keys[r]) for r in a["roster"]]
                got_fams = [name_family(names[r]) for r in a["roster"]]
            else:
                got_slots = [names[r] if 0 <= r < len(names) else None for r in a["roster"]]
                got_fams = [name_family(x) for x in got_slots]
            for t, gs, gf in zip(truth, got_slots, got_fams):
                so, fo = match(t, gs, gf)
                slot_ok += so
                fam_ok += fo
            sys_rows.append({"page": k, "system": si, "truth": truth, "got": got_slots, "families": got_fams})
    out = {"mode": args.mode, "pages": pages_n, "truth": args.truth,
           "env": {k: os.environ.get(k) for k in ("OMR_PAGE_TILT", "OMR_PAGE_TRUE_LEFT", "OMR_SLOTS", "OMR_SKEW_REFINE",
                                                   "OMR_PAGE_BODY_LEFT", "OMR_TEMPO_GLYPH_DROP")},
           "layout": layout_rows, "layout_exact_pages": sum(r["exact"] for r in layout_rows), "staves": n,
           "slot_right": slot_ok, "family_right": fam_ok, "slot_frac": slot_ok / max(1, n), "family_frac": fam_ok / max(1, n),
           "systems": sys_rows, "parts": names}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"{args.mode}: layout exact {out['layout_exact_pages']} of {len(pages_n)} pages; staves {n}: family right {fam_ok} "
          f"({out['family_frac']:.3f}), slot right {slot_ok} ({out['slot_frac']:.3f}); parts {len(names)}")


if __name__ == "__main__":
    main()
