"""The kinds of pitch errors the readers make, and the size of a staff step at the reader's input height."""
import argparse
import json
import os
import random
import re
import statistics
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from omr.eval.metrics import _split_note, align  # noqa: E402

LETTERS = "CDEFGAB"
CLEF_REF = {"G": ("G", 4), "F": ("F", 3), "C": ("C", 4)}


def diatonic(pitch: str):
    m = re.match(r"^(?:g:)?([A-G])([#b]*)(-?\d+)$", pitch)
    if not m:
        return None
    return LETTERS.index(m.group(1)) + 7 * int(m.group(3))


def bottom_line(clef_tok: str):
    m = re.match(r"^clef-([GFC])(\d)$", clef_tok)
    if not m:
        return None
    letter, octave = CLEF_REF[m.group(1)]
    return LETTERS.index(letter) + 7 * octave - 2 * (int(m.group(2)) - 1)


def classify(items):
    c = Counter()
    by_clef = Counter()
    for it in items:
        pred, gt = it["pred"], it["gt"]
        clef = next((t for t in gt if t.startswith("clef-")), None)
        base = bottom_line(clef) if clef else None
        pn = [t for t in pred if t.startswith("note-") or t.startswith("gracenote-")]
        gn = [t for t in gt if t.startswith("note-") or t.startswith("gracenote-")]
        c["notes"] += sum(1 for t in gn if t.startswith("note-"))
        c["grace"] += sum(1 for t in gn if t.startswith("gracenote-"))
        for i, j in align(pn, gn):
            pp, pd = _split_note(pn[i])
            gp, gd = _split_note(gn[j])
            if pp == gp or pd != gd:
                continue
            kind = "grace" if gn[j].startswith("gracenote-") else "note"
            a, b = diatonic(pp), diatonic(gp)
            if a is None or b is None:
                c[f"{kind}_pitch_unparsed"] += 1
                continue
            dist = abs(a - b)
            c[f"{kind}_pitch"] += 1
            c[f"{kind}_pitch_{'accidental' if dist == 0 else 'one_step' if dist == 1 else 'two_plus'}"] += 1
            if base is not None:
                pos = b - base
                if pos <= -2 or pos >= 10:
                    c[f"{kind}_pitch_on_ledger"] += 1
                    if dist == 1:
                        c[f"{kind}_pitch_one_step_on_ledger"] += 1
            if kind == "note":
                by_clef[clef or "?"] += 1
    common = sum(v for k, v in by_clef.items() if k in ("clef-G2", "clef-F4"))
    c["note_pitch_common_clef_G2_F4"] = common
    c["note_pitch_other_clefs"] = sum(by_clef.values()) - common
    return dict(c), dict(by_clef.most_common())


def staff_step_px(n=300, seed=0, height=128):
    import cv2
    index = {e["id"]: e for e in json.load(open("data/primus_index.json"))}
    ids = json.load(open("data/primus_split.json"))["test"]
    random.Random(seed).shuffle(ids)
    spacings = []
    for sid in ids[:n]:
        img = cv2.imread(os.path.join("data", index[sid]["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        ink = (img < 128).mean(axis=1)
        rows = [r for r, v in enumerate(ink) if v > 0.5]
        lines, cur = [], []
        for r in rows:
            if cur and r - cur[-1] > 1:
                lines.append(sum(cur) / len(cur)); cur = []
            cur.append(r)
        if cur:
            lines.append(sum(cur) / len(cur))
        if len(lines) != 5:
            continue
        gaps = [b - a for a, b in zip(lines, lines[1:])]
        spacings.append(statistics.median(gaps) * height / img.shape[0])
    return {"staves_measured": len(spacings), "staff_space_px_at_128": {
        "median": round(statistics.median(spacings), 2), "p10": round(sorted(spacings)[len(spacings) // 10], 2),
        "p90": round(sorted(spacings)[len(spacings) * 9 // 10], 2)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="output/eval_v5h192/facts_before.json")
    ap.add_argument("--dumps", nargs="*", default=[
        "v3_S1=output/postproc/v3_primus_test_preds.json",
        "v5_S1=output/eval_v5/primus_test_preds.json",
        "v5_P1=output/eval_v5/pages_clean_staves.json",
        "v5_P2=output/eval_v5/corpus_clean_staves.json"])
    ap.add_argument("--no-geometry", action="store_true")
    args = ap.parse_args()
    out = {"what": __doc__.strip().splitlines()[0], "dumps": {}}
    for spec in args.dumps:
        name, path = spec.split("=", 1)
        d = json.load(open(path))
        counts, clefs = classify(d["items"])
        out["dumps"][name] = {"path": path, "staves": len(d["items"]), "counts": counts, "note_pitch_errors_by_clef": clefs}
        n = counts.get("note_pitch", 0)
        print(f"{name}: note pitch errors {n} (one step {counts.get('note_pitch_one_step', 0)}, accidental only "
              f"{counts.get('note_pitch_accidental', 0)}, 2+ {counts.get('note_pitch_two_plus', 0)}; on ledger lines "
              f"{counts.get('note_pitch_on_ledger', 0)}; other clefs {counts.get('note_pitch_other_clefs', 0)}) | grace pitch "
              f"{counts.get('grace_pitch', 0)} (one step {counts.get('grace_pitch_one_step', 0)})")
    if not args.no_geometry:
        out["geometry"] = staff_step_px()
        print("geometry:", out["geometry"])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
