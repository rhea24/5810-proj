"""D48: score the bar-carried accidentals (omr/inference/accidentals.py) on the concerto's piano staves.

    python scripts/d48_eval.py truth
    python scripts/d44_piano_eval.py read --tag d48test_v10p --ckpt runs/crnn_v10p/epoch_2.pt --tie assets/recognizer/tie_rescoring_v9.json --pages 29 32 35 42 44 48 51 65 71 72 73 88 95 97
    python scripts/d48_eval.py score --tag d48test_v10p [--carry] --out output/d48/test_base.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
TRUTH = "assets/benchmarks/rach2_piano_c2t2.json"
PAGES = [29, 32, 35, 42, 44, 48, 51, 65, 71, 72, 73, 88, 95, 97]


def truth(args):
    merged = None
    for t in "GHIJKLM":
        d = json.load(open(os.path.join(ROOT, f"assets/benchmarks/rach2_piano_t2_train2.typing_{t}.json"), encoding="utf-8"))
        if merged is None:
            merged = dict(d)
            merged["pages"] = {}
            merged["name"] = ("D48 - the concerto's piano staves on the fourteen D45 training pages, typed under protocol T2 "
                              "(one typist per page)")
            merged["role"] = "test (D48)"
            merged["typing"] = {"typists": {}, "reconciled_by": None,
                                "note": "single typings: the D45 training typings G..M, not reconciled"}
        for k, v in d["pages"].items():
            merged["pages"][k] = v
            merged["typing"]["typists"][k] = t
    tmp = os.path.join(ROOT, "output", "d48", "train2_merged.json")
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    json.dump(merged, open(tmp, "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "piano_t2_labels.py"), "truth", "--typing",
                    os.path.relpath(tmp, ROOT), "--out", TRUTH], cwd=ROOT, check=True)
    print(sorted(merged["pages"]))


SHARPS, FLATS = "FCGDAEB", "BEADGCF"
PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
RX = re.compile(r"^([A-G])(##|#|bb|b|n)?(-?\d)$")


def head_classes(truth_page, run_page, counts):
    from eval_chords import match_staff, read_onsets
    from omr.eval.metrics import align_bars
    scale = run_page.get("scale", 1.0)
    for system in truth_page["systems"]:
        for role in ("upper", "lower"):
            ts = system["staves"][role]
            rs, _ = match_staff(run_page, ts["lines"], ts["spacing"])
            if rs is None:
                continue
            onsets = read_onsets(rs["tokens"], [x / scale for x in rs["x_positions"]], ts["bars"])
            k = int(ts.get("key") or 0)
            for bi, bar in enumerate(ts["bars"]):
                g_on = [o for o in bar["onsets"] if o.get("midi")]
                p_on = [o for o in onsets if o["bar"] == bi]
                if not g_on or not p_on:
                    continue
                pairs = {j: i for i, j in align_bars([Counter(o["pitches"]) for o in p_on], [Counter(o["midi"]) for o in g_on])}
                in_force = {}
                for j, o in enumerate(g_on):
                    names = o.get("spelled") or []
                    if len(names) != len(o["midi"]):
                        continue
                    for name, m in zip(names, o["midi"]):
                        mm = RX.match(name)
                        if not mm:
                            continue
                        letter, octv = mm.group(1), int(mm.group(3))
                        alter = m - (12 * (octv + 1) + PC[letter])
                        kd = 1 if (k > 0 and letter in SHARPS[:k]) else (-1 if (k < 0 and letter in FLATS[:-k]) else 0)
                        prev = in_force.get((letter, octv))
                        cls = ("key" if alter == kd else "printed") if prev is None else \
                              ("printed" if alter != prev else ("carried" if alter != kd else "key"))
                        in_force[(letter, octv)] = alter
                        if j in pairs:
                            counts[cls]["n"] += 1
                            counts[cls]["hit"] += int(m in set(p_on[pairs[j]]["pitches"]))


def score(args):
    import cv2
    import omr.inference.chord_snap as cs
    from omr.inference.accidentals import carry_accidentals
    from omr.inference.page import _aligned_after_snap
    d = os.path.join(ROOT, "output", "d44", "reads", args.tag)
    T = json.load(open(os.path.join(ROOT, TRUTH), encoding="utf-8"))
    name = f"{args.tag}_snap{'_carry' if args.carry else ''}"
    rows, counts, changed = {}, {c: Counter() for c in ("key", "printed", "carried")}, 0
    for pg in args.pages:
        page = json.load(open(os.path.join(d, f"p{pg:03d}_page.json")))
        b = cv2.imread(os.path.join(d, f"p{pg:03d}_binary.png"), cv2.IMREAD_GRAYSCALE)
        for s in page["staves"]:
            if any(t.startswith("chord-") for t in s["tokens"]):
                ot, ox, oc = s["tokens"], s["x_positions"], s["confidences"]
                s["tokens"] = cs.snap_staff(ot, ox, b, s["lines"], s["spacing"])
                s["x_positions"], s["confidences"] = _aligned_after_snap(ot, ox, oc, s["tokens"])
            if args.carry:
                s["tokens"], n = carry_accidentals(s["tokens"], s["x_positions"], b, s["lines"], s["spacing"])
                changed += n
        run = os.path.join(d, f"run_{name}_p{pg:03d}.json")
        json.dump({"pages": [page]}, open(run, "w"))
        res = os.path.join(d, f"c2_{name}_p{pg:03d}.json")
        p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts/eval_chords.py"), "c2", "--truth", TRUTH, "--run", f"{run}:{pg}",
                            "--pages", f"p{pg:03d}", "--allow-unreconciled", "--out", res], cwd=ROOT, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(res):
            print(p.stdout[-800:], p.stderr[-800:])
            raise SystemExit(f"scoring page {pg} failed")
        r = json.load(open(res, encoding="utf-8"))["pages"].get(f"p{pg:03d}", {})
        rows[pg] = {k: r.get(k) for k in ("bar_pitch_f1", "top_note_acc", "chord_recall", "chord_precision")}
        head_classes(T["pages"][f"p{pg:03d}"], page, counts)
    mean = sum((r["bar_pitch_f1"] or 0) for r in rows.values()) / len(rows)
    cls = {c: {"heads": v["n"], "read_right": round(v["hit"] / max(1, v["n"]), 4)} for c, v in counts.items()}
    out = {"tag": args.tag, "carry": bool(args.carry), "heads_changed": changed, "pages": rows, "mean_bar_pitch_f1": mean,
           "head_classes": cls, "truth": TRUTH}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w"), indent=1)
    print(f"{name}: mean bar F1 {mean:.4f}; heads changed {changed}; classes {cls}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("truth")
    s = sub.add_parser("score")
    s.add_argument("--tag", required=True)
    s.add_argument("--pages", type=int, nargs="+", default=PAGES)
    s.add_argument("--carry", action="store_true")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    return truth(args) if args.cmd == "truth" else score(args)


if __name__ == "__main__":
    sys.exit(main())
