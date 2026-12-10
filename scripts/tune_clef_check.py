"""Choose the clef check's settings on development data by replaying its records offline."""
import argparse
import importlib.util
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from omr.inference.clefs import apply, decide  # noqa: E402

spec = importlib.util.spec_from_file_location("h192_facts", os.path.join(ROOT, "scripts", "h192_facts.py"))
facts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(facts)
CORE = ("clef-", "keySignature-", "timeSignature-", "note-", "rest-", "gracenote-", "barline", "multirest-", "tie")
GRID = {"tau": [0.8, 0.85, 0.9, 0.95, 0.98, 2.0], "tau_heads": [0.0, 0.2, 0.3, 0.4, 0.5, 2.0], "min_heads": [3, 5, 8],
        "ratio": [2.0, 3.0, 5.0], "shift_notes": [True, False]}


def core(toks):
    return [t for t in toks if t.startswith(CORE) and t != "keySignature-CM"]


def first_clef(toks):
    return next((t for t in toks if t.startswith("clef-")), None)


def pitch(pred, gt):
    return facts.classify([{"pred": core(pred), "gt": core(gt)}])[0].get("note_pitch", 0)


def load(dev_dir):
    sets = {}
    for name in ("p1dev_clean", "p1dev_photo"):
        p = os.path.join(dev_dir, f"{name}_staves.json")
        if os.path.exists(p):
            items = [it for it in json.load(open(p))["items"] if "clef_check" in it]
            sets[name] = (len(items), [(it["clef_check"]["raw"], it["gt"], it["clef_check"]) for it in items
                                       if "note_votes" in it["clef_check"]])
    p = os.path.join(dev_dir, "m1dev_record.json")
    if os.path.exists(p):
        d = json.load(open(p))
        for mode in ("clean", "photo"):
            st = [s for r in d["rows"] if r["mode"] == mode and r["config"] == "full" for s in r["staves"] if "clef_check" in s]
            sets[f"m1dev_{mode}"] = (len(st), [(s["raw"], s["gt"], s["clef_check"]) for s in st if "note_votes" in s["clef_check"]])
    return sets


def replay(items, cfg):
    out = {"changed": 0, "by_heads": 0, "notes_moved": 0, "clefs_fixed": 0, "clefs_broken": 0, "pitch_delta": 0}
    for raw, gt, rec in items:
        why = decide(rec, cfg)
        if not why:
            continue
        new = apply(raw, rec, cfg["shift_notes"])
        out["changed"] += 1
        out["by_heads"] += int(why == "heads")
        out["notes_moved"] += sum(a != b for a, b in zip(raw, new)) - 1
        ok0, ok1 = first_clef(core(raw)) == first_clef(core(gt)), first_clef(core(new)) == first_clef(core(gt))
        out["clefs_fixed"] += int(ok1 and not ok0)
        out["clefs_broken"] += int(ok0 and not ok1)
        out["pitch_delta"] += pitch(new, gt) - pitch(raw, gt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="output/eval_iter5b/dev")
    ap.add_argument("--out", default="assets/recognizer/clef_check.json")
    ap.add_argument("--report", default="output/eval_iter5b/dev/tuning.json")
    args = ap.parse_args()
    sets = load(args.dev)
    reader = {k: {"staves": n, "disagreements": len(v),
                  "clefs_wrong_among_disagreements": sum(first_clef(core(r)) != first_clef(core(g)) for r, g, _ in v)}
              for k, (n, v) in sets.items()}
    grid = []
    for vals in itertools.product(*GRID.values()):
        cfg = dict(zip(GRID, vals))
        res = {k: replay(v, cfg) for k, (n, v) in sets.items()}
        grid.append({"cfg": cfg, "sets": res, "pitch_removed": -sum(r["pitch_delta"] for r in res.values()),
                     "clefs_net": sum(r["clefs_fixed"] - r["clefs_broken"] for r in res.values()),
                     "clefs_broken_clean": sum(r["clefs_broken"] for k, r in res.items() if k.endswith("clean"))})
    ok = [g for g in grid if g["clefs_broken_clean"] == 0]
    best = max(ok, key=lambda g: (g["pitch_removed"], g["clefs_net"], g["cfg"]["tau"], g["cfg"]["min_heads"],
                                  g["cfg"]["ratio"], -g["cfg"]["tau_heads"] if g["cfg"]["tau_heads"] <= 1 else -9))
    print("sets:", reader)
    top = sorted(ok, key=lambda g: (-g["pitch_removed"], -g["clefs_net"]))[:12]
    for g in top:
        print(g["cfg"], "pitch removed", g["pitch_removed"], "clefs net", g["clefs_net"],
              {k: (r["changed"], r["clefs_fixed"], r["clefs_broken"], r["pitch_delta"]) for k, r in g["sets"].items()})
    print("chosen:", best["cfg"], "pitch removed", best["pitch_removed"], "clefs net", best["clefs_net"])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(dict(best["cfg"], tuned_on=sorted(sets), classifier="runs/clef_v1/best.pt"), open(args.out, "w"), indent=1)
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    json.dump({"reader": reader, "chosen": best, "grid": grid}, open(args.report, "w"))


if __name__ == "__main__":
    main()
