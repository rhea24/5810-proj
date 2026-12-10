"""Two reads of the same page sets side by side, with paired bootstrap intervals over pages.

    python scripts/final_iters/compare.py <base dir> <new dir> <set> [<set> ...] [--out file.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def opening(tokens, kind):
    for t in tokens:
        if t.startswith(kind + "-"):
            return t.split("-", 1)[1]
        if t.startswith(("note-", "rest-", "barline", "multirest", "gracenote")):
            break
    return "CM" if kind == "keySignature" else ""


def describe(d, stem):
    items = C.load_dump(os.path.join(d, stem + "_staves.json"))
    t = C.totals(items)
    out = dict(C.summary(os.path.join(d, stem + ".json")))
    out.update({k: int(t[k]) for k in ("staves", "tokens", "errors", "note_pitch", "acc_only", "fermata_missed", "fermata_invented",
                                       "duration", "exact")})
    out["wrong_opening_key"] = sum(1 for it in items if opening(it["pred"], "keySignature") != opening(it["gt"], "keySignature"))
    out["wrong_opening_clef"] = sum(1 for it in items if opening(it["pred"], "clef") != opening(it["gt"], "clef"))
    return out, items


def compare(base, new, stem):
    a, ia = describe(base, stem)
    b, ib = describe(new, stem)
    res = {"base": a, "new": b}
    if ia and ib and "page" in ia[0] and "page" in ib[0]:
        res["SER_change_points"] = C.paired_bootstrap(C.per_page(ia), C.per_page(ib))
        res["note_pitch_change"] = C.paired_bootstrap(C.per_page(ia, field="note_pitch"), C.per_page(ib, field="note_pitch"), rate=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("new")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {"base": a.base, "new": a.new, "sets": {}}
    for stem in a.sets:
        r = compare(a.base, a.new, stem)
        res["sets"][stem] = r
        x, y = r["base"], r["new"]
        line = (f"{stem:14s} recall {x['staff_recall']:.4f}->{y['staff_recall']:.4f} SER {x['SER_pct']:.3f}->{y['SER_pct']:.3f} "
                f"errors {x['errors']}->{y['errors']} pitch {x['note_pitch']}->{y['note_pitch']} (acc-only {x['acc_only']}->{y['acc_only']}) "
                f"wrong key {x['wrong_opening_key']}->{y['wrong_opening_key']} exact {x['exact']}->{y['exact']}")
        if "SER_change_points" in r:
            line += f" | SER change {r['SER_change_points']['diff']:+.3f} CI {r['SER_change_points']['ci95']} pitch CI {r['note_pitch_change']['ci95']}"
        print(line)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
