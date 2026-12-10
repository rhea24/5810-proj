"""Classify why read bars fail the bar-length check, against the typed (T2-V) bar each one covers.

    python scripts/bar_check_diag.py --score output/mendelssohn64_v12v/score.json \
        --skeletons assets/benchmarks/mendel64_t2_dev.skeleton.json assets/benchmarks/mendel64_t2_train.skeleton.json \
        --typings "output/violin_t2/typings/mendel_p*.json" --out output/bar_check/mendel_v12v_diag.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from omr.music.bar_check import check_bars, summary  # noqa: E402
from omr.music.semantic import DURATIONS, parse_token  # noqa: E402

TUP = {3: Fraction(2, 3), 6: Fraction(2, 3), 5: Fraction(4, 5), 2: Fraction(3, 2), 4: Fraction(3, 4)}


def typed_value(d):
    if not d:
        return None
    base = d.rstrip(".")
    if base not in DURATIONS:
        return None
    v, add = DURATIONS[base], DURATIONS[base]
    for _ in range(len(d) - len(base)):
        add /= 2
        v += add
    return v


def typed_bar(bar):
    length, n, tup, vals = Fraction(0), 0, False, []
    for o in bar.get("onsets", []):
        if o.get("grace"):
            continue
        if "rest" in o:
            r = o["rest"]
            if isinstance(r, dict) or isinstance(o.get("multirest"), int):
                return None, 0, False, []
            v = typed_value(r)
            t = None
        elif o.get("heads"):
            h = o["heads"][0]
            v = typed_value(h.get("d"))
            t = h.get("tuplet")
        else:
            continue
        if v is None:
            continue
        if t:
            tup = True
            v = v * TUP.get(int(t), Fraction(2, 3))
        length += v
        n += 1
        vals.append(v)
    return length, n, tup, vals


def match_staff(page_staves, lines, spacing):
    best, bd = None, 1e9
    for k, s in enumerate(page_staves):
        d = sum(abs(a - b) for a, b in zip(s["lines"], lines)) / 5.0
        if d < bd:
            best, bd = k, d
    return best if bd < 0.5 * spacing else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--score", required=True)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--skeletons", nargs="+", required=True)
    ap.add_argument("--typings", nargs="+", required=True)
    ap.add_argument("--page-offset", type=int, default=1, help="score page index + this = the typed page number")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sc = json.load(open(os.path.join(ROOT, args.score), encoding="utf-8"))
    toks, origins = sc["part_tokens"][args.part], sc["part_origins"][args.part]
    bars = check_bars(toks)
    skel = {}
    for p in args.skeletons:
        skel.update(json.load(open(os.path.join(ROOT, p), encoding="utf-8"))["pages"])
    typ = {}
    for pat in args.typings:
        for f in glob.glob(os.path.join(ROOT, pat)):
            t = json.load(open(f, encoding="utf-8"))
            if "systems" in t and t.get("page") in skel:
                typ[t["page"]] = t
    sys_of = {}
    for key, t in typ.items():
        pi = int(key[1:]) - args.page_offset
        if pi >= len(sc["pages"]):
            continue
        staves = sc["pages"][pi]["staves"]
        for ts in t["systems"]:
            ss = skel[key]["systems"][ts["system"]]
            k = match_staff(staves, ss["lines"], ss["spacing"])
            if k is not None:
                sys_of[(pi, k)] = (key, ts)
    by_staff = defaultdict(list)
    for b in bars:
        o = next((origins[i] for i in b.timed if origins[i] is not None), None)
        if o is not None:
            by_staff[(o[0], o[1])].append(b)
    causes = Counter()
    examples = defaultdict(list)
    covered = Counter()
    truth_reg = Counter()
    for (pi, k), bl in sorted(by_staff.items()):
        if (pi, k) not in sys_of:
            for b in bl:
                if b.fails:
                    causes["unmatched"] += 1
            continue
        key, ts = sys_of[(pi, k)]
        tb = [typed_bar(x) for x in ts["bars"]]
        for b in bl:
            covered[b.status] += 1
        for x in tb:
            if x[0] is not None and bl and bl[0].expected is not None:
                truth_reg["fills" if x[0] == bl[0].expected else "does_not_fill"] += 1
        same_count = len(bl) == len(tb)
        for j, b in enumerate(bl):
            if not b.fails:
                continue
            if not same_count:
                c = "barlines"
            else:
                t_len, t_n, t_tup, t_vals = tb[j]
                r_vals = [parse_token(toks[i]).duration * r for i, r in zip(b.timed, b.ratios)]
                r_tup = any(r != 1 for r in b.ratios)
                if t_len is None or t_len != b.expected:
                    c = "truth_irregular"
                elif t_tup != r_tup:
                    c = "tuplet"
                elif len(r_vals) < t_n:
                    c = "notes_missing"
                elif len(r_vals) > t_n:
                    c = "notes_extra"
                else:
                    ratios = {rv / tv for rv, tv in zip(r_vals, t_vals) if tv}
                    c = "value_uniform" if len(ratios) == 1 else "value_some"
            causes[c] += 1
            if len(examples[c]) < 6:
                examples[c].append({"page": pi + args.page_offset, "staff": k, "system": ts["system"], "bar": b.index,
                                    "length": str(b.length), "expected": str(b.expected),
                                    "read": [toks[i] for i in range(b.start, b.end)][:24]})
    out = {"score": args.score, "summary": summary(bars), "typed_pages": sorted(typ), "read_bars_on_typed_staves": dict(covered),
           "typed_bars_fill_metre": dict(truth_reg), "failing_bar_causes": dict(causes.most_common()), "examples": examples}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "examples"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
