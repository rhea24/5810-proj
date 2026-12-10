"""D52: the bar check and the bar repair on typed violin pages (T2-V), page by page.

    python scripts/bar_repair_eval.py --tag d52_stack_tchaik --set tchaik35 --pages 52 61 70 \
        --skeleton assets/benchmarks/tchaik35_t2_test.skeleton.json \
        --typings "assets/benchmarks/tchaik35_t2_test_p0*.json" [--repair] [--tau 4] --out output/bar_check/x.json
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import violin_eval as V  # noqa: E402
from omr.music.bar_check import TUPLET_RATIOS, check_bars, summary  # noqa: E402
from omr.music.bar_repair import posteriors_by_token, repair_part  # noqa: E402
from omr.music.semantic import parse_token  # noqa: E402

TUP = {3: Fraction(2, 3), 6: Fraction(2, 3), 5: Fraction(4, 5), 2: Fraction(3, 2), 4: Fraction(3, 4)}


def staff_order(page):
    if page.get("parts") and len(page["parts"]) == 1:
        return list(page["parts"][0])
    return sorted(range(len(page["staves"])), key=lambda k: page["staves"][k]["lines"][0])


def repaired_staves(page, metre, do_repair, tau, max_changes, steps, triplet_cost=None, value_margin=None):
    """Per staff, its tokens after the part-level repair, and the part's check / repair report."""
    order = staff_order(page)
    sts = [page["staves"][k] for k in order]
    toks = [st["tokens"] for st in sts]
    out = {k: list(page["staves"][k]["tokens"]) for k in order}
    flat = [t for tl in toks for t in tl]
    if not do_repair:
        return out, {"before": summary(check_bars(flat, metre))}
    posts = [posteriors_by_token(st["tokens"], st["x_positions"], st.get("value_posteriors", [])) for st in sts]
    kw = {} if triplet_cost is None else {"triplet_cost": triplet_cost}
    if value_margin is not None:
        kw["value_margin"] = value_margin
    new, rep = repair_part(toks, posts, metre, tau=tau, max_changes=max_changes, steps=steps, **kw)
    for k, lst in zip(order, new):
        out[k] = [t for t, _ in lst]
    return out, {k: v for k, v in rep.items() if k != "edits"}


def typed_positions(tsys):
    out = []
    for bi, b in enumerate(tsys.get("bars", [])):
        for o in b.get("onsets", []):
            if o.get("heads") and not o.get("grace") and "rest" not in o:
                out.append((bi, float(o.get("beat") or 0.0)))
    return out


def read_positions(tokens):
    out, bar, pos, ratio, left, started = [], 0, Fraction(0), Fraction(1), 0, False
    for tok in tokens:
        ev = parse_token(tok)
        if ev.kind == "barline":
            if started:
                bar += 1
                pos = Fraction(0)
        elif ev.kind == "tuplet":
            if ev.value == "start":
                ratio, left = TUPLET_RATIOS.get(ev.count or 3, Fraction(2, 3)), ev.count or 3
            else:
                ratio, left = Fraction(1), 0
        elif ev.kind in ("note", "rest") and ev.duration is not None:
            started = True
            if ev.kind == "note":
                out.append((bar, float(pos)))
            pos += ev.duration * ratio
            if left:
                left -= 1
                if left == 0:
                    ratio = Fraction(1)
        elif ev.kind == "multirest":
            started = True
    return out


def note_outcomes(T, tsys, toks):
    R = V.read_events(toks)
    tpos, rpos = typed_positions(tsys), read_positions(toks)
    tn = {i: q for q, i in enumerate([i for i, e in enumerate(T) if e["k"] == "note"])}
    rn = {j: q for q, j in enumerate([j for j, e in enumerate(R) if e["k"] == "note"])}
    out = {}
    for i, j in V.align(T, R):
        if T[i]["k"] == "note" and R[j]["k"] == "note":
            tp = tpos[tn[i]] if tn[i] < len(tpos) else None
            rp = rpos[rn[j]] if rn[j] < len(rpos) else None
            out[i] = (T[i]["d"] == R[j]["d"], bool(tp and rp and tp[0] == rp[0] and abs(tp[1] - rp[1]) < 0.02))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", required=True, help="key of assets/benchmarks/violin_metres.json")
    ap.add_argument("--pages", type=int, nargs="+", required=True)
    ap.add_argument("--skeleton", nargs="+", required=True)
    ap.add_argument("--typings", nargs="+", required=True)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--max-changes", type=int, default=None)
    ap.add_argument("--steps", default="metre,joint", help="D52b's default; D52's was metre,split,tuplets,values")
    ap.add_argument("--triplet-cost", type=float, default=None)
    ap.add_argument("--value-margin", type=float, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from omr.music import bar_repair as BR
    tau = BR.TAU if args.tau is None else args.tau
    mc = BR.MAX_CHANGES if args.max_changes is None else args.max_changes
    metres = json.load(open(os.path.join(ROOT, "assets/benchmarks/violin_metres.json"), encoding="utf-8"))[args.set]
    skel = {}
    for p in args.skeleton:
        skel.update(json.load(open(os.path.join(ROOT, p), encoding="utf-8"))["pages"])
    typ = {}
    for pat in args.typings:
        for f in glob.glob(os.path.join(ROOT, pat)):
            t = json.load(open(f, encoding="utf-8"))
            if t.get("page") and "systems" in t:
                typ[t["page"]] = t
    C = Counter()
    pages_out = {}
    reports = {}
    bar_before, bar_after = Counter(), Counter()
    for n in args.pages:
        key = f"p{n:03d}"
        page = json.load(open(os.path.join(ROOT, "output", "violin_eval", "reads", args.tag, f"{key}.json"), encoding="utf-8"))
        m = metres.get(key)
        staves, rep = repaired_staves(page, tuple(m) if m else None, args.repair, tau, mc, tuple(args.steps.split(",")), args.triplet_cost, args.value_margin)
        base_staves, _ = repaired_staves(page, tuple(m) if m else None, False, tau, mc, ())
        reports[key] = rep
        bar_before.update({"checked": rep["before"]["checked"], "failing": rep["before"]["failing"]})
        if "after" in rep:
            bar_after.update({"checked": rep["after"]["checked"], "failing": rep["after"]["failing"]})
        pc = Counter()
        if key in typ:
            for tsys in typ[key]["systems"]:
                ss = skel[key]["systems"][tsys["system"]]
                k = None
                best = 1e9
                for kk, st in enumerate(page["staves"]):
                    d = sum(abs(a / page.get("scale", 1.0) - b) for a, b in zip(st["lines"], ss["lines"])) / 5.0
                    if d < best:
                        k, best = kk, d
                if best >= 0.5 * ss["spacing"]:
                    k = None
                toks = staves.get(k, []) if k is not None else []
                T = V.truth_events(tsys)
                base_out = note_outcomes(T, tsys, base_staves.get(k, []) if k is not None else [])
                rep_out = note_outcomes(T, tsys, toks)
                for i in base_out.keys() | rep_out.keys():
                    b0, r0 = base_out.get(i, (False, False)), rep_out.get(i, (False, False))
                    for name, q in (("value", 0), ("onset", 1)):
                        if not b0[q] and r0[q]:
                            pc[f"{name}_fixed"] += 1
                        elif b0[q] and not r0[q]:
                            pc[f"{name}_broken"] += 1
                R = V.read_events(toks)
                tpos = typed_positions(tsys)
                rpos = read_positions(toks)
                tn = [i for i, e in enumerate(T) if e["k"] == "note"]
                rn = [j for j, e in enumerate(R) if e["k"] == "note"]
                tni = {i: q for q, i in enumerate(tn)}
                rni = {j: q for q, j in enumerate(rn)}
                pairs = V.align(T, R)
                pc["truth_notes"] += len(tn)
                pc["read_notes"] += len(rn)
                pc["chord_typed"] += sum(len(e["heads"]) - 1 for e in T if e["k"] == "note")
                pc["chord_read"] += sum(len(e["heads"]) - 1 for e in R if e["k"] == "note")
                pc["hollow_typed"] += sum(1 for e in T if e["k"] == "note" and (e["d"] or "").rstrip(".") in ("half", "whole"))
                for i, j in pairs:
                    a, b = T[i], R[j]
                    if a["k"] == "note" and b["k"] == "note":
                        pm, dm = a["m"] is not None and a["m"] == b["m"], a["d"] == b["d"]
                        pc["paired"] += 1; pc["pitch_ok"] += pm; pc["dur_ok"] += dm; pc["both_ok"] += pm and dm
                        th = Counter(V.midi(h) for h in a["heads"][1:])
                        rh = Counter(V.midi(h) for h in b["heads"][1:])
                        pc["chord_hit"] += sum((th & rh).values())
                        if len(a["heads"]) > 1:
                            pc["stacks_paired"] += 1
                            pc["stacks_exact"] += pm and th == rh
                        if (a["d"] or "").rstrip(".") in ("half", "whole"):
                            pc["hollow_ok"] += dm
                        if V.ledger_lines(a["p"]) >= 3:
                            pc["high_paired"] += 1
                            pc["high_pitch_ok"] += pm
                        tp = tpos[tni[i]] if tni[i] < len(tpos) else None
                        rp = rpos[rni[j]] if rni[j] < len(rpos) else None
                        if tp and rp and tp[0] == rp[0] and abs(tp[1] - rp[1]) < 0.02:
                            pc["onset_ok"] += 1
        C.update(pc)
        pages_out[key] = summ(pc)
    out = {"tag": args.tag, "repair": args.repair, "tau": tau, "max_changes": mc, "steps": args.steps,
           "all": summ(C), "pages": pages_out,
           "bar_check": {"before": dict(bar_before), "after": dict(bar_after),
                         "pass_before": rate(bar_before), "pass_after": rate(bar_after) if bar_after else None},
           "repairs": {k: {"counts": v.get("counts"), "actions": v.get("actions")} for k, v in reports.items()}}
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, args.out), "w", encoding="utf-8"), indent=1)
    a = out["all"]
    tot = Counter()
    for v in reports.values():
        tot.update(v.get("counts") or {})
    print(f"{args.tag} repair={args.repair} tau={tau}: F1 {a['note_f1']} values {a['dur_acc']} pitch {a['pitch_acc']} "
          f"onsets {a['onset_acc']} chords {a['chord_tones']['recall']}/{a['chord_tones']['precision']} hollow {a['hollow']['recall']} high {a['high_pitch']['acc']} (fixed/broken values {a['values_fixed_broken']}, onsets {a['onsets_fixed_broken']}) | bars pass {out['bar_check']['pass_before']} -> {out['bar_check']['pass_after']} | {dict(tot)}")
    return 0


def rate(c):
    return round(1 - c["failing"] / c["checked"], 4) if c.get("checked") else None


def summ(c):
    p = c["paired"]
    prec = c["both_ok"] / c["read_notes"] if c["read_notes"] else 0.0
    rec = c["both_ok"] / c["truth_notes"] if c["truth_notes"] else 0.0
    return {"counts": {k: int(v) for k, v in c.items()},
            "truth_notes": c["truth_notes"], "read_notes": c["read_notes"], "paired": p,
            "pitch_acc": round(c["pitch_ok"] / p, 4) if p else None, "dur_acc": round(c["dur_ok"] / p, 4) if p else None,
            "onset_acc": round(c["onset_ok"] / p, 4) if p else None,
            "values_fixed_broken": [c["value_fixed"], c["value_broken"]], "onsets_fixed_broken": [c["onset_fixed"], c["onset_broken"]],
            "chord_tones": {"typed": c["chord_typed"], "read": c["chord_read"], "hit": c["chord_hit"],
                            "recall": round(c["chord_hit"] / c["chord_typed"], 4) if c["chord_typed"] else None,
                            "precision": round(c["chord_hit"] / c["chord_read"], 4) if c["chord_read"] else None,
                            "stacks_exact": [c["stacks_exact"], c["stacks_paired"]]},
            "hollow": {"typed": c["hollow_typed"], "read_right": c["hollow_ok"],
                       "recall": round(c["hollow_ok"] / c["hollow_typed"], 4) if c["hollow_typed"] else None},
            "high_pitch": {"paired": c["high_paired"], "acc": round(c["high_pitch_ok"] / c["high_paired"], 4) if c["high_paired"] else None},
            "note_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}


if __name__ == "__main__":
    sys.exit(main())
