"""Iteration 6: fermatas, with the mark detector as a second opinion on the reader.

    python scripts/final_iters/it6_fermata.py dev      # choose the fusion setting on the development pages
    python scripts/final_iters/it6_fermata.py test     # apply the chosen setting to P1 / P2
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import common as C  # noqa: E402
from omr.eval.metrics import align  # noqa: E402
from omr.inference.fermata import HOLDERS, assign_by_side, fuse  # noqa: E402

OUT = "output/final_iters/it6"
T = "output/final_iters"
IGNORE = {"keySignature-CM"}
DEV = {"synth clean": f"{T}/dev2/synth_clean_staves.json", "synth photo": f"{T}/dev2/synth_photo_staves.json",
       "real clean": f"{T}/dev/real_clean_staves.json", "real photo": f"{T}/dev/real_photo_staves.json"}
TEST = {"P2 clean": f"{T}/test/corpus_clean_staves.json", "P2 photo": f"{T}/test/corpus_photo_staves.json",
        "P1 clean": f"{T}/test/pages_clean_staves.json", "P1 photo": f"{T}/test/pages_photo_staves.json"}
NONE = {"assign": "none"}
# the full pipeline's rule (dynamics.associate_markings), 0.45 = the detector's fermata threshold
LEGACY = {"assign": "nearest", "mode": "add", "t_add": 0.45, "t_rm": None, "reach": 1e9}
GRID = [NONE] + [{"assign": a, "mode": "add", "t_add": ta, "t_rm": None, "reach": r}
                 for a in ("nearest", "side") for ta in (0.2, 0.3, 0.5, 0.7) for r in (1.0, 1.5, 2.5, 1e9)] + \
       [{"assign": a, "mode": "arbiter", "t_add": ta, "t_rm": tr, "reach": r}
        for a in ("nearest", "side") for ta in (0.3, 0.5, 0.7) for tr in (0.05, 0.1, 0.3) for r in (1.0, 1.5, 2.5)]


def by_page(items):
    pages = {}
    for it in items:
        pages.setdefault(it["page"], []).append(it)
    return pages


def side_assign(items, reach_sp=8.0):
    out = {}
    for its in by_page(items).values():
        got = assign_by_side([it["lines"] for it in its], [tuple(it["x0x1"]) for it in its], [it["spacing"] for it in its],
                             its[0]["page_fermatas"], reach_sp=reach_sp)
        for k, it in enumerate(its):
            out[id(it)] = got.get(k, [])
    return out


def fused(items, s, side=None):
    out = []
    if s["assign"] == "side" and side is None:
        side = side_assign(items)
    for it in items:
        toks = it["raw"]
        if s["assign"] != "none":
            ferm = it["fermatas"] if s["assign"] == "nearest" else side[id(it)]
            toks, _, _ = fuse(toks, it["x"], ferm, it["spacing"], mode=s["mode"], t_add=s["t_add"],
                              t_rm=s["t_rm"] if s["t_rm"] is not None else 0.1,
                              reach_sp=s["reach"] if s["mode"] == "arbiter" else 1.5, add_reach_sp=s["reach"])
        out.append({"pred": [t for t in toks if t not in IGNORE], "gt": it["gt"], "page": it["page"]})
    return out


def score(items):
    t = C.totals(items)
    return {"fermata_errors": int(t["fermata_missed"] + t["fermata_invented"]), "missed": int(t["fermata_missed"]),
            "invented": int(t["fermata_invented"]), "errors": int(t["errors"]), "SER_pct": t["SER_pct"],
            "fermatas": int(t["fermatas"]), "staves": int(t["staves"]), "exact": int(t["exact"])}


def diagnose(items):
    side = side_assign(items)
    rows = {"missed": [], "right": []}
    for it in items:
        raw, xs = it["raw"], it["x"]
        keep = [k for k, t in enumerate(raw) if t not in IGNORE]
        pred = [raw[k] for k in keep]
        for i, j in align(pred, it["gt"]):
            p, g = pred[i], it["gt"][j]
            if not g.endswith("_fermata") or not p.startswith(HOLDERS) or p.replace("_fermata", "") != g[:-8]:
                continue
            k = keep[i]
            if k >= len(xs):
                continue
            sp, top = it["spacing"], it["lines"][0]
            near = [f for f in it["page_fermatas"] if f[0] >= 0.3 and abs(f[1] - xs[k]) <= 1.5 * sp and -1.0 * sp <= top - f[2] <= 12 * sp]
            box = min(near, key=lambda f: top - f[2]) if near else None
            rows["missed" if not p.endswith("_fermata") else "right"].append({
                "seen_on_page": box is not None,
                "outside_crop": bool(box and box[2] < it["crop"][1]),
                "height_above_top_line_sp": round((top - box[2]) / sp, 2) if box else None,
                "nearest_rule_gives_it_here": any(f[0] >= 0.3 and abs(f[1] - xs[k]) <= 1.5 * sp for f in it["fermatas"]),
                "side_rule_gives_it_here": any(f[0] >= 0.3 and abs(f[1] - xs[k]) <= 1.5 * sp for f in side[id(it)])})
    out = {}
    for name, v in rows.items():
        n = max(len(v), 1)
        hs = sorted(r["height_above_top_line_sp"] for r in v if r["height_above_top_line_sp"] is not None)
        out[name] = {"n": len(v), "seen_on_page": sum(r["seen_on_page"] for r in v), "share_seen": round(sum(r["seen_on_page"] for r in v) / n, 3),
                     "box_outside_the_reader_crop": sum(r["outside_crop"] for r in v),
                     "median_height_above_top_line_sp": hs[len(hs) // 2] if hs else None,
                     "nearest_rule_gives_it_here": sum(r["nearest_rule_gives_it_here"] for r in v),
                     "side_rule_gives_it_here": sum(r["side_rule_gives_it_here"] for r in v)}
    out["page_boxes"] = {"n": sum(len(its[0]["page_fermatas"]) for its in by_page(items).values()),
                         "upright": sum(1 for its in by_page(items).values() for f in its[0]["page_fermatas"] if f[5] >= 0.5)}
    return out


def dev():
    sets = {k: C.load_dump(p) for k, p in DEV.items()}
    sides = {k: side_assign(v) for k, v in sets.items()}
    rows = []
    for s in GRID + [LEGACY]:
        per = {k: score(fused(v, s, sides[k])) for k, v in sets.items()}
        rows.append({"setting": s, "fermata_errors": sum(p["fermata_errors"] for p in per.values()),
                     "errors": sum(p["errors"] for p in per.values()), "per_set": per})
    base, legacy = rows[0], rows[-1]
    best = min(rows[1:-1], key=lambda r: (r["fermata_errors"], r["errors"], r["setting"]["mode"] != "add"))
    res = {"development_sets": DEV, "reader_alone": base, "legacy_rule_of_the_full_pipeline": legacy, "chosen": best,
           "diagnosis": {k: diagnose(v) for k, v in sets.items()},
           "grid": [{"setting": r["setting"], "fermata_errors": r["fermata_errors"], "errors": r["errors"]} for r in rows]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(f"{OUT}/dev.json", "w"), indent=1)
    show = lambda r: {k: (v["missed"], v["invented"], v["errors"]) for k, v in r["per_set"].items()}   # noqa: E731
    print("reader alone:        ", base["fermata_errors"], "fermata errors,", base["errors"], "errors; (missed, invented, errors):", show(base))
    print("legacy nearest + add:", legacy["fermata_errors"], "fermata errors,", legacy["errors"], "errors;", show(legacy))
    print("chosen:", best["setting"], best["fermata_errors"], "fermata errors,", best["errors"], "errors;", show(best))
    for r in sorted(rows[1:-1], key=lambda r: (r["fermata_errors"], r["errors"]))[:6]:
        print("  ", r["setting"], r["fermata_errors"], r["errors"])
    print("diagnosis:", json.dumps(res["diagnosis"], indent=1))


def test():
    chosen = json.load(open(f"{OUT}/dev.json"))["chosen"]["setting"]
    res = {"setting": chosen, "sets": {}}
    for name, path in TEST.items():
        items = C.load_dump(path)
        side = side_assign(items)
        a, b, leg = fused(items, NONE), fused(items, chosen, side), fused(items, LEGACY)

        def ferm_pages(its):
            d = {}
            for it in its:
                e = C.staff_errors(it["pred"], it["gt"])
                v = d.setdefault(it["page"], [0, 0])
                v[0] += e["fermata_missed"] + e["fermata_invented"]; v[1] += e["tokens"]
            return {k: tuple(v) for k, v in d.items()}
        res["sets"][name] = {"reader_alone": score(a), "fused": score(b), "legacy_rule_of_the_full_pipeline": score(leg),
                             "diagnosis": diagnose(items),
                             "fermata_errors_change": C.paired_bootstrap(ferm_pages(a), ferm_pages(b), rate=False),
                             "SER_change_points": C.paired_bootstrap(C.per_page(a), C.per_page(b)),
                             "legacy_SER_change_points": C.paired_bootstrap(C.per_page(a), C.per_page(leg))}
        r = res["sets"][name]
        print(f"{name}: fermata errors {r['reader_alone']['fermata_errors']} -> {r['fused']['fermata_errors']} "
              f"(missed {r['reader_alone']['missed']} -> {r['fused']['missed']}, invented {r['reader_alone']['invented']} -> {r['fused']['invented']}; "
              f"legacy rule {r['legacy_rule_of_the_full_pipeline']['fermata_errors']}) SER {r['reader_alone']['SER_pct']} -> {r['fused']['SER_pct']} "
              f"(legacy {r['legacy_rule_of_the_full_pipeline']['SER_pct']}) | CI fermata {r['fermata_errors_change']['ci95']} CI SER {r['SER_change_points']['ci95']}")
    c, p = res["sets"]["P2 clean"], res["sets"]["P2 photo"]
    clauses = {"P2 clean fermata errors fall >= 30 %": c["fused"]["fermata_errors"] <= 0.7 * c["reader_alone"]["fermata_errors"],
               "P2 photo fermata errors do not rise": p["fused"]["fermata_errors"] <= p["reader_alone"]["fermata_errors"],
               "P2 clean SER does not rise": c["fused"]["errors"] <= c["reader_alone"]["errors"],
               "P2 photo SER does not rise": p["fused"]["errors"] <= p["reader_alone"]["errors"]}
    res["clauses"] = clauses
    res["verdict"] = "ADOPT" if all(clauses.values()) else "REJECT"
    json.dump(res, open(f"{OUT}/test.json", "w"), indent=1)
    print(clauses, "->", res["verdict"])


if __name__ == "__main__":
    {"dev": dev, "test": test}[sys.argv[1]]()
