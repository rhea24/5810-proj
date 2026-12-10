"""Iteration 7: a change of music font.

    python scripts/final_iters/it7_fonts.py gap | verdict | fixed | dotted
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

T = "output/final_iters"
FONTS = ["Leipzig", "Bravura", "Gootville", "Leland", "Petaluma"]
TRAINED = {"v8": ["Leipzig"], "v8f": ["Leipzig", "Bravura", "Gootville"], "v8c": ["Leipzig"]}
HELD_OUT = ["Leland", "Petaluma"]


def font_rows(reader, folder="fonts"):
    rows = {}
    for f in FONTS:
        p = f"{T}/{folder}/{reader}/{f}_clean"
        if not os.path.exists(p + ".json"):
            continue
        s = C.summary(p + ".json")
        t = C.totals(C.load_dump(p + "_staves.json"))
        rows[f] = dict(s, staves=int(t["staves"]), tokens=int(t["tokens"]), errors=int(t["errors"]), note_pitch=int(t["note_pitch"]),
                       duration=int(t["duration"]), exact=int(t["exact"]),
                       end_to_end_pct=round(s["staff_recall"] * s["NLA_pct"], 2))
    return rows


def s1_final_aside(path):
    """S1 SER with a final barline set aside on both sides."""
    from omr.eval.metrics import edit_distance
    d = json.load(open(path))
    ignore = set(d.get("ignore") or [])
    err = tok = err_a = tok_a = 0
    for it in d["items"]:
        p = [t for t in it["pred"] if t not in ignore]; g = [t for t in it["gt"] if t not in ignore]
        err += edit_distance(p, g); tok += len(g)
        if p and p[-1] == "barline":
            p = p[:-1]
        if g and g[-1] == "barline":
            g = g[:-1]
        err_a += edit_distance(p, g); tok_a += len(g)
    return {"SER_pct": round(100 * err / tok, 4), "SER_final_barline_aside_pct": round(100 * err_a / tok_a, 4), "staves": len(d["items"])}


def e1(path):
    d = json.load(open(path))
    e = d["symphony"]
    return {"parts_on_time": e["parts_ending_on_time"], "of": e["parts_gt"], "onset_f1": round(e["mean_onset_f1"], 4),
            "bar_pitch_f1": round(e["mean_bar_pitch_f1"], 4),
            "onset_f1_per_score": [round(x["symphony"]["mean_onset_f1"], 4) for x in d.get("per_piece", [])]}


def glyphs(items):
    from omr.eval.metrics import align
    out = {"time_signatures": [0, 0], "key_signatures": [0, 0], "clefs": [0, 0], "whole_notes": 0, "whole_read_as_half": 0,
           "key_one_sharp_too_many": 0}
    order = ["CbM", "GbM", "DbM", "AbM", "EbM", "BbM", "FM", "CM", "GM", "DM", "AM", "EM", "BM", "F#M", "C#M"]
    for it in items:
        p, g = it["pred"], it["gt"]
        m = {j: i for i, j in align(p, g)}
        for j, t in enumerate(g):
            q = p[m[j]] if j in m else None
            for pref, k in (("timeSignature-", "time_signatures"), ("keySignature-", "key_signatures"), ("clef-", "clefs")):
                if t.startswith(pref):
                    out[k][1] += 1
                    out[k][0] += int(q == t)
            if t.startswith("keySignature-") and q and q.startswith("keySignature-") and q != t:
                a, b = q.split("-", 1)[1], t.split("-", 1)[1]
                out["key_one_sharp_too_many"] += int(a in order and b in order and order.index(a) - order.index(b) == 1)
            if t.startswith("note-") and t.endswith("_whole"):
                out["whole_notes"] += 1
                out["whole_read_as_half"] += int(bool(q) and q.startswith("note-") and q.endswith("_half"))
    return out


def gap():
    rows = font_rows("v8")
    base = rows["Leipzig"]["SER_pct"]
    others = [rows[f]["SER_pct"] for f in FONTS if f != "Leipzig"]
    official = C.summary(f"{T}/base/corpus_clean.json")
    res = {"reader": "v8 (default pipeline)", "fonts": rows, "official_P2_clean": official,
           "mean_SER_other_fonts": round(sum(others) / len(others), 3), "ratio_to_Leipzig": round(sum(others) / len(others) / base, 2),
           "train_the_reader": sum(others) / len(others) >= 1.25 * base}
    os.makedirs(f"{T}/it7", exist_ok=True)
    json.dump(res, open(f"{T}/it7/font_gap.json", "w"), indent=1)
    print(f"official P2 clean: SER {official['SER_pct']} recall {official['staff_recall']}")
    for f, r in rows.items():
        print(f"{f:10s} staves {r['staves']:4d} recall {r['staff_recall']:.4f} SER {r['SER_pct']:6.3f} NLA {r['NLA_pct']:6.2f} "
              f"pitch errors {r['note_pitch']:4d} duration {r['duration']:4d} exact {r['exact_pct']:5.1f}% end-to-end {r['end_to_end_pct']}")
    print("mean SER on the four other fonts:", res["mean_SER_other_fonts"], "=", res["ratio_to_Leipzig"], "x Leipzig ->",
          "train the reader" if res["train_the_reader"] else "no reader is trained (below 1.25 x)")


def verdict():
    res = {"fonts": {r: font_rows(r) for r in ("v8", "v8f", "v8c")}, "guards": {}, "bootstrap": {}, "glyphs": {}}
    v8, v8f = res["fonts"]["v8"], res["fonts"]["v8f"]
    for f in FONTS:
        dumps = {r: C.load_dump(f"{T}/fonts/{r}/{f}_clean_staves.json") for r in ("v8", "v8f", "v8c")
                 if os.path.exists(f"{T}/fonts/{r}/{f}_clean_staves.json")}
        for r, items in dumps.items():
            t = C.totals(items)
            res["glyphs"].setdefault(r, {})[f] = dict(glyphs(items), fermata_missed=int(t["fermata_missed"]), accidental_only=int(t["acc_only"]))
        for r in ("v8f", "v8c"):
            if r in dumps:
                res["bootstrap"][f"{f} {r} - v8 (SER points)"] = C.paired_bootstrap(C.per_page(dumps["v8"]), C.per_page(dumps[r]))
        if "v8f" in dumps and "v8c" in dumps:
            res["bootstrap"][f"{f} v8f - v8c (SER points)"] = C.paired_bootstrap(C.per_page(dumps["v8c"]), C.per_page(dumps["v8f"]))
    held = lambda rows: sum(rows[f]["SER_pct"] for f in HELD_OUT) / len(HELD_OUT)   # noqa: E731
    g = res["guards"]
    g["P1_clean_SER"] = {"v8": C.summary(f"{T}/base/pages_clean.json")["SER_pct"]}
    g["P2_clean_SER"] = {"v8": C.summary(f"{T}/base/corpus_clean.json")["SER_pct"]}
    g["S1"] = {"v8": s1_final_aside("output/eval_v8/primus_test_preds.json")}
    g["E1"] = {"v8": e1(f"{T}/base/e1.json")}
    g["scanned_violin_pages"] = {}
    for r in ("v8", "v8f", "v8c"):
        o = f"{T}/it7/{r}"
        if r != "v8" and os.path.exists(f"{o}/pages_clean.json"):
            g["P1_clean_SER"][r] = C.summary(f"{o}/pages_clean.json")["SER_pct"]
            g["P2_clean_SER"][r] = C.summary(f"{o}/corpus_clean.json")["SER_pct"]
            g["S1"][r] = s1_final_aside(f"{o}/primus_test_preds.json")
            g["E1"][r] = e1(f"{o}/e1.json")
        if os.path.exists(f"{o}/violin_test.json"):
            v = json.load(open(f"{o}/violin_test.json"))["all"]
            g["scanned_violin_pages"][r] = {k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in v if not isinstance(v[k], (dict, list))}
    res["held_out_mean_SER"] = {r: round(held(res["fonts"][r]), 3) for r in res["fonts"] if all(f in res["fonts"][r] for f in HELD_OUT)}
    res["held_out_fall_pct"] = {r: round(100 * (1 - held(res["fonts"][r]) / held(v8)), 1) for r in res["held_out_mean_SER"] if r != "v8"}
    clauses = {
        "(a) held-out fonts' mean SER falls >= 25 %": held(v8f) <= 0.75 * held(v8),
        "(b) P1 and P2 clean SER rise <= 0.15 points": g["P1_clean_SER"]["v8f"] <= g["P1_clean_SER"]["v8"] + 0.15 and g["P2_clean_SER"]["v8f"] <= g["P2_clean_SER"]["v8"] + 0.15,
        "(c) S1 SER, final barline aside, rises <= 0.02 points": g["S1"]["v8f"]["SER_final_barline_aside_pct"] <= g["S1"]["v8"]["SER_final_barline_aside_pct"] + 0.02,
        "(d) E1 48 parts on time, onset F1 >= base - 0.01": g["E1"]["v8f"]["parts_on_time"] == g["E1"]["v8f"]["of"] and g["E1"]["v8f"]["onset_f1"] >= g["E1"]["v8"]["onset_f1"] - 0.01}
    res["clauses"] = clauses
    res["verdict"] = "ADOPT v8f" if all(clauses.values()) else "KEEP v8"
    json.dump(res, open(f"{T}/it7/verdict.json", "w"), indent=1)
    for r, rows in res["fonts"].items():
        print(r, {f: (x["SER_pct"], x["note_pitch"]) for f, x in rows.items()})
    print("held-out mean SER:", res["held_out_mean_SER"], "fall %:", res["held_out_fall_pct"])
    for k, b in res["bootstrap"].items():
        print(f"  {k}: {b['diff']} [{b['ci95'][0]}, {b['ci95'][1]}]")
    for r, g in res["glyphs"].items():
        print(r, {f: (x["time_signatures"], x["key_signatures"], x["whole_read_as_half"], x["fermata_missed"]) for f, x in g.items()})
    print(json.dumps(g, indent=1))
    print(clauses, "->", res["verdict"])


def fixed():
    import it10_keys as K
    res = {"cut_starts_default_pipeline": {}, "with_the_fix": {}, "bootstrap_with_the_fix": {}}
    for f in FONTS:
        K.META[f] = (f"data/fonts/p2_{f}/meta_bench.json", 100)
    for r in ("v8", "v8c", "v8f"):
        for f in FONTS:
            p = f"{T}/fonts/{r}/{f}_clean_staves.json"
            if os.path.exists(p):
                res["cut_starts_default_pipeline"].setdefault(r, {})[f] = K.cut_summary(K.cut_rows(p, f + "_clean"))
        rows = font_rows(r, "fonts_final")
        if len(rows) == len(FONTS):
            for f in FONTS:
                rows[f]["cut_staves"] = K.cut_summary(K.cut_rows(f"{T}/fonts_final/{r}/{f}_clean_staves.json", f + "_clean"))["cut_staves"]
            res["with_the_fix"][r] = rows
    c = res["cut_starts_default_pipeline"]["v8"]
    rest = {f: c[f]["SER_pct_on_the_rest"] for f in FONTS}
    res["v8_default_SER_on_staves_not_cut"] = dict(rest, mean_three_engraved_over_Leipzig=round(
        sum(rest[f] for f in ("Bravura", "Gootville", "Leland")) / 3 / rest["Leipzig"], 3))
    w = res["with_the_fix"]
    if "v8" in w:
        eng = lambda rows: sum(rows[f]["SER_pct"] for f in ("Bravura", "Gootville", "Leland")) / 3   # noqa: E731
        held = lambda rows: sum(rows[f]["SER_pct"] for f in HELD_OUT) / len(HELD_OUT)               # noqa: E731
        res["with_the_fix_summary"] = {
            "three_engraved_fonts_over_Leipzig": {r: round(eng(w[r]) / w[r]["Leipzig"]["SER_pct"], 3) for r in w},
            "four_other_fonts_over_Leipzig_v8": round(sum(w["v8"][f]["SER_pct"] for f in FONTS if f != "Leipzig") / 4 / w["v8"]["Leipzig"]["SER_pct"], 3),
            "held_out_mean_SER": {r: round(held(w[r]), 3) for r in w},
            "held_out_fall_pct": {r: round(100 * (1 - held(w[r]) / held(w["v8"])), 1) for r in w if r != "v8"}}
        for f in FONTS:
            d = {r: C.per_page(C.load_dump(f"{T}/fonts_final/{r}/{f}_clean_staves.json")) for r in w}
            for a, b in (("v8", "v8f"), ("v8", "v8c"), ("v8c", "v8f")):
                if a in d and b in d:
                    res["bootstrap_with_the_fix"][f"{f} {b} - {a} (SER points)"] = C.paired_bootstrap(d[a], d[b])
            dd = C.per_page(C.load_dump(f"{T}/fonts/v8/{f}_clean_staves.json"))
            res["bootstrap_with_the_fix"][f"{f} v8 fix - v8 default (SER points)"] = C.paired_bootstrap(dd, d["v8"])
    json.dump(res, open(f"{T}/it7/after_the_fix.json", "w"), indent=1)
    for r, d in res["cut_starts_default_pipeline"].items():
        print("default", r, {f: (x["cut_staves"], x["errors_on_cut"], x["errors"], x["SER_pct_on_the_rest"]) for f, x in d.items()})
    print("v8, default pipeline, SER on staves not cut:", res["v8_default_SER_on_staves_not_cut"])
    for r, rows in w.items():
        print("fix on", r, {f: (x["SER_pct"], x["errors"], x["note_pitch"], x["exact"], x["staves"], x["cut_staves"]) for f, x in rows.items()})
    print(json.dumps(res.get("with_the_fix_summary"), indent=1))
    for k, b in res["bootstrap_with_the_fix"].items():
        print(f"  {k}: {b['diff']} [{b['ci95'][0]}, {b['ci95'][1]}]")


def _value(tok):
    return C.split_note(tok)[1].replace("_fermata", "")


def value_errors(items):
    from omr.eval.metrics import align
    tot, bad = {}, {}
    for it in items:
        p, g = it["pred"], it["gt"]
        m = {j: i for i, j in align(p, g)}
        for j, t in enumerate(g):
            if not t.startswith("note-"):
                continue
            v = _value(t)
            q = p[m[j]] if j in m else None
            wrong = int(not (q is not None and q.startswith("note-") and _value(q) == v))
            for k in ((v, v + (" under a fermata" if t.endswith("_fermata") else " plain")) if v == "half." else (v,)):
                tot[k] = tot.get(k, 0) + 1
                bad[k] = bad.get(k, 0) + wrong
    return tot, bad


def dotted():
    def values(path, n=None):
        meta = json.load(open(path, encoding="utf-8"))
        c = {}
        for e in (meta[:n] if n else meta):
            for st in e["staves"]:
                for t in st["tokens"]:
                    if t.startswith("note-"):
                        c[_value(t)] = c.get(_value(t), 0) + 1
        return c
    keep = ("whole", "half.", "half", "quarter.", "quarter", "eighth.", "eighth", "sixteenth.", "sixteenth")
    sets = {"P2 (rendered 2026-10-07, first 80 pages)": values("data/corpus_pages/meta.json", 80),
            "real-music training pages (2026-11-02)": values("data/corpus_pages_train/meta.json"),
            "font benchmark, Leipzig (2026-12-06)": values("data/fonts/p2_Leipzig/meta_bench.json")}
    under = {}
    for path, name in (("data/corpus_pages_train/meta.json", "real-music training pages"), ("data/corpus_pages/meta.json", "P2 pages"),
                       ("data/fonts/p2_Leipzig/meta_bench.json", "font benchmark, Leipzig")):
        c = {}
        for e in json.load(open(path, encoding="utf-8")):
            for st in e["staves"]:
                for t in st["tokens"]:
                    if t.startswith("note-") and t.endswith("_fermata"):
                        c[_value(t)] = c.get(_value(t), 0) + 1
        under[name] = dict(sorted(c.items(), key=lambda kv: -kv[1]))
    res = {"note_values_in_the_truth": {k: dict({v: c.get(v, 0) for v in keep}, notes=sum(c.values())) for k, c in sets.items()},
           "note_values_under_a_fermata": under, "value_read_wrong": {}, "v8f_minus_v8c_errors": {}}
    for f in FONTS:
        per = {}
        for r in ("v8", "v8c", "v8f"):
            p = f"{T}/fonts/{r}/{f}_clean_staves.json"
            if not os.path.exists(p):
                continue
            items = C.load_dump(p)
            tot, bad = value_errors(items)
            dot = [v for v in tot if v.endswith(".")]
            tot = {v: n for v, n in tot.items() if " " not in v or v.startswith("half. ")}
            sub = {k: [bad.get(k, 0), tot.get(k, 0)] for k in ("half. under a fermata", "half. plain")}
            tot = {v: n for v, n in tot.items() if " " not in v}
            per[r] = {"half.": [bad.get("half.", 0), tot.get("half.", 0)], **sub, "quarter.": [bad.get("quarter.", 0), tot.get("quarter.", 0)],
                      "eighth.": [bad.get("eighth.", 0), tot.get("eighth.", 0)],
                      "dotted": [sum(bad[v] for v in dot), sum(tot[v] for v in dot)],
                      "undotted": [sum(bad[v] for v in tot if v not in dot), sum(tot[v] for v in tot if v not in dot)],
                      "errors": int(C.totals(items)["errors"])}
        res["value_read_wrong"][f] = per
        if "v8f" in per and "v8c" in per:
            res["v8f_minus_v8c_errors"][f] = {"all": per["v8f"]["errors"] - per["v8c"]["errors"],
                                              "dotted_values": per["v8f"]["dotted"][0] - per["v8c"]["dotted"][0]}
    json.dump(res, open(f"{T}/it7/dotted_values.json", "w"), indent=1)
    for k, c in res["note_values_in_the_truth"].items():
        print(k, c)
    for f, per in res["value_read_wrong"].items():
        print(f, {r: (x["half."], x["half. under a fermata"], x["half. plain"], x["dotted"], x["undotted"]) for r, x in per.items()},
              res["v8f_minus_v8c_errors"].get(f))


if __name__ == "__main__":
    {"gap": gap, "verdict": verdict, "fixed": fixed, "dotted": dotted}[sys.argv[1]]()
