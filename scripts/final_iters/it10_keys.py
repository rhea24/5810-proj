"""Iteration 10: the opening keys of a page made to agree (OMR_KEY_VOTE, omr/inference/keys.py).

    python scripts/final_iters/it10_keys.py evidence              # misread opening keys per set
    python scripts/final_iters/it10_keys.py sim                   # the vote simulated on the development dumps
    python scripts/final_iters/it10_keys.py verdict <candidate>   # pipeline runs against the baseline
"""
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import common as C  # noqa: E402
from compare import compare, opening  # noqa: E402
from omr.inference.keys import vote_page_keys  # noqa: E402

T = "output/final_iters"
IGNORE = {"keySignature-CM"}
DEV = ["synth_clean", "synth_photo", "real_clean", "real_photo"]
TEST = ["pages_clean", "pages_photo", "corpus_clean", "corpus_photo"]


def key_errors(items, pred_key="pred"):
    bad = [it for it in items if opening(it[pred_key], "keySignature") != opening(it["gt"], "keySignature")]
    e = [C.staff_errors(it[pred_key], it["gt"]) for it in bad]
    return {"staves": len(bad), "pages": len({it.get("page") for it in bad}), "errors_on_them": sum(x["errors"] for x in e),
            "note_pitch_on_them": sum(x["note_pitch"] for x in e)}


def evidence():
    res = {}
    for d, stems in ((f"{T}/test", TEST), (f"{T}/dev", DEV)):
        for stem in stems:
            p = f"{d}/{stem}_staves.json"
            if not os.path.exists(p):
                continue
            items = C.load_dump(p)
            t = C.totals(items)
            k = key_errors(items)
            res[f"{os.path.basename(d)}/{stem}"] = dict(k, staves_total=len(items), errors_total=int(t["errors"]), note_pitch_total=int(t["note_pitch"]))
            print(f"{os.path.basename(d)}/{stem:14s} wrong opening key on {k['staves']:3d} of {len(items)} staves ({k['pages']} pages): "
                  f"{k['errors_on_them']} of {int(t['errors'])} errors, {k['note_pitch_on_them']} of {int(t['note_pitch'])} note pitch errors")
    os.makedirs(f"{T}/it10", exist_ok=True)
    json.dump(res, open(f"{T}/it10/evidence.json", "w"), indent=1)


META = {"corpus": ("data/corpus_pages/meta.json", 80), "pages": ("data/synth_pages/meta.json", 80),
        "synth": ("data/synth_pages_clefdev/meta.json", 136), "real": ("data/corpus_pages_train/meta_dev_v5.json", 60)}


def cut_rows(dump, stem):
    """Per matched staff: how far right of its true start the strip starts (staff spacings), with its errors."""
    path, n = META[stem.split("_")[0]]
    meta = json.load(open(path, encoding="utf-8"))[:n]
    rows = []
    for it in C.load_dump(dump):
        g = min(meta[it["page"]]["staves"], key=lambda g: sum(abs(a - b) for a, b in zip(g["lines"], it["lines"])))
        e = C.staff_errors(it["pred"], it["gt"])
        rows.append({"cut_sp": (it["crop"][0] - g["x0"]) / g["spacing"], "errors": e["errors"], "note_pitch": e["note_pitch"], "tokens": e["tokens"],
                     "wrong_key": opening(it["pred"], "keySignature") != opening(it["gt"], "keySignature"),
                     "wrong_clef": opening(it["pred"], "clef") != opening(it["gt"], "clef"), "page": it["page"]})
    return rows


def cut_summary(rows, limit=2.5):
    cut = [r for r in rows if r["cut_sp"] >= limit]
    rest = [r for r in rows if r["cut_sp"] < limit]
    f = lambda v, k: sum(r[k] for r in v)   # noqa: E731
    return {"staves": len(rows), "cut_staves": len(cut), "cut_pages": len({r["page"] for r in cut}),
            "errors": f(rows, "errors"), "errors_on_cut": f(cut, "errors"), "note_pitch": f(rows, "note_pitch"),
            "note_pitch_on_cut": f(cut, "note_pitch"), "wrong_key": f(rows, "wrong_key"), "wrong_key_on_cut": f(cut, "wrong_key"),
            "wrong_clef": f(rows, "wrong_clef"), "wrong_clef_on_cut": f(cut, "wrong_clef"),
            "SER_pct_on_cut": round(100 * f(cut, "errors") / max(f(cut, "tokens"), 1), 2),
            "SER_pct_on_the_rest": round(100 * f(rest, "errors") / max(f(rest, "tokens"), 1), 3)}


def cuts():
    res = {}
    for name, d in (("baseline", {"corpus_clean": f"{T}/test", "pages_clean": f"{T}/test", "real_clean": f"{T}/dev", "synth_clean": f"{T}/dev"}),
                    ("extent", {"corpus_clean": f"{T}/extent/test", "pages_clean": f"{T}/extent/test", "real_clean": f"{T}/extent/dev", "synth_clean": f"{T}/extent/dev"})):
        for stem, folder in d.items():
            p = f"{folder}/{stem}_staves.json"
            if os.path.exists(p):
                r = cut_summary(cut_rows(p, stem))
                res[f"{name}/{stem}"] = r
                print(f"{name:9s} {stem:13s} cut starts on {r['cut_staves']:3d} of {r['staves']} staves ({r['cut_pages']} pages): {r['errors_on_cut']} of {r['errors']} errors, "
                      f"{r['note_pitch_on_cut']} of {r['note_pitch']} note pitch errors, {r['wrong_key_on_cut']} of {r['wrong_key']} wrong keys, "
                      f"{r['wrong_clef_on_cut']} of {r['wrong_clef']} wrong clefs; SER {r['SER_pct_on_cut']} % on them, {r['SER_pct_on_the_rest']} % on the rest")
    os.makedirs(f"{T}/it10", exist_ok=True)
    json.dump(res, open(f"{T}/it10/cut_starts.json", "w"), indent=1)


def simulate(items, two):
    pages = {}
    for it in items:
        pages.setdefault(it["page"], []).append(it)
    out, changes = [], []
    for pg, its in pages.items():
        staves = [SimpleNamespace(system=it["system"], index_in_system=it["index"], tokens=list(it["raw"]), x_positions=list(it["x"]),
                                  confidences=list(it["conf"])) for it in its]
        full = len(its) == its[0]["n_staves"]
        if full:
            vote_page_keys(staves, two_staff_prior=two)
        for it, st in zip(its, staves):
            pred = [t for t in st.tokens if t not in IGNORE]
            out.append({"pred": pred, "gt": it["gt"], "page": pg})
            if st.tokens != it["raw"]:
                was = opening(it["pred"], "keySignature") == opening(it["gt"], "keySignature")
                now = opening(pred, "keySignature") == opening(it["gt"], "keySignature")
                changes.append({"file": it["file"], "system": it["system"], "part": it["index"], "truth": opening(it["gt"], "keySignature"),
                                "read": opening(it["pred"], "keySignature"), "used": opening(pred, "keySignature"),
                                "effect": "fixed" if now and not was else ("broken" if was and not now else ("still wrong" if not now else "same"))})
    return out, changes


def sim():
    res = {}
    for stem in DEV:
        items = C.load_dump(f"{T}/dev/{stem}_staves.json")
        base = C.totals(items); kb = key_errors(items)
        row = {"base": {"errors": int(base["errors"]), "note_pitch": int(base["note_pitch"]), "wrong_key_staves": kb["staves"]}}
        for name, two in (("vote", False), ("vote_two_staff_prior", True)):
            out, changes = simulate(items, two)
            t = C.totals(out); k = key_errors(out)
            eff = {}
            for ch in changes:
                eff[ch["effect"]] = eff.get(ch["effect"], 0) + 1
            row[name] = {"errors": int(t["errors"]), "note_pitch": int(t["note_pitch"]), "wrong_key_staves": k["staves"], "staves_changed": len(changes),
                         "effects": eff, "changes": changes}
        res[stem] = row
        print(stem, json.dumps({k: {f: v[f] for f in v if f != "changes"} for k, v in row.items()}))
    tot = lambda name, f: sum(r[name][f] for r in res.values())   # noqa: E731
    res["pooled"] = {n: {f: tot(n, f) for f in ("errors", "note_pitch", "wrong_key_staves")} for n in ("base", "vote", "vote_two_staff_prior")}
    res["chosen"] = "vote_two_staff_prior" if res["pooled"]["vote_two_staff_prior"]["errors"] < res["pooled"]["vote"]["errors"] else "vote"
    print("pooled:", json.dumps(res["pooled"]), "-> chosen:", res["chosen"])
    os.makedirs(f"{T}/it10", exist_ok=True)
    json.dump(res, open(f"{T}/it10/dev_sim.json", "w"), indent=1)


def verdict():
    cand = sys.argv[2]
    res = {"candidate": cand, "development": json.load(open(f"{T}/it10/dev_{cand}.json"))["sets"] if os.path.exists(f"{T}/it10/dev_{cand}.json") else {},
           "test": {}}
    for stem in TEST:
        res["test"][stem] = compare(f"{T}/testbase", f"{T}/{cand}/test", stem)
        r = res["test"][stem]
        print(f"{stem:13s} recall {r['base']['staff_recall']:.4f} -> {r['new']['staff_recall']:.4f}  SER {r['base']['SER_pct']:.3f} -> {r['new']['SER_pct']:.3f}  "
              f"errors {r['base']['errors']} -> {r['new']['errors']}  note pitch {r['base']['note_pitch']} -> {r['new']['note_pitch']}  wrong key "
              f"{r['base']['wrong_opening_key']} -> {r['new']['wrong_opening_key']}  wrong clef {r['base']['wrong_opening_clef']} -> {r['new']['wrong_opening_clef']}  "
              f"exact {r['base']['exact']} -> {r['new']['exact']}  SER CI {r['SER_change_points']['ci95']}  pitch CI {r['note_pitch_change']['ci95']}")
    e = lambda p: json.load(open(p))["symphony"]   # noqa: E731
    eb, en = e(f"{T}/base/e1.json"), e(f"{T}/{cand}/test/e1.json")
    res["E1"] = {"base": {"on_time": eb["parts_ending_on_time"], "onset_f1": round(eb["mean_onset_f1"], 4), "bar_pitch_f1": round(eb["mean_bar_pitch_f1"], 4)},
                 "new": {"on_time": en["parts_ending_on_time"], "onset_f1": round(en["mean_onset_f1"], 4), "bar_pitch_f1": round(en["mean_bar_pitch_f1"], 4)}}
    c = res["test"]["corpus_clean"]
    clauses = {"P2 clean note pitch errors fall >= 10 %": c["new"]["note_pitch"] <= 0.9 * c["base"]["note_pitch"],
               "no SER rise on P1 / P2, clean or photo": all(res["test"][s]["new"]["SER_pct"] <= res["test"][s]["base"]["SER_pct"] for s in TEST),
               "staff recall falls <= 0.2 points on every set": all(res["test"][s]["new"]["staff_recall"] >= res["test"][s]["base"]["staff_recall"] - 0.002 for s in TEST),
               "E1 48 on time, onset F1 >= base - 0.01": en["parts_ending_on_time"] == en["parts_gt"] and en["mean_onset_f1"] >= eb["mean_onset_f1"] - 0.01}
    res["clauses"] = clauses
    res["verdict"] = "ADOPT" if all(clauses.values()) else "KEEP opt-in"
    json.dump(res, open(f"{T}/it10/verdict_{cand}.json", "w"), indent=1)
    print("E1:", res["E1"]); print(clauses, "->", res["verdict"])


if __name__ == "__main__":
    {"evidence": evidence, "cuts": cuts, "sim": sim, "verdict": verdict}[sys.argv[1]]()
