"""Iteration 10: the default page analysis against the variants of the staff-start fix on the guard benchmarks.

    python scripts/final_iters/it10_guards.py
"""
import json
import os

T = "output/final_iters"
G = f"{T}/it10/guards"


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def m1(d):
    if d is None:
        return None
    out = {}
    for k, s in d["summary"].items():
        out[k.split("/")[1]] = {"sheets_with_instruments_right": s["instruments_right"], "sheets": s["sheets"],
                                "pianos_grouped": s["pianos_grouped"], "pianos": s["pianos"], "staves_matched": s["staves_matched"],
                                "staves": s["staves_gt"], "clefs_right": s["clefs_right"], "note_pitch_errors": s["note_pitch_errors"],
                                "staff_SER_pct": round(100 * s["staff_SER"], 3), "part_SER_mean_pct": round(100 * s["part_SER_mean"], 3)}
    return out


def e1(d):
    if d is None:
        return None
    e = d["symphony"]
    return {"parts_on_time": e["parts_ending_on_time"], "of": e["parts_gt"], "onset_f1": round(e["mean_onset_f1"], 4),
            "bar_pitch_f1": round(e["mean_bar_pitch_f1"], 4)}


def violin(d):
    if d is None:
        return None
    v = d["all"]
    return {k: (round(v[k], 4) if isinstance(v[k], float) else v[k]) for k in
            ("truth_notes", "read_notes", "recall", "pitch_acc", "dur_acc", "note_f1", "outside_crop", "key_right")}


def r1(d):
    return None if d is None else {"layouts_exact": d["layout_exact"], "systems_exact": d["systems_exact"], "pages": d["n_pages"]}


F = f"{T}/it10/guards_final"
res = {"R1_real_full_score_pages": {"default": r1(load(f"{T}/it10/r1/default.json")), "before_grouping (=1)": r1(load(f"{T}/it10/r1/extent.json")),
                                    "late, first form": r1(load(f"{T}/it10/r1/extent_late.json")), "late, final form": r1(load(f"{F}/r1_late.json"))},
       "M1_mixed_sheets": {"default": m1(load(f"{G}/m1_default.json")), "before_grouping (=1)": m1(load(f"{G}/m1_early.json")),
                           "late, first form": m1(load(f"{G}/m1_late.json")), "late, final form": m1(load(f"{F}/m1_late.json"))},
       "E1": {"default": e1(load(f"{T}/base/e1.json")), "late, first form": e1(load(f"{G}/e1_late.json")), "late, final form": e1(load(f"{F}/e1_late.json"))},
       "scanned_violin_pages": {"default": violin(load(f"{T}/it7/v8/violin_test.json")), "late, first form": violin(load(f"{G}/violin_late.json")),
                                "late, final form": violin(load(f"{F}/violin_late.json"))}}
os.makedirs(F, exist_ok=True)
json.dump(res, open(f"{F}/summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
