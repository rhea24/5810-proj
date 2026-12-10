"""Iteration 8: how small a staff the pipeline reads, and what enlarging small pages buys.

    python scripts/final_iters/it8_scale.py curve|verdict
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

T = "output/final_iters"
SCALES = ["1.5", "1.0", "0.8", "0.65", "0.5", "0.4", "0.33"]
EXTRA = ["0.25", "0.2", "0.15"]
SPACING = {"corpus": 20.4, "real": 19.6}          # median staff spacing at scale 1, pixels


def row(d, stem):
    p = os.path.join(d, stem)
    if not os.path.exists(p + ".json"):
        return None
    s = C.summary(p + ".json")
    t = C.totals(C.load_dump(p + "_staves.json")) if os.path.exists(p + "_staves.json") else {}
    full = json.load(open(p + ".json"))
    return dict(s, staves=int(t.get("staves", 0)), note_pitch=int(t.get("note_pitch", 0)), duration=int(t.get("duration", 0)),
                errors=int(t.get("errors", 0)), end_to_end_pct=round(s["staff_recall"] * s["NLA_pct"], 2),
                system_count_acc=round(full.get("system_count_acc", 0), 3))


def curve_of(prefix, stem, scale1=None):
    out = {}
    for sc in SCALES + EXTRA:
        d = scale1 if (sc == "1.0" and scale1) else f"{T}/scale/{prefix}_s{sc}"
        r = row(d, stem)
        if r:
            r["staff_spacing_px"] = round(SPACING[stem.split("_")[0]] * float(sc), 1)
            out[sc] = r
    return out


def show(name, c):
    print(name)
    for sc, r in c.items():
        print(f"  scale {sc:5s} spacing {r['staff_spacing_px']:5.1f} px  recall {r['staff_recall']:.4f}  SER {r['SER_pct']:7.3f}  NLA {r['NLA_pct']:6.2f}  "
              f"end-to-end {r['end_to_end_pct']:6.2f}  pitch {r['note_pitch']:5d}  duration {r['duration']:5d}  staves {r['staves']}")


def curve():
    res = {"P2_clean": curve_of("base", "corpus_clean", scale1=f"{T}/test"), "development_real_clean": curve_of("dev_base", "real_clean")}
    os.makedirs(f"{T}/it8", exist_ok=True)
    json.dump(res, open(f"{T}/it8/curve.json", "w"), indent=1)
    show("P2 clean, default pipeline", res["P2_clean"])
    show("development pages (real music), default pipeline", res["development_real_clean"])


def verdict():
    base = curve_of("base", "corpus_clean", scale1=f"{T}/test")
    setting = json.load(open(f"{T}/it8/setting.json"))
    ref = base["1.0"]["end_to_end_pct"]
    declared = {sc: {"staff_spacing_px": base[sc]["staff_spacing_px"], "end_to_end_pct": base[sc]["end_to_end_pct"],
                     "below_90pct_of_scale_1": base[sc]["end_to_end_pct"] < 0.9 * ref} for sc in SCALES}
    judged = [sc for sc, v in declared.items() if v["below_90pct_of_scale_1"]]
    ext = {}
    for sc in ["0.33"] + EXTRA:
        b, u = row(f"{T}/scale/base_s{sc}", "corpus_clean"), row(f"{T}/scale/up_s{sc}", "corpus_clean")
        db, du = row(f"{T}/scale/dev_base_s{sc}", "real_clean"), row(f"{T}/scale/dev_up_s{sc}", "real_clean")
        pick = lambda r: None if r is None else {k: r[k] for k in ("staff_recall", "SER_pct", "NLA_pct", "end_to_end_pct", "staves", "note_pitch")}   # noqa: E731
        ext[sc] = {"staff_spacing_px": round(SPACING["corpus"] * float(sc), 1), "base": pick(b), "upscale": pick(u),
                   "development": {"base": pick(db), "upscale": pick(du)}}
    same = None
    pb = f"{T}/scale/up_s1.0/corpus_clean_staves.json"
    if os.path.exists(pb):
        a, b = C.load_dump(f"{T}/test/corpus_clean_staves.json"), C.load_dump(pb)
        same = len(a) == len(b) and all(x["pred"] == y["pred"] for x, y in zip(a, b))
    res = {"setting": setting, "scale_1_end_to_end_pct": ref, "declared_range": declared, "scales_judged_by_the_rule": judged,
           "extension": ext, "P2_clean_identical_at_scale_1_with_the_switch": same,
           "verdict": ("NOT ADOPTED: no scale of the declared range is below 90 % of the scale-1 value, so there is no loss for the "
                       "change to recover (the rule is not triggered)") if not judged else "see the judged scales"}
    json.dump(res, open(f"{T}/it8/verdict.json", "w"), indent=1)
    print("declared range, end-to-end %:", {sc: v["end_to_end_pct"] for sc, v in declared.items()}, "judged:", judged)
    for sc, v in ext.items():
        f = lambda r: "-" if r is None else f"recall {r['staff_recall']:.3f} SER {r['SER_pct']:.2f} end-to-end {r['end_to_end_pct']:.1f}"   # noqa: E731
        print(f"scale {sc} ({v['staff_spacing_px']} px): P2 base [{f(v['base'])}] enlarged [{f(v['upscale'])}] | dev base [{f(v['development']['base'])}] enlarged [{f(v['development']['upscale'])}]")
    print("identical at scale 1:", same); print(res["verdict"])


if __name__ == "__main__":
    {"curve": curve, "verdict": verdict}[sys.argv[1]]()
