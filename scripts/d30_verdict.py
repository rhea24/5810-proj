"""Recognizer v7 verdict (D30) by the pre-declared rule (``RULE``): prints every clause and writes the verdict JSON.

    python scripts/d30_verdict.py
    python scripts/d30_verdict.py --base v5 --out output/eval_v7/verdict.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from omr.eval.metrics import AUDIBLE_KINDS, error_kinds, evaluate_sequences, per_category_errors, staff_level_summary  # noqa: E402
from omr.inference.postprocess import load_review_model, load_tie_params, rescore_ties, review_score  # noqa: E402
from pick_base import base_artifacts, pick_base  # noqa: E402

RULE = """Adopt v7 as the default reader only if, on S1 test against the base reader (v6 if output/eval_v6/verdict.json says adopted, else v5):
 (a) the ORDER-FREE grace-note error (grace runs sorted by pitch in both prediction and truth before alignment; `grace_run_order.py score`)
     falls by at least 25 % (relative);
 (b) the official grace-note error (sub+del+ins over true grace tokens, the row of every report so far) does not rise by more than 5 % (relative);
 (c) S1 SER with the final barline set aside rises by at most 0.005 points, and staves with an audible error rise by at most 5;
 (d) grace-note substitutions rise by at most 4 on S3, 3 on S4 and 3 on P1 clean (their labels are rendered in encoded order, so they
     are the out-of-distribution guard for the relabelling);
 (e) P1 and P2 clean staff-level SER are within +0.2 points of the base;
 (f) E1 keeps 48 of 48 parts on time and its onset F1 is at least the base's − 0.01.
Also reported, not part of the rule: S2 (camera) grace and tie rows, the official and order-free rows on validation ("chosen on"),
the review queue's catch at the shipped threshold on validation under v7 (scripts/review_queue_v2.py --calibrate/--apply on the v7 dumps)."""

MIN_ORDER_FREE_FALL = 0.25
MAX_OFFICIAL_RISE = 0.05
MAX_S1_SER_RISE = 0.005 / 100                             # 0.005 points
MAX_AUDIBLE_RISE = 5
MAX_GRACE_SUB_RISE = {"S3": 4, "S4": 3, "P1_clean": 3}
MAX_PAGE_SER_RISE = 0.2 / 100                             # 0.2 points
E1_PARTS = 48
MAX_ONSET_F1_DROP = 0.01

ORDER_FREE_KEYS = ("order_free", "order-free", "orderfree", "orderFree", "order_free_grace")
OFFICIAL_KEYS = ("official", "grace", "gracenote", "official_grace")
SET_ASIDE_KEYS = ("set_aside", "set-aside", "setaside", "setAside", "tie_set_aside", "set_aside_tie")
TIE_KEYS = ("tie", "official", "official_tie")
SHIPPED_REVIEW_MODEL = "assets/recognizer/review_queue_v2.json"


def J(path):
    return json.load(open(path)) if path and os.path.exists(path) else None


def row(cats, key):
    d = (cats or {}).get(key) or {}
    r = {k: int(d.get(k, 0)) for k in ("total", "sub", "del", "ins")}
    r["errors"] = r["sub"] + r["del"] + r["ins"]
    r["rate"] = r["errors"] / max(r["total"], 1)
    return r


def score_row(d, names):
    if not isinstance(d, dict):
        return None
    for n in names:
        r = d.get(n)
        if isinstance(r, dict):
            if "total" not in r:
                inner = [v for v in r.values() if isinstance(v, dict) and "total" in v]
                r = inner[0] if len(inner) == 1 else None
            if r:
                out = {k: int(r.get(k, 0)) for k in ("total", "sub", "del", "ins")}
                out["errors"] = int(r.get("errors", out["sub"] + out["del"] + out["ins"]))
                out["rate"] = out["errors"] / max(out["total"], 1)
                return out
    return None


def dump_items(path):
    d = J(path)
    if not d:
        return None
    items = d["items"]
    ignore = set(d.get("ignore") or [])
    if ignore:
        for it in items:
            it["pred"] = [t for t in it["pred"] if t not in ignore]
            it["gt"] = [t for t in it["gt"] if t not in ignore]
    return items


def s1_rows(dump_path):
    """S1 rows of a preds dump: SER with and without the final barline, staff counts, grace and tie rows."""
    items = dump_items(dump_path)
    if items is None:
        return None
    preds, gts = [it["pred"] for it in items], [it["gt"] for it in items]
    strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
    cats = per_category_errors(preds, gts)
    staff = staff_level_summary(preds, gts)
    return {"dump": dump_path, "n": len(gts), "SER": evaluate_sequences(preds, gts)["SER"],
            "SER_final_barline_set_aside": evaluate_sequences([strip(p) for p in preds], [strip(g) for g in gts])["SER"],
            "staves_exact": staff["exact"], "staves_audible": staff["audible"],
            "grace_official": row(cats, "gracenote"), "tie": row(cats, "tie"), "note": row(cats, "note"), "barline": row(cats, "barline")}


def validation_rows(dump_path, tie_path, model_path=SHIPPED_REVIEW_MODEL):
    items = dump_items(dump_path)
    if items is None:
        return None
    official = row(per_category_errors([it["pred"] for it in items], [it["gt"] for it in items]), "gracenote")
    out = {"dump": dump_path, "n": len(items), "grace_official": official, "shipped_review_queue": None}
    model = load_review_model(model_path)
    if model and items and "conf" in items[0]:
        params = load_tie_params(tie_path)
        thr = float(model["threshold"])
        n = flagged = audible = caught = inaud = inaud_flagged = 0
        for it in items:
            pred = rescore_ties(it["pred"], it["conf"], it["tie_gap"], **params) if params else list(it["pred"])
            wrong = list(pred) != list(it["gt"])
            aud = bool(error_kinds(pred, it["gt"]) & set(AUDIBLE_KINDS)) if wrong else False
            flag = review_score(it["pred"], it["conf"], model) >= thr
            n += 1; flagged += flag; audible += aud; caught += flag and aud
            inaud += wrong and not aud; inaud_flagged += flag and wrong and not aud
        out["shipped_review_queue"] = {
            "model": model_path, "threshold": thr, "tie_params": params, "n": n,
            "flagged": flagged, "flagged_frac": flagged / max(n, 1),
            "audible": audible, "audible_caught": caught, "audible_caught_frac": caught / max(audible, 1),
            "inaudible": inaud, "inaudible_flagged": inaud_flagged, "inaudible_flagged_frac": inaud_flagged / max(inaud, 1),
            "audible_escaped_per_1000": 1000.0 * (audible - caught) / max(n, 1)}
    return out


def pct(x, nd=3):
    return "n/a" if x is None else f"{100 * x:.{nd}f} %"


def main(argv=None):
    picked = pick_base()
    ap = argparse.ArgumentParser(description="Recognizer v7 verdict (D30) by the pre-declared rule in this script's docstring: "
                                             "prints every clause with its numbers and writes the verdict JSON.")
    ap.add_argument("--base", default="auto", choices=["auto", "v5", "v6"],
                    help=f"the base reader (auto = scripts/pick_base.py; now {picked['BASE']}: {picked['BASE_REASON']})")
    ap.add_argument("--v7-eval", default="output/eval_v7", help="v7's evaluation directory, which also holds the score JSONs of both readers")
    ap.add_argument("--v7-e1", default="output/addons/symphony_final_versions/v7.json")
    ap.add_argument("--v7-val-ties", default="output/postproc/v7_primus_val_ties.json")
    ap.add_argument("--v7-tie", default="assets/recognizer/tie_rescoring_v7.json", help="v7's tie thresholds (the review-queue label)")
    ap.add_argument("--base-eval", default="", help="override the base's evaluation directory (default output/eval_<base>)")
    ap.add_argument("--base-preds", default="", help="override the base's S1 preds dump")
    ap.add_argument("--base-e1", default="", help="override the base's E1 artifact")
    ap.add_argument("--grace-base", default="", help="grace_run_order.py score of the base's S1 dump (default <v7-eval>/grace_order_<base>_test.json)")
    ap.add_argument("--grace-v7", default="", help="grace_run_order.py score of v7's S1 dump (default <v7-eval>/grace_order_v7_test.json)")
    ap.add_argument("--grace-base-val", default="", help="(reported) the base's validation score (default <v7-eval>/grace_order_<base>_val.json)")
    ap.add_argument("--grace-v7-val", default="", help="(reported) v7's validation score (default <v7-eval>/grace_order_v7_val.json)")
    ap.add_argument("--tie-base", default="", help="(reported) tie_label_audit.py score of the base's S1 dump (default <v7-eval>/tie_audit_<base>_test.json)")
    ap.add_argument("--tie-v7", default="", help="(reported) tie_label_audit.py score of v7's S1 dump (default <v7-eval>/tie_audit_v7_test.json)")
    ap.add_argument("--review", default="", help="(reported) review_queue_v2.py report under v7 (default <v7-eval>/review_queue_v7.json)")
    ap.add_argument("--out", default="output/eval_v7/verdict.json")
    args = ap.parse_args(argv)

    recorded = J(f"{args.v7_eval}/base.json")
    if args.base == "auto" and isinstance(recorded, dict) and recorded.get("BASE") in ("v5", "v6"):
        b = dict(base_artifacts(recorded["BASE"]),
                 BASE_REASON=f"{args.v7_eval}/base.json, recorded by the chain ({recorded.get('BASE_REASON')})")
        if recorded["BASE"] != picked["BASE"]:
            print(f"warning: pick_base.py would now choose {picked['BASE']} ({picked['BASE_REASON']}); the verdict uses the base "
                  f"the chain recorded when it trained v7, {recorded['BASE']}")
    else:
        b = picked if args.base == "auto" else dict(base_artifacts(args.base), BASE_REASON=f"--base {args.base}")
    v7_init = (J("runs/crnn_v7/args.json") or {}).get("init")
    if v7_init and os.path.normpath(v7_init) != os.path.normpath(b["CK"]):
        print(f"warning: runs/crnn_v7/args.json says v7 was initialised from {v7_init}, not from the base's {b['CK']}")
    base, E, BE = b["BASE"], args.v7_eval, args.base_eval or b["EVAL"]
    P = {"base_preds": args.base_preds or b["PREDS"], "v7_preds": f"{E}/primus_test_preds.json",
         "base_metrics": f"{BE}/primus_test.json", "v7_metrics": f"{E}/primus_test.json",
         "grace_base": args.grace_base or f"{E}/grace_order_{base}_test.json", "grace_v7": args.grace_v7 or f"{E}/grace_order_v7_test.json",
         "grace_base_val": args.grace_base_val or f"{E}/grace_order_{base}_val.json", "grace_v7_val": args.grace_v7_val or f"{E}/grace_order_v7_val.json",
         "tie_base": args.tie_base or f"{E}/tie_audit_{base}_test.json", "tie_v7": args.tie_v7 or f"{E}/tie_audit_v7_test.json",
         "S3": (f"{BE}/synth_incipits.json", f"{E}/synth_incipits.json"), "S4": (f"{BE}/synth_incipits_cont.json", f"{E}/synth_incipits_cont.json"),
         "P1": (f"{BE}/pages_clean.json", f"{E}/pages_clean.json"), "P2": (f"{BE}/corpus_clean.json", f"{E}/corpus_clean.json"),
         "S2": (f"{BE}/camera_test.json", f"{E}/camera_test.json"), "E1": (args.base_e1 or b["E1"], args.v7_e1),
         "review": args.review or f"{E}/review_queue_v7.json",
         "base_val_ties": b["VAL_TIES"], "v7_val_ties": args.v7_val_ties, "base_tie_params": b["TIE"], "v7_tie_params": args.v7_tie}
    missing = []

    def have(path, what):
        if path and os.path.exists(path):
            return True
        missing.append(f"{what}: {path or '(none)'}")
        return False

    s1 = {who: (s1_rows(P[f"{who}_preds"]) if have(P[f"{who}_preds"], f"(b,c) {who} S1 preds dump") else None) for who in ("base", "v7")}
    for who in s1:
        m = J(P[f"{who}_metrics"])
        if m and s1[who]:
            arch = row(m["categories"], "gracenote")
            s1[who].update({"archived": P[f"{who}_metrics"], "archived_SER": m["metrics"]["SER"], "archived_grace_official": arch,
                            "archived_staves_audible": m["staff_level"]["audible"],
                            "consistent_with_archive": arch["errors"] == s1[who]["grace_official"]["errors"]
                            and abs(m["metrics"]["SER"] - s1[who]["SER"]) < 1e-9})

    gs = {who: (J(P[f"grace_{who}"]) if have(P[f"grace_{who}"], f"(a) {who} grace_run_order score") else None) for who in ("base", "v7")}
    of = {who: score_row(gs[who], ORDER_FREE_KEYS) for who in gs}
    for who in gs:
        if gs[who] is not None and of[who] is None:
            missing.append(f"(a) no order-free row in {P[f'grace_{who}']} (top-level keys {sorted(gs[who])})")
    scored_official = {who: score_row(gs[who], OFFICIAL_KEYS) for who in gs}
    a_ok = of["base"] is not None and of["v7"] is not None and of["v7"]["rate"] <= (1 - MIN_ORDER_FREE_FALL) * of["base"]["rate"]
    clause_a = {"base": of["base"], "v7": of["v7"], "min_relative_fall": MIN_ORDER_FREE_FALL,
                "need_rate_at_most": (1 - MIN_ORDER_FREE_FALL) * of["base"]["rate"] if of["base"] else None,
                "relative_fall": (1 - of["v7"]["rate"] / of["base"]["rate"]) if (of["base"] and of["v7"] and of["base"]["rate"]) else None,
                "score_files": {"base": P["grace_base"], "v7": P["grace_v7"]},
                "official_row_as_scored_by_grace_run_order": scored_official, "ok": bool(a_ok)}

    gb = s1["base"]["grace_official"] if s1["base"] else None
    g7 = s1["v7"]["grace_official"] if s1["v7"] else None
    b_ok = gb is not None and g7 is not None and g7["rate"] <= (1 + MAX_OFFICIAL_RISE) * gb["rate"]
    for who, r in (("base", gb), ("v7", g7)):
        if r and scored_official[who] and scored_official[who]["errors"] != r["errors"]:
            print(f"warning: grace_run_order's official row for {who} ({scored_official[who]['errors']} errors) differs from "
                  f"per_category_errors on the same dump ({r['errors']}); the rule uses the latter")
    clause_b = {"base": gb, "v7": g7, "max_relative_rise": MAX_OFFICIAL_RISE,
                "need_rate_at_most": (1 + MAX_OFFICIAL_RISE) * gb["rate"] if gb else None,
                "relative_change": (g7["rate"] / gb["rate"] - 1) if (gb and g7 and gb["rate"]) else None, "ok": bool(b_ok)}

    sb, s7 = s1["base"], s1["v7"]
    c_ser = sb is not None and s7 is not None and s7["SER_final_barline_set_aside"] <= sb["SER_final_barline_set_aside"] + MAX_S1_SER_RISE
    c_aud = sb is not None and s7 is not None and s7["staves_audible"] <= sb["staves_audible"] + MAX_AUDIBLE_RISE
    clause_c = {"SER_final_barline_set_aside": {"base": sb and sb["SER_final_barline_set_aside"], "v7": s7 and s7["SER_final_barline_set_aside"],
                                                "max_rise": MAX_S1_SER_RISE, "need_at_most": sb and sb["SER_final_barline_set_aside"] + MAX_S1_SER_RISE,
                                                "ok": bool(c_ser)},
                "staves_audible": {"base": sb and sb["staves_audible"], "v7": s7 and s7["staves_audible"], "max_rise": MAX_AUDIBLE_RISE,
                                   "need_at_most": sb and sb["staves_audible"] + MAX_AUDIBLE_RISE, "ok": bool(c_aud)},
                "S1_SER": {"base": sb and sb["SER"], "v7": s7 and s7["SER"]},
                "staves_exact": {"base": sb and sb["staves_exact"], "v7": s7 and s7["staves_exact"]}, "ok": bool(c_ser and c_aud)}

    pages = {}
    for name in ("P1", "P2"):
        pb, p7 = P[name]
        pages[name] = (J(pb) if have(pb, f"(d,e) base {name} clean") else None, J(p7) if have(p7, f"(d,e) v7 {name} clean") else None)
    d_rows = {}
    for name in ("S3", "S4", "P1_clean"):
        if name == "P1_clean":
            mb, m7, key = pages["P1"][0], pages["P1"][1], "staff_categories"
        else:
            pb, p7 = P[name]
            mb, m7, key = (J(pb) if have(pb, f"(d) base {name}") else None), (J(p7) if have(p7, f"(d) v7 {name}") else None), "categories"
        rb = row(mb.get(key), "gracenote") if mb else None
        r7 = row(m7.get(key), "gracenote") if m7 else None
        d_rows[name] = {"base": rb, "v7": r7, "max_rise": MAX_GRACE_SUB_RISE[name],
                        "need_sub_at_most": rb["sub"] + MAX_GRACE_SUB_RISE[name] if rb else None,
                        "ok": bool(rb is not None and r7 is not None and r7["sub"] <= rb["sub"] + MAX_GRACE_SUB_RISE[name])}
    d_ok = all(r["ok"] for r in d_rows.values())
    e_rows = {}
    for name in ("P1", "P2"):
        mb, m7 = pages[name]
        vb = mb["staff_level"]["SER"] if mb else None
        v7 = m7["staff_level"]["SER"] if m7 else None
        e_rows[name] = {"base": vb, "v7": v7, "max_rise": MAX_PAGE_SER_RISE, "need_at_most": vb + MAX_PAGE_SER_RISE if vb is not None else None,
                        "ok": bool(vb is not None and v7 is not None and v7 <= vb + MAX_PAGE_SER_RISE)}
    e_ok = all(r["ok"] for r in e_rows.values())

    e1 = {}
    for who, p in (("base", P["E1"][0]), ("v7", P["E1"][1])):
        d = J(p) if have(p, f"(f) {who} E1") else None
        e1[who] = {k: v for k, v in d.items() if k != "per_piece"} if d else None
    eb, e7 = (e1["base"] or {}).get("symphony"), (e1["v7"] or {}).get("symphony")
    f_parts = bool(e7) and e7["parts_ending_on_time"] == e7["parts_gt"] == E1_PARTS
    f_onset = bool(eb) and bool(e7) and e7["mean_onset_f1"] >= eb["mean_onset_f1"] - MAX_ONSET_F1_DROP
    clause_f = {"parts_ending_on_time": {"base": eb and eb["parts_ending_on_time"], "v7": e7 and e7["parts_ending_on_time"],
                                         "need": E1_PARTS, "parts_gt": e7 and e7["parts_gt"], "ok": bool(f_parts)},
                "mean_onset_f1": {"base": eb and eb["mean_onset_f1"], "v7": e7 and e7["mean_onset_f1"], "max_drop": MAX_ONSET_F1_DROP,
                                  "need_at_least": eb and eb["mean_onset_f1"] - MAX_ONSET_F1_DROP, "ok": bool(f_onset)},
                "mean_bar_pitch_f1": {"base": eb and eb["mean_bar_pitch_f1"], "v7": e7 and e7["mean_bar_pitch_f1"]},
                "assign_acc": {"base": eb and eb["assign_acc"], "v7": e7 and e7["assign_acc"]}, "ok": bool(f_parts and f_onset)}

    adopted = bool(a_ok and b_ok and clause_c["ok"] and d_ok and e_ok and clause_f["ok"])

    s2, val, ties, rq, also_error = {"base": None, "v7": None}, {}, {"base": None, "v7": None}, None, None
    try:
        for who, p in (("base", P["S2"][0]), ("v7", P["S2"][1])):
            m = J(p)
            s2[who] = {"file": p, "SER": m["metrics"]["SER"], "staves_audible": m["staff_level"]["audible"],
                       "grace": row(m["categories"], "gracenote"), "tie": row(m["categories"], "tie")} if m else None
        for who, score_p, dump_p, tie_p in (("base", P["grace_base_val"], P["base_val_ties"], P["base_tie_params"]),
                                            ("v7", P["grace_v7_val"], P["v7_val_ties"], P["v7_tie_params"])):
            v = validation_rows(dump_p, tie_p) or {"dump": dump_p, "grace_official": None, "shipped_review_queue": None}
            sj = J(score_p)
            v.update({"score_file": score_p, "grace_official": v["grace_official"] or score_row(sj, OFFICIAL_KEYS),
                      "grace_order_free": score_row(sj, ORDER_FREE_KEYS)})
            val[who] = v
        for who, p in (("base", P["tie_base"]), ("v7", P["tie_v7"])):
            tj = J(p)
            ties[who] = {"file": p, "official": score_row(tj, TIE_KEYS), "set_aside": score_row(tj, SET_ASIDE_KEYS)} if tj else None
        review = J(P["review"])
        if review:
            methods = ("min_conf", "audible_min_conf", "logistic")
            rq = {"report": P["review"], "candidate_chosen_on_validation": (review.get("verdict") or {}).get("candidate"),
                  "validation_at_10pct_load": {m: review["validation"]["methods"][m]["0.1"] for m in methods if m in review["validation"]["methods"]},
                  "test_at_10pct_load": {m: review["test"]["methods"][m]["0.1"] for m in methods if m in review["test"]["methods"]},
                  "verdict": review.get("verdict")}
    except Exception as e:  # reported numbers only; the verdict is already decided
        also_error = f"{e.__class__.__name__}: {e}"
        print(f" warning: the also-reported block failed ({also_error}); the rule's clauses are unaffected")

    rep = {"design_iteration": "D30", "created": _dt.date.today().isoformat(), "base": base, "base_reason": b["BASE_REASON"],
           "base_checkpoint": b["CK"], "v7_init": v7_init, "rule": RULE,
           "units": "SER and staff-level SER are fractions; 'points' are percentage points (0.005 points = 0.00005, 0.2 points = 0.002), "
                    "as in scripts/v5_verdict.py; relative changes are v7 / base - 1",
           "thresholds": {"a_min_order_free_fall": MIN_ORDER_FREE_FALL, "b_max_official_rise": MAX_OFFICIAL_RISE,
                          "c_max_S1_SER_rise": MAX_S1_SER_RISE, "c_max_audible_staves_rise": MAX_AUDIBLE_RISE,
                          "d_max_grace_sub_rise": MAX_GRACE_SUB_RISE, "e_max_page_SER_rise": MAX_PAGE_SER_RISE,
                          "f_parts": E1_PARTS, "f_max_onset_f1_drop": MAX_ONSET_F1_DROP},
           "inputs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in P.items()},
           "S1": s1,
           "clauses": {"a_order_free_grace_min_effect": clause_a, "b_official_grace_guard": clause_b, "c_S1_guard": clause_c,
                       "d_grace_substitution_guards": dict(d_rows, ok=bool(d_ok)), "e_page_guards": dict(e_rows, ok=bool(e_ok)),
                       "f_E1_guard": clause_f},
           "adopted": adopted, "missing_inputs": missing,
           "also_reported": {"S2_camera": s2, "validation_chosen_on": val, "S1_tie_set_aside": ties,
                             "review_queue_under_v7": rq, "E1": e1, "error": also_error}}

    R = lambda r, key="rate": (r or {}).get(key)
    print(f"D30 verdict: v7 against base {base} ({b['BASE_REASON']})")
    print(f" (a) S1 order-free grace error  {pct(R(of['base']), 2)} -> {pct(R(of['v7']), 2)}  (need <= {pct(clause_a['need_rate_at_most'], 2)}, "
          f"a fall of >= 25 %){'':2}{'PASS' if a_ok else 'FAIL'}")
    print(f" (b) S1 official grace error    {pct(R(gb), 2)} -> {pct(R(g7), 2)}  (need <= {pct(clause_b['need_rate_at_most'], 2)}, "
          f"a rise of <= 5 %)   {'PASS' if b_ok else 'FAIL'}")
    cs = clause_c["SER_final_barline_set_aside"]; ca = clause_c["staves_audible"]
    print(f" (c) S1 SER, final barline aside {pct(cs['base'], 4)} -> {pct(cs['v7'], 4)} (need <= {pct(cs['need_at_most'], 4)}); "
          f"staves audibly wrong {ca['base']} -> {ca['v7']} (need <= {ca['need_at_most']})   {'PASS' if clause_c['ok'] else 'FAIL'}")
    print(" (d) grace substitutions  " + "  ".join(f"{n} {R(r['base'], 'sub')} -> {R(r['v7'], 'sub')} (<= {r['need_sub_at_most']})"
                                                   for n, r in d_rows.items()) + f"   {'PASS' if d_ok else 'FAIL'}")
    print(" (e) clean staff-level SER  " + "  ".join(f"{n} {pct(r['base'])} -> {pct(r['v7'])} (<= {pct(r['need_at_most'])})"
                                                     for n, r in e_rows.items()) + f"   {'PASS' if e_ok else 'FAIL'}")
    fp, fo = clause_f["parts_ending_on_time"], clause_f["mean_onset_f1"]
    print(f" (f) E1 parts on time {fp['base']} -> {fp['v7']} of {fp['parts_gt']} (need {E1_PARTS}); onset F1 {fo['base']} -> {fo['v7']} "
          f"(need >= {fo['need_at_least'] if fo['need_at_least'] is None else round(fo['need_at_least'], 4)})   {'PASS' if clause_f['ok'] else 'FAIL'}")
    for who in ("base", "v7"):
        if s1[who] and s1[who].get("consistent_with_archive") is False:
            print(f" warning: {who}'s S1 rows from the dump do not match {s1[who]['archived']}")
    if s2["base"] and s2["v7"]:
        print(f" also: S2 grace {pct(s2['base']['grace']['rate'], 2)} -> {pct(s2['v7']['grace']['rate'], 2)}, "
              f"tie {pct(s2['base']['tie']['rate'], 2)} -> {pct(s2['v7']['tie']['rate'], 2)}, SER {pct(s2['base']['SER'])} -> {pct(s2['v7']['SER'])}")
    if val.get("base") and val.get("v7"):
        print(f" also: validation grace official {pct(R(val['base']['grace_official']), 2)} -> {pct(R(val['v7']['grace_official']), 2)}, "
              f"order-free {pct(R(val['base']['grace_order_free']), 2)} -> {pct(R(val['v7']['grace_order_free']), 2)}")
    for who in ("base", "v7"):
        q = (val.get(who) or {}).get("shipped_review_queue")
        if q:
            print(f" also: shipped review queue on {who}'s validation dump at its shipped threshold: flags {pct(q['flagged_frac'], 1)}, "
                  f"catches {pct(q['audible_caught_frac'], 1)} of audibly wrong staves, flags {pct(q['inaudible_flagged_frac'], 1)} of inaudibly wrong ones")
    if ties["base"] and ties["v7"]:
        print(f" also: S1 tie row {pct(R(ties['base']['official']), 2)} -> {pct(R(ties['v7']['official']), 2)}; "
              f"set-aside {pct(R(ties['base']['set_aside']), 2)} -> {pct(R(ties['v7']['set_aside']), 2)}")
    if rq:
        lg = rq["test_at_10pct_load"].get("logistic") or {}
        print(f" also: review queue re-calibrated under v7: candidate {rq['candidate_chosen_on_validation']}, test logistic at 10 % load "
              f"catches {pct(lg.get('audible_caught_frac'), 1)} (inaudible {pct(lg.get('inaudible_caught_frac'), 1)})")
    if missing:
        print(" MISSING INPUTS (each counts as a failed clause):")
        for m in missing:
            print("   -", m)
    failed = [k for k, ok in (("a", a_ok), ("b", b_ok), ("c", clause_c["ok"]), ("d", d_ok), ("e", e_ok), ("f", clause_f["ok"])) if not ok]
    print("VERDICT:", "ADOPT v7" if adopted else f"KEEP {base} (rule not met: {', '.join(failed)})")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    return 2 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
