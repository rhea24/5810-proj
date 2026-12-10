"""D27 - the ensemble, measured on PRIMUS validation and judged under a bar written before any test read.

Readers v2-v6 are successive fine-tunes of one CRNN (runs/crnn_v*/args.json,
the --init chain), so a committee of them can be scored without a GPU: every member's greedy decode of the validation
staves is archived with its per-token confidences and tie-gap probabilities (output/postproc/v*_primus_val_ties.json,
written by omr.eval.evaluate_recognizer --dump-tie-scores).  Before any combination rule is built, this script asks what
the best possible one could recover - the oracle, which knows the ground truth - and what a blind one risks:

* each member is scored as it would ship: the shipped tie rule (assets/recognizer/tie_rescoring_v5.json, applied by
  omr.inference.postprocess.rescore_ties to the member's own greedy decode, confidences and tie gaps; v3, v4 and v5 were
  tuned to the same thresholds), then staves exact / wrong / audibly wrong (omr.eval.metrics.error_kinds, AUDIBLE_KINDS);
* per member set, with v5 as the base: the staves where every decode is identical; the ORACLE EXACT ceiling (base wrong,
  some member exact); the ORACLE AUDIBLE ceiling (base audibly wrong, some member without an audible error); the RISK POOL
  (base exact or inaudibly wrong, some member audibly wrong - what a selector that is not an oracle can lose); the
  plurality vote over identical sequences with the base breaking ties (the 3-way majority vote of the review); the odd
  member out; and the oracle per category (gracenote, tie): the token errors left if, on every staff, the member with the
  fewest errors of that category were chosen;
* the archived inference-time ensembles are copied in with their paths, so the record cites one artifact:
  output/ensemble/val.json (per-staff pick by mean log confidence and vertical-shift TTA; v2/v3/v4 on the 8,768
  validation staves) and output/ensemble/smoke.json (frame-wise posterior averaging of v3+v4 on 300 validation staves).

Pre-declared bar (plan of 2026-11-01 19:40, written before this script ran; rule 8 of the design record):

    an ensemble is run on test only if the validation oracle ceiling on audibly wrong staves is >= 2.5x the minimum
    effect of -10 % (i.e. >= 25 % of the base's audibly wrong staves recoverable) AND the risk pool is smaller than
    the ceiling.

The oracle bounds every selection rule from above, so a member set that fails the bar is rejected without a test read;
one that passes would be the set to build a selector for, chosen on validation only, read once on test.

    python scripts/d27_ensemble_oracle.py                         # members v2..v9 found in output/postproc, base v5
    python scripts/d27_ensemble_oracle.py --members v3,v4,v5,v6   # once output/postproc/v6_primus_val_ties.json exists
    python scripts/d27_ensemble_oracle.py --self-test             # the logic on synthetic staves; no dump is read

Artifact: output/ensemble/oracle_val.json.  Pure python, one process, no torch; validation only.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import math
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

from omr.eval.metrics import AUDIBLE_KINDS, error_kinds, evaluate_sequences, per_category_errors, staff_level_summary  # noqa: E402
from omr.inference.postprocess import load_tie_params, rescore_ties  # noqa: E402

RECORD = "D27"
DUMP_PATTERN = "output/postproc/{m}_primus_val_ties.json"
DEFAULT_TIE = "assets/recognizer/tie_rescoring_v5.json"
CATEGORIES = ("gracenote", "tie")
ERROR_CATS = ("note", "gracenote", "barline", "tie", "timeSignature", "clef", "keySignature", "rest", "multirest")
AUD = set(AUDIBLE_KINDS)
BAR = {
    "text": "an ensemble is run on test only if the validation oracle ceiling on audibly wrong staves is >= 2.5x the "
            "minimum effect of -10 % (i.e. >= 25 % of the base's audibly wrong staves recoverable) AND the risk pool is "
            "smaller than the ceiling",
    "minimum_effect_relative": -0.10,
    "multiple_of_minimum_effect": 2.5,
    "ceiling_share_required": 0.25,
    "ceiling": "staves the base reads with an audible error on which some member has no audible error",
    "risk_pool": "staves the base reads exactly or with an inaudible error on which some member has an audible error",
    "risk_rule": "risk_pool < ceiling (strictly)",
    "declared": "plan_v2.md, 2026-11-01 19:40, before this script was written or run (rule 8)",
}
PLAN_SETS = (("v3", "v4", "v5"), ("v4", "v5"), ("v2", "v3", "v4", "v5"))
PLAN_MEMBERS = ("v2", "v3", "v4", "v5", "v6")
ARCHIVED = ("output/ensemble/val.json", "output/ensemble/smoke.json")


def parse_members(spec: str, pattern: str = DUMP_PATTERN):
    if spec.strip() == "auto":
        names = [f"v{k}" for k in range(2, 10)]
        return [(m, pattern.format(m=m)) for m in names if os.path.exists(pattern.format(m=m))]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, path = part.split("=", 1) if "=" in part else (part, pattern.format(m=part))
        out.append((name.strip(), path.strip()))
    return out


def parse_sets(spec: str):
    return [tuple(m.strip() for m in s.split("+") if m.strip()) for s in spec.split(";") if s.strip()]


def default_sets(available, base: str):
    later = [m for m in available if m not in ("v2", "v3", "v4", "v5")]
    sets = []
    for s in PLAN_SETS:
        sets.append(s)
        acc = s
        for e in later:
            acc = acc + (e,)
            sets.append(acc)
    for e in later:
        if e != base:
            sets.append((base, e))
    seen, out = set(), []
    for s in sets:
        if s not in seen:
            seen.add(s); out.append(s)
    return out


def load_member(path: str, tie_params):
    d = json.load(open(path))
    items = {}
    rescored_ties = 0
    for it in d["items"]:
        p = list(it["pred"])
        if tie_params:
            q = rescore_ties(p, it.get("conf", []), it.get("tie_gap", []), **tie_params)
            rescored_ties += (q.count("tie") != p.count("tie"))
            p = q
        items[it["id"]] = (p, list(it["gt"]))
    meta = {k: d[k] for k in ("ckpt", "index", "split", "n") if k in d}
    meta["staves_whose_tie_count_the_rule_changed"] = rescored_ties
    return items, meta


class StaffScorer:
    """Per-staff scores memoised by (staff id, decoded sequence)."""

    def __init__(self, gt):
        self.gt = gt
        self._kinds, self._cats = {}, {}

    def kinds(self, sid, seq):
        key = (sid, tuple(seq))
        if key not in self._kinds:
            self._kinds[key] = frozenset() if list(seq) == self.gt[sid] else frozenset(error_kinds(seq, self.gt[sid]))
        return self._kinds[key]

    def audible(self, sid, seq) -> bool:
        return bool(self.kinds(sid, seq) & AUD)

    def cat_errors(self, sid, seq):
        key = (sid, tuple(seq))
        if key not in self._cats:
            if list(seq) == self.gt[sid]:
                self._cats[key] = {c: 0 for c in CATEGORIES}
            else:
                c = per_category_errors([seq], [self.gt[sid]])
                self._cats[key] = {k: (c[k]["sub"] + c[k]["del"] + c[k]["ins"]) if k in c else 0 for k in CATEGORIES}
        return self._cats[key]


def strip_final(seq):
    return list(seq[:-1]) if seq and seq[-1] == "barline" else list(seq)


def summarize(preds, gts, ids, scorer: StaffScorer):
    staff = staff_level_summary(preds, gts)
    met = evaluate_sequences(preds, gts)
    met2 = evaluate_sequences([strip_final(p) for p in preds], [strip_final(g) for g in gts])
    cats = per_category_errors(preds, gts)
    audible = sum(1 for sid, p in zip(ids, preds) if scorer.audible(sid, p))
    assert audible == staff["audible"], (audible, staff["audible"])
    return {"n": len(gts), "exact": staff["exact"], "wrong": staff["wrong"], "audible": staff["audible"],
            "pitch": staff["pitch"], "rhythm": staff["rhythm"], "tie_only": staff["tie_only"],
            "notation_only": staff["notation_only"], "tie_notation": staff["tie_notation"],
            "frac_exact": staff["frac_exact"], "frac_audible": staff["frac_audible"],
            "SER": met["SER"], "SeqER": met["SeqER"], "NLA": met["NLA"], "SER_final_barline_set_aside": met2["SER"],
            "errors": {k: (cats[k]["sub"] + cats[k]["del"] + cats[k]["ins"]) if k in cats else 0 for k in ERROR_CATS},
            "categories": {k: cats.get(k, {"total": 0, "sub": 0, "del": 0, "ins": 0}) for k in CATEGORIES}}


def plurality_vote(seqs, members, base):
    T = {m: tuple(seqs[m]) for m in members}
    cnt = Counter(T.values())
    best = max(cnt.values())
    if cnt[T[base]] == best:
        return seqs[base]
    return next(seqs[m] for m in members if cnt[T[m]] == best)


def analyse_set(members, base, R, gt, ids, scorer: StaffScorer):
    members = tuple(members)
    assert base in members
    others = [m for m in members if m != base]
    gts = [gt[s] for s in ids]
    c = Counter()
    rec_exact_by = Counter(); rec_aud_by = Counter(); risk_aud_by = Counter(); risk_exact_by = Counter()
    cat = {k: Counter() for k in CATEGORIES}
    odd = {m: Counter() for m in members}
    vote_preds = []
    for sid in ids:
        g = gt[sid]
        S = {m: R[m][sid] for m in members}
        T = {m: tuple(S[m]) for m in members}
        distinct = len(set(T.values()))
        c["identical"] += distinct == 1
        ex = {m: S[m] == g for m in members}
        au = {m: scorer.audible(sid, S[m]) for m in members}
        if ex[base]:
            c["base_exact"] += 1
            if any(not ex[m] for m in others):
                c["risk_pool_exact"] += 1
                for m in others:
                    risk_exact_by[m] += not ex[m]
        else:
            c["base_wrong"] += 1
            if any(ex[m] for m in others):
                c["recoverable_exact"] += 1
                for m in others:
                    rec_exact_by[m] += ex[m]
        if au[base]:
            c["base_audible"] += 1
            if any(not au[m] for m in others):
                c["recoverable_audible"] += 1
                for m in others:
                    rec_aud_by[m] += not au[m]
        else:
            c["base_inaudible"] += 1
            if any(au[m] for m in others):
                c["risk_pool_audible"] += 1
                for m in others:
                    risk_aud_by[m] += au[m]
        vote_preds.append(plurality_vote(S, members, base))
        ce = {m: scorer.cat_errors(sid, S[m]) for m in members}
        for k in CATEGORIES:
            cat[k]["base_errors"] += ce[base][k]
            cat[k]["oracle_errors"] += min(ce[m][k] for m in members)
            if ce[base][k] > 0:
                cat[k]["base_staves_with_error"] += 1
                cat[k]["recoverable_staves"] += any(ce[m][k] == 0 for m in others)
            elif any(ce[m][k] > 0 for m in others):
                cat[k]["risk_staves"] += 1
        if len(members) >= 3:
            if distinct == len(members):
                c["all_differ"] += 1
            elif distinct == 2:
                for m in members:
                    rest = {T[o] for o in members if o != m}
                    if len(rest) == 1 and T[m] not in rest:
                        odd[m]["staves"] += 1
                        odd[m]["odd_member_exact" if ex[m] else ("others_exact" if next(iter(rest)) == tuple(g) else "neither_exact")] += 1
    vote = summarize(vote_preds, gts, ids, scorer)
    base_row = summarize([R[base][s] for s in ids], gts, ids, scorer)
    n_aud, ceil_ = c["base_audible"], c["recoverable_audible"]
    risk = c["risk_pool_audible"]
    share = ceil_ / n_aud if n_aud else 0.0
    ceiling_ok = n_aud > 0 and share >= BAR["ceiling_share_required"]
    risk_ok = risk < ceil_
    res = {
        "members": list(members), "base": base, "n": len(ids),
        "all_identical": c["identical"], "not_identical": len(ids) - c["identical"],
        "exact": {"base": c["base_exact"], "base_wrong": c["base_wrong"], "recoverable": c["recoverable_exact"],
                  "oracle": c["base_exact"] + c["recoverable_exact"],
                  "share_of_base_wrong": (c["recoverable_exact"] / c["base_wrong"]) if c["base_wrong"] else 0.0,
                  "recoverable_by_member": {m: rec_exact_by[m] for m in others},
                  "risk_pool": c["risk_pool_exact"], "risk_pool_by_member": {m: risk_exact_by[m] for m in others}},
        "audible": {"base": n_aud, "recoverable": ceil_, "oracle": n_aud - ceil_, "share_of_base_audible": share,
                    "recoverable_by_member": {m: rec_aud_by[m] for m in others},
                    "base_inaudible": c["base_inaudible"], "risk_pool": risk,
                    "risk_pool_by_member": {m: risk_aud_by[m] for m in others}},
        "majority_vote": {"rule": f"{len(members)}-way plurality over identical sequences; {base} breaks ties",
                          **vote,
                          "delta_vs_base": {k: vote[k] - base_row[k] for k in ("exact", "wrong", "audible")},
                          "delta_errors_vs_base": {k: vote["errors"][k] - base_row["errors"][k] for k in ERROR_CATS}},
        "categories": {k: {"base_errors": cat[k]["base_errors"], "oracle_errors": cat[k]["oracle_errors"],
                           "vote_errors": vote["errors"][k],
                           "share_removed_by_oracle": (1 - cat[k]["oracle_errors"] / cat[k]["base_errors"]) if cat[k]["base_errors"] else 0.0,
                           "base_staves_with_error": cat[k]["base_staves_with_error"],
                           "recoverable_staves": cat[k]["recoverable_staves"], "risk_staves": cat[k]["risk_staves"]}
                       for k in CATEGORIES},
        "bar": {"ceiling": ceil_, "base_audible": n_aud, "ceiling_share": share,
                "ceiling_required": int(math.ceil(BAR["ceiling_share_required"] * n_aud)),
                "ceiling_ok": bool(ceiling_ok), "risk_pool": risk, "risk_ok": bool(risk_ok),
                "passes": bool(ceiling_ok and risk_ok)},
    }
    if len(members) >= 3:
        res["disagreement"] = {"all_differ": c["all_differ"],
                               "odd_one_out": {m: {k: odd[m][k] for k in ("staves", "odd_member_exact", "others_exact", "neither_exact")}
                                               for m in members}}
    return res


def _kind(name, row):
    if name.startswith("pick"):
        return "per-staff pick: the reader whose decode has the highest mean log confidence"
    if len(row["models"]) == 1 and len(row["shifts"]) == 1:
        return "single reader (control)"
    if len(row["models"]) == 1:
        return "TTA: CTC posteriors averaged over vertically shifted copies of the staff"
    return "frame-wise CTC posterior averaging over readers"


def archived(path: str):
    if not os.path.exists(path):
        return {"path": path, "missing": True}
    d = json.load(open(path))
    control = next((r for n, r in d["configs"].items() if _kind(n, r) == "single reader (control)"), None)
    rows = {}
    for name, row in d["configs"].items():
        r = {"kind": _kind(name, row), "models": row["models"], "shifts": row["shifts"], "SER": row["SER"],
             "SER_final_barline_set_aside": row["SER_final_barline_set_aside"], "NLA": row["NLA"],
             "staff_level": {k: row["staff_level"][k] for k in ("n", "exact", "wrong", "audible", "tie_only", "notation_only", "tie_notation")},
             "errors": row["errors"]}
        if control is not None and row is not control:
            r["delta_vs_control"] = {"exact": row["staff_level"]["exact"] - control["staff_level"]["exact"],
                                     "audible": row["staff_level"]["audible"] - control["staff_level"]["audible"],
                                     "SER": row["SER"] - control["SER"],
                                     "errors": {k: row["errors"][k] - control["errors"][k] for k in row["errors"]}}
        rows[name] = r
    return {"path": path, "split": d["split"], "n": d["n"], "models": d["models"], "tie_rescoring": d["tie_rescoring"],
            "seconds": d.get("seconds"), "configs": rows}


def peak_rss_mb():
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / 2 ** 20, 1)
    except Exception:
        pass
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


def fmt_set(s):
    return "{" + ",".join(s) + "}"


def print_set(r):
    a, e, v, b = r["audible"], r["exact"], r["majority_vote"], r["bar"]
    print(f"\n== member set {fmt_set(r['members'])}  (base {r['base']}, {r['n']} staves) ==")
    print(f" identical decodes on {r['all_identical']} staves ({100 * r['all_identical'] / r['n']:.2f} %); differ on {r['not_identical']}")
    print(f" exact:   base {e['base']}  wrong {e['base_wrong']}  oracle {e['oracle']} (+{e['recoverable']} = {100 * e['share_of_base_wrong']:.1f} % of the wrong ones; "
          f"by member {e['recoverable_by_member']})  risk pool {e['risk_pool']} {e['risk_pool_by_member']}")
    print(f" audible: base {a['base']}  oracle {a['oracle']} (ceiling {a['recoverable']} = {100 * a['share_of_base_audible']:.1f} %; "
          f"by member {a['recoverable_by_member']})  risk pool {a['risk_pool']} {a['risk_pool_by_member']}")
    print(f" vote ({v['rule']}): exact {v['exact']} ({v['delta_vs_base']['exact']:+d})  audible {v['audible']} ({v['delta_vs_base']['audible']:+d})  "
          f"SER {100 * v['SER']:.3f} %  grace {v['errors']['gracenote']} ({v['delta_errors_vs_base']['gracenote']:+d})  tie {v['errors']['tie']} ({v['delta_errors_vs_base']['tie']:+d})")
    for k, ck in r["categories"].items():
        print(f" {k:9s}: base errors {ck['base_errors']}  oracle {ck['oracle_errors']} (-{100 * ck['share_removed_by_oracle']:.1f} %)  vote {ck['vote_errors']}  "
              f"staves with an error {ck['base_staves_with_error']}, recoverable {ck['recoverable_staves']}, risk {ck['risk_staves']}")
    if "disagreement" in r:
        d = r["disagreement"]
        print(f" disagreement: all differ {d['all_differ']}; odd one out " +
              "; ".join(f"{m} {o['staves']} (odd exact {o['odd_member_exact']}, others exact {o['others_exact']}, neither {o['neither_exact']})"
                        for m, o in d["odd_one_out"].items()))
    print(f" bar: ceiling {b['ceiling']} of {b['base_audible']} = {100 * b['ceiling_share']:.1f} % (needs >= {b['ceiling_required']} = 25 %) -> {'ok' if b['ceiling_ok'] else 'FAIL'};"
          f" risk pool {b['risk_pool']} < ceiling {b['ceiling']} -> {'ok' if b['risk_ok'] else 'FAIL'};  {'PASSES' if b['passes'] else 'does not pass'}")


def run(args):
    t0 = time.time()
    tie_params = load_tie_params(args.tie_rescoring or None)
    requested = parse_members(args.members)
    if args.members.strip() == "auto":
        found = {n for n, _ in requested}
        requested += [(m, DUMP_PATTERN.format(m=m)) for m in PLAN_MEMBERS if m not in found]
    R, members, meta, unavailable = {}, [], {}, {}
    for m, path in requested:
        if not os.path.exists(path):
            info = {"dump": path, "reason": f"{path} does not exist - no validation decode of {m} with confidences and tie "
                    f"gaps was ever archived",
                    "dumps_that_exist": sorted(p.replace("\\", "/") for p in glob.glob(f"output/postproc/{m}_*.json"))}
            if m == "v2" and os.path.exists("output/ensemble/val_dump.json"):
                info["note"] = ("output/ensemble/val_dump.json (the archived pick/TTA run) holds only the v4, TTA and pick "
                                "configurations, not a plain v2 decode; v2's only dumps are test-split ones, which no member "
                                "choice may read")
            if m == "v6":
                info["note"] = "written by scripts/run_v6_chain.sh (D26) when the v6 run finishes; rerun with --members v3,v4,v5,v6"
            unavailable[m] = info
            continue
        R[m], meta[m] = load_member(path, tie_params)
        meta[m]["dump"] = path
        members.append(m)
        print(f"loaded {m}: {len(R[m])} staves from {path}  ({time.time() - t0:.0f}s)", flush=True)
    base = args.base
    if base not in members:
        sys.exit(f"base {base} is not among the loaded members {members}")
    ids = [s for s in R[base] if all(s in R[m] for m in members)]
    gt = {s: R[base][s][1] for s in ids}
    mismatched = sum(1 for m in members for s in ids if R[m][s][1] != gt[s])
    if mismatched:
        sys.exit(f"{mismatched} staves carry a different ground truth in different dumps; the dumps are not comparable")
    R = {m: {s: R[m][s][0] for s in ids} for m in members}
    scorer = StaffScorer(gt)
    gts = [gt[s] for s in ids]
    print(f"common staves {len(ids)}; tie rule {args.tie_rescoring}: {tie_params}", flush=True)

    per_member = {}
    for m in members:
        per_member[m] = {**meta[m], **summarize([R[m][s] for s in ids], gts, ids, scorer)}
        r = per_member[m]
        print(f" {m}: exact {r['exact']}  wrong {r['wrong']}  audible {r['audible']}  SER {100 * r['SER']:.3f} %  "
              f"(final barline aside {100 * r['SER_final_barline_set_aside']:.3f} %)  grace {r['errors']['gracenote']}  tie {r['errors']['tie']}  "
              f"note {r['errors']['note']}  ({time.time() - t0:.0f}s)", flush=True)

    wanted = parse_sets(args.sets) if args.sets else default_sets(members, base)
    sets, sets_unavailable = {}, {}
    for s in wanted:
        missing = [m for m in s if m not in members]
        if base not in s:
            sets_unavailable[fmt_set(s)] = {"members": list(s), "reason": f"the base {base} is not a member"}
        elif missing:
            sets_unavailable[fmt_set(s)] = {"members": list(s), "missing": missing,
                                            "reason": "no validation dump for " + ", ".join(missing)}
        else:
            sets[fmt_set(s)] = analyse_set(s, base, R, gt, ids, scorer)
            print_set(sets[fmt_set(s)])

    passing = [k for k, r in sets.items() if r["bar"]["passes"]]
    best = max(sets.values(), key=lambda r: r["bar"]["ceiling_share"]) if sets else None
    if passing:
        verdict = (f"BAR MET by {', '.join(passing)}: build the selector on validation for the smallest passing set and read "
                   f"the test split once")
    elif best is not None:
        verdict = (f"REJECTED - no member set reaches the bar: the best oracle ceiling on audibly wrong staves is "
                   f"{best['bar']['ceiling']} of {best['bar']['base_audible']} ({100 * best['bar']['ceiling_share']:.1f} %, "
                   f"{fmt_set(best['members'])}) against the 25 % required ({best['bar']['ceiling_required']} staves), and its "
                   f"risk pool is {best['bar']['risk_pool']}; no ensemble is run on the test split")
    else:
        verdict = "no member set could be measured"
    print("\nVERDICT:", verdict)

    out = {
        "record": RECORD,
        "title": "the ensemble of successive readers, measured on PRIMUS validation by its oracle ceilings and judged under a pre-declared bar",
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "script": "scripts/d27_ensemble_oracle.py",
        "command": "python " + " ".join(os.path.relpath(a, ROOT) if os.path.isabs(a) and os.path.exists(a) else a for a in sys.argv),
        "split": "val",
        "n_common_staves": len(ids),
        "base": base,
        "tie_rescoring": {"path": args.tie_rescoring, "params": tie_params,
                          "applied": "omr.inference.postprocess.rescore_ties on every member's archived greedy decode, "
                                     "with that member's own confidences and tie-gap probabilities, before any scoring"},
        "scoring": {"audible": "omr.eval.metrics.error_kinds(pred, gt) & AUDIBLE_KINDS " + str(tuple(AUDIBLE_KINDS)),
                    "exact": "pred == gt", "categories": "omr.eval.metrics.per_category_errors, sub + del + ins by ground-truth category",
                    "vote": "plurality over identical decoded sequences; the base's sequence whenever it is among the most frequent"},
        "bar": BAR,
        "members": per_member,
        "members_unavailable": unavailable,
        "sets": sets,
        "sets_unavailable": sets_unavailable,
        "verdict": {"passing_sets": passing, "rejected": not passing, "text": verdict},
        "archived_inference_time_ensembles": {
            "note": "GPU runs of scripts/eval_ensemble_tta.py on 2026-11-01 (members v2/v3/v4, tie rule v4, base v4 of the time); "
                    "copied here with their paths so the record cites one artifact",
            **{os.path.basename(p).replace(".json", ""): archived(p) for p in ARCHIVED}},
        "seconds": round(time.time() - t0, 1),
        "peak_rss_mb": peak_rss_mb(),
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {args.out}  ({out['seconds']}s, peak RSS {out['peak_rss_mb']} MB)")
    return out


def self_test():
    gt = {"s1": ["clef-G2", "note-C4_quarter", "barline"],
          "s2": ["clef-G2", "note-D4_quarter", "note-D4_quarter", "barline"],
          "s3": ["clef-G2", "note-E4_half", "note-E4_half"],
          "s4": ["clef-F4", "rest-quarter", "note-G3_quarter"],
          "s5": ["gracenote-D5_eighth", "note-C5_quarter"],
          "s6": ["clef-G2", "note-A4_quarter", "barline"]}
    ids = list(gt)
    base = {"s1": gt["s1"], "s2": ["clef-G2", "note-D4_quarter", "note-E4_quarter", "barline"],
            "s3": ["clef-G2", "note-E4_half", "tie", "note-E4_half"], "s4": gt["s4"],
            "s5": ["gracenote-E5_eighth", "note-C5_quarter"], "s6": gt["s6"]}
    m1 = {"s1": gt["s1"], "s2": gt["s2"], "s3": base["s3"], "s4": gt["s4"],
          "s5": ["gracenote-D5_sixteenth", "note-C5_quarter"], "s6": ["clef-G2", "note-B4_quarter", "barline"]}
    m2 = {"s1": ["clef-G2", "note-E4_quarter", "barline"], "s2": base["s2"], "s3": base["s3"], "s4": gt["s4"],
          "s5": ["gracenote-D5_eighth", "note-C5_quarter", "tie"], "s6": m1["s6"]}
    R = {"v5": base, "m1": m1, "m2": m2}
    sc = StaffScorer(gt)
    r = analyse_set(("v5", "m1", "m2"), "v5", R, gt, ids, sc)
    exp = {"all_identical": 2, ("exact", "base"): 3, ("exact", "base_wrong"): 3, ("exact", "recoverable"): 1, ("exact", "oracle"): 4,
           ("exact", "risk_pool"): 2, ("audible", "base"): 2, ("audible", "recoverable"): 2, ("audible", "risk_pool"): 2,
           ("majority_vote", "exact"): 2, ("majority_vote", "audible"): 3, ("bar", "ceiling_ok"): True, ("bar", "risk_ok"): False,
           ("bar", "passes"): False}
    for k, v in exp.items():
        got = r[k] if isinstance(k, str) else r[k[0]][k[1]]
        assert got == v, (k, got, v)
    assert r["categories"]["gracenote"] == {"base_errors": 1, "oracle_errors": 0, "vote_errors": 1, "share_removed_by_oracle": 1.0,
                                            "base_staves_with_error": 1, "recoverable_staves": 1, "risk_staves": 0}, r["categories"]["gracenote"]
    assert r["categories"]["tie"]["base_errors"] == 1 and r["categories"]["tie"]["oracle_errors"] == 1 and r["categories"]["tie"]["recoverable_staves"] == 0
    assert r["categories"]["tie"]["risk_staves"] == 1, r["categories"]["tie"]  # s5: m2 adds a tie where the base has none
    d = r["disagreement"]
    assert d["all_differ"] == 1 and d["odd_one_out"]["m2"]["staves"] == 1 and d["odd_one_out"]["m2"]["others_exact"] == 1
    assert d["odd_one_out"]["m1"]["odd_member_exact"] == 1 and d["odd_one_out"]["v5"]["odd_member_exact"] == 1, d
    r2 = analyse_set(("v5", "m1"), "v5", R, gt, ids, sc)
    assert r2["all_identical"] == 3 and r2["majority_vote"]["exact"] == 3 and r2["majority_vote"]["audible"] == 2
    assert r2["audible"]["recoverable"] == 1 and r2["audible"]["risk_pool"] == 1 and r2["bar"]["passes"] is False
    assert r2["exact"]["recoverable_by_member"] == {"m1": 1} and r2["audible"]["risk_pool_by_member"] == {"m1": 1}
    S4 = {"a": [1], "b": [2], "c": [1], "d": [2]}
    assert plurality_vote(S4, ("a", "b", "c", "d"), "b") == [2] and plurality_vote(S4, ("a", "b", "c", "d"), "a") == [1]
    assert plurality_vote({"a": [1], "b": [2], "c": [2], "d": [2]}, ("a", "b", "c", "d"), "a") == [2]
    tp = load_tie_params(DEFAULT_TIE) or {"t_ins": 0.05, "t_del": 0.7, "t_del_same": None}
    toks = ["clef-G2", "note-E4_half", "barline", "note-E4_half", "note-F4_quarter", "tie", "note-G4_quarter"]
    conf = [1.0, 0.99, 0.9, 0.99, 0.99, 0.3, 0.99]
    gap = [0.0, 0.0, 0.0, 0.06, 0.0, 0.0, 0.0, 0.0]
    assert rescore_ties(toks, conf, gap, **tp) == ["clef-G2", "note-E4_half", "tie", "barline", "note-E4_half", "note-F4_quarter", "note-G4_quarter"]
    assert parse_sets("v3+v4+v5;v4+v5") == [("v3", "v4", "v5"), ("v4", "v5")]
    assert default_sets(["v3", "v4", "v5"], "v5") == [("v3", "v4", "v5"), ("v4", "v5"), ("v2", "v3", "v4", "v5")]
    assert default_sets(["v3", "v4", "v5", "v6"], "v5") == [("v3", "v4", "v5"), ("v3", "v4", "v5", "v6"), ("v4", "v5"), ("v4", "v5", "v6"),
                                                            ("v2", "v3", "v4", "v5"), ("v2", "v3", "v4", "v5", "v6"), ("v5", "v6")]
    assert ("v6", "v6") not in default_sets(["v3", "v4", "v5", "v6"], "v6") and ("v3", "v4", "v5", "v6") in default_sets(["v3", "v4", "v5", "v6"], "v6")
    assert parse_members("v3,v6=x/y.json") == [("v3", DUMP_PATTERN.format(m="v3")), ("v6", "x/y.json")]
    print("SELF-TEST OK: 3-member set -> identical", r["all_identical"], "| exact base/oracle", r["exact"]["base"], r["exact"]["oracle"],
          "| audible base/ceiling/risk", r["audible"]["base"], r["audible"]["recoverable"], r["audible"]["risk_pool"],
          "| vote exact/audible", r["majority_vote"]["exact"], r["majority_vote"]["audible"],
          "| bar ceiling_ok/risk_ok/passes", r["bar"]["ceiling_ok"], r["bar"]["risk_ok"], r["bar"]["passes"],
          "| 2-member set identical/ceiling/risk", r2["all_identical"], r2["audible"]["recoverable"], r2["audible"]["risk_pool"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--members", default="auto", help="'auto' (every v2..v9 with a dump at %s) or 'v3,v4,v5,v6' / 'v6=path.json'" % DUMP_PATTERN)
    ap.add_argument("--base", default="v5", help="the reader the ensemble would have to beat (ties in the vote go to it)")
    ap.add_argument("--sets", default="", help="'v3+v4+v5;v4+v5' (default: the plan's sets, each also with v6.. appended when loaded)")
    ap.add_argument("--tie-rescoring", default=DEFAULT_TIE, help="tie thresholds applied to every member's greedy decode ('' = none)")
    ap.add_argument("--out", default="output/ensemble/oracle_val.json")
    ap.add_argument("--self-test", action="store_true", help="check the set logic on synthetic staves and exit")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return
    run(args)


if __name__ == "__main__":
    main()
