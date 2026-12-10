"""Review queue v2 - the loop on the Sec. 7 bare feature (design record D21; iteration report 5).

v1 (bare) flagged a staff when its lowest token confidence fell below the threshold that gives a 10 % review load on
PRIMUS validation staves.  D20 showed what that catches on the held-out test staves: 74.8 % of the staves with an
*audible* error, but also 15.5 % of those whose only error is a tie or a barline - and two flags in three were spent on
staves a musician would not need to touch.  This script revisits the signal under one protocol:

* **label** - "this staff has an audible error" in the final system's output (tie rescoring applied;
  ``omr.eval.metrics.error_kinds``);
* **features** - ``omr.inference.postprocess.review_features``: the lowest confidence over *audible* tokens (notes, rests,
  clefs, key signatures) separately from the inaudible ones, the second lowest, mean log confidence, counts of
  low-confidence tokens, length, grace notes, accidentals, ties - everything a pipeline output already carries;
* **methods compared on the same split at the same load** - the v1 rule (lowest confidence of any token), the one-line
  rule "lowest confidence of an audible token", mean log confidence, a logistic regression on the features (shippable:
  fourteen coefficients) and a gradient-boosted reference (not shippable, reported as a ceiling);
* **protocol** - everything is chosen on PRIMUS *validation*: 5-fold out-of-fold scores for the learned models, the
  regularisation strength by the same criterion, and the load threshold = the validation quantile of the score.  The
  shippable method with the best validation audible catch at the 10 % load is the candidate.  **Verdict rule, written
  before the run:** adopt it if, on the test split at the 10 % load, it catches more of the audibly wrong staves than v1
  and flags no more of the inaudibly wrong ones.  The test split is read once per method.
* also reported - the same models and thresholds on the Camera-PrIMuS test staves (S2): a transfer check, nothing tuned.

    python scripts/review_queue_v2.py --out output/addons/review_queue_v2.json --ship assets/recognizer/review_queue_v2.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omr.eval.metrics import AUDIBLE_KINDS, error_kinds  # noqa: E402
from omr.inference.postprocess import REVIEW_FEATURES, load_tie_params, rescore_ties, review_features  # noqa: E402

LOADS = (0.05, 0.10, 0.20)
RULES = ("min_conf", "audible_min_conf", "mean_log_conf")
SHIPPABLE = RULES + ("logistic",)
C_GRID = (0.1, 1.0, 10.0)


def load_items(path):
    d = json.load(open(path))
    items = d["items"]
    ignore = set(d.get("ignore") or [])
    if ignore:
        for it in items:
            it["pred"] = [t for t in it["pred"] if t not in ignore]
            it["gt"] = [t for t in it["gt"] if t not in ignore]
    return items


def labels(items, params):
    preds = [rescore_ties(it["pred"], it["conf"], it["tie_gap"], **params) if params else list(it["pred"]) for it in items]
    wrong = np.array([list(p) != list(it["gt"]) for p, it in zip(preds, items)])
    audible = np.array([bool(error_kinds(p, it["gt"]) & set(AUDIBLE_KINDS)) if w else False
                        for p, it, w in zip(preds, items, wrong)])
    return preds, wrong, audible


def feature_matrix(items):
    # greedy tokens and confidences: what the pipeline has at review time
    return np.array([review_features(it["pred"], it["conf"]) for it in items], dtype=float)


def rule_scores(X, name):
    v = X[:, REVIEW_FEATURES.index(name)]
    return 1.0 - v if name.endswith("conf") else v


def threshold_for_load(scores, load):
    s = np.sort(scores)[::-1]
    return float(s[max(0, int(load * len(s)) - 1)])


def operating(scores, thr, wrong, audible):
    n = len(scores)
    flagged = scores >= thr
    inaud = wrong & ~audible
    aud_c, inaud_c = int((flagged & audible).sum()), int((flagged & inaud).sum())
    return {"threshold": thr, "flagged": int(flagged.sum()), "flagged_frac": float(flagged.mean()),
            "wrong": int(wrong.sum()), "wrong_caught": int((flagged & wrong).sum()),
            "wrong_caught_frac": float((flagged & wrong).sum() / max(1, wrong.sum())),
            "audible": int(audible.sum()), "audible_caught": aud_c, "audible_caught_frac": aud_c / max(1, int(audible.sum())),
            "inaudible": int(inaud.sum()), "inaudible_caught": inaud_c, "inaudible_caught_frac": inaud_c / max(1, int(inaud.sum())),
            "precision_audible": aud_c / max(1, int(flagged.sum())),
            "audible_escaped": int(audible.sum()) - aud_c,
            "audible_escaped_per_1000": 1000.0 * (int(audible.sum()) - aud_c) / max(1, n),
            "staves_right_after_review": 1.0 - (int(audible.sum()) - aud_c) / max(1, n)}


class _Logistic:
    """Logistic regression on standardised features (standardised inside both fit and predict)."""

    def __init__(self, C, mean, std):
        self.C, self.mean, self.std = C, mean, std

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.m = LogisticRegression(C=self.C, max_iter=5000).fit((X - self.mean) / self.std, y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba((X - self.mean) / self.std)

    @property
    def coef_(self):
        return self.m.coef_

    @property
    def intercept_(self):
        return self.m.intercept_


def fit_logistic(X, y, C, mean, std):
    return _Logistic(C, mean, std).fit(X, y)


def fit_gbm(X, y, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    m.fit(X, y)
    return m


def oof_scores(X, y, make, mean, std, folds=5, seed=0):
    from sklearn.model_selection import StratifiedKFold
    out = np.zeros(len(y))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        m = make(X[tr], y[tr])
        out[te] = m.predict_proba(X[te])[:, 1] if hasattr(m, "predict_proba") else m(X[te])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", default="output/postproc/v3_primus_val_ties.json", help="PRIMUS validation dump (everything is chosen here)")
    ap.add_argument("--apply", default="output/postproc/v3_primus_test_ties.json", help="PRIMUS test dump (S1, read once per method)")
    ap.add_argument("--transfer", default="output/postproc/v3_camera_test_ties.json", help="Camera-PrIMuS test dump (S2, same thresholds)")
    ap.add_argument("--tie-params", default="assets/recognizer/tie_rescoring_v3.json")
    ap.add_argument("--out", default="output/addons/review_queue_v2.json")
    ap.add_argument("--ship", default="", help="write the adopted model here (e.g. assets/recognizer/review_queue_v2.json); nothing is written if the verdict rule fails")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design-iteration", default="D21", help="label written into the shipped model: D21 = the fit on v3 (shipped 2026-10-30), D31 = the re-fit on the final reader v7")
    args = ap.parse_args(argv)

    params = load_tie_params(args.tie_params)
    val, test = load_items(args.calibrate), load_items(args.apply)
    _, vw, va = labels(val, params)
    _, tw, ta = labels(test, params)
    Xv, Xt = feature_matrix(val), feature_matrix(test)
    mean, std = Xv.mean(axis=0), Xv.std(axis=0)
    std[std == 0] = 1.0
    print(f"validation: {len(val)} staves, {vw.sum()} wrong, {va.sum()} audibly wrong; test: {len(test)} staves, {tw.sum()} wrong, {ta.sum()} audibly wrong")

    val_scores = {r: rule_scores(Xv, r) for r in RULES}
    cv = {}
    for C in C_GRID:
        s = oof_scores(Xv, va, lambda X, y, C=C: fit_logistic(X, y, C, mean, std), mean, std, seed=args.seed)
        cv[C] = operating(s, threshold_for_load(s, 0.10), vw, va)["audible_caught_frac"]
        print(f"  logistic C={C}: validation (out-of-fold) audible catch at 10 % load {cv[C]*100:.1f} %")
    best_C = max(C_GRID, key=lambda C: (cv[C], -abs(np.log10(C))))
    val_scores["logistic"] = oof_scores(Xv, va, lambda X, y: fit_logistic(X, y, best_C, mean, std), mean, std, seed=args.seed)
    val_scores["gbm_reference"] = oof_scores(Xv, va, lambda X, y: fit_gbm(X, y, args.seed), mean, std, seed=args.seed)
    validation = {m: {str(L): operating(s, threshold_for_load(s, L), vw, va) for L in LOADS} for m, s in val_scores.items()}
    for m in val_scores:
        o = validation[m]["0.1"]
        print(f"  val {m:16s} 10 % load: audible catch {o['audible_caught_frac']*100:.1f} %, inaudible {o['inaudible_caught_frac']*100:.1f} %, precision {o['precision_audible']*100:.1f} %")
    chosen = max(SHIPPABLE, key=lambda m: (validation[m]["0.1"]["audible_caught_frac"], -SHIPPABLE.index(m)))
    print(f"candidate chosen on validation: {chosen}")

    logit = fit_logistic(Xv, va, best_C, mean, std)
    gbm = fit_gbm(Xv, va, args.seed)
    full_val = {r: val_scores[r] for r in RULES}
    full_val["logistic"] = logit.predict_proba(Xv)[:, 1]
    full_val["gbm_reference"] = gbm.predict_proba(Xv)[:, 1]
    test_scores = {r: rule_scores(Xt, r) for r in RULES}
    test_scores["logistic"] = logit.predict_proba(Xt)[:, 1]
    test_scores["gbm_reference"] = gbm.predict_proba(Xt)[:, 1]
    thresholds = {m: {str(L): threshold_for_load(full_val[m], L) for L in LOADS} for m in full_val}
    test_res = {m: {str(L): operating(test_scores[m], thresholds[m][str(L)], tw, ta) for L in LOADS} for m in test_scores}
    for m in test_scores:
        o = test_res[m]["0.1"]
        print(f"  TEST {m:16s} 10 % load: flags {o['flagged_frac']*100:.1f} %, audible catch {o['audible_caught_frac']*100:.1f} %, "
              f"inaudible {o['inaudible_caught_frac']*100:.1f} %, precision {o['precision_audible']*100:.1f} %, "
              f"audible errors escaping {o['audible_escaped_per_1000']:.1f} per 1,000 staves")

    v1, cand = test_res["min_conf"]["0.1"], test_res[chosen]["0.1"]
    adopted = chosen != "min_conf" and cand["audible_caught"] > v1["audible_caught"] and cand["inaudible_caught"] <= v1["inaudible_caught"]
    verdict = {"rule": "adopt the validation-chosen shippable method if, on the test split at the 10 % load, it catches more audibly wrong staves than v1 and flags no more inaudibly wrong ones",
               "candidate": chosen, "v1_audible_caught": v1["audible_caught"], "candidate_audible_caught": cand["audible_caught"],
               "v1_inaudible_caught": v1["inaudible_caught"], "candidate_inaudible_caught": cand["inaudible_caught"], "adopted": bool(adopted)}
    print("verdict:", "ADOPTED" if adopted else "NOT adopted", json.dumps({k: v for k, v in verdict.items() if k != "rule"}))

    transfer = None
    if args.transfer and os.path.exists(args.transfer):
        cam = load_items(args.transfer)
        _, cw, ca = labels(cam, params)
        Xc = feature_matrix(cam)
        cam_scores = {r: rule_scores(Xc, r) for r in RULES}
        cam_scores["logistic"] = logit.predict_proba(Xc)[:, 1]
        cam_scores["gbm_reference"] = gbm.predict_proba(Xc)[:, 1]
        transfer = {"source": args.transfer, "n": len(cam), "wrong": int(cw.sum()), "audible": int(ca.sum()),
                    "methods": {m: {str(L): operating(cam_scores[m], thresholds[m][str(L)], cw, ca) for L in LOADS} for m in cam_scores}}
        for m in cam_scores:
            o = transfer["methods"][m]["0.1"]
            print(f"  S2   {m:16s} S1's 10 % threshold: flags {o['flagged_frac']*100:.1f} %, audible catch {o['audible_caught_frac']*100:.1f} %, inaudible {o['inaudible_caught_frac']*100:.1f} %")

    model = None
    if chosen == "logistic":
        model = {"method": "logistic", "features": list(REVIEW_FEATURES), "mean": mean.tolist(), "std": std.tolist(),
                 "coef": logit.coef_[0].tolist(), "intercept": float(logit.intercept_[0]), "C": best_C}
    elif chosen in RULES:
        model = {"method": chosen}
    if model:
        model.update({"label": "audible error (pitch / rhythm) in the final system's output, tie rescoring applied",
                      "load": 0.10, "threshold": thresholds[chosen]["0.1"], "thresholds": thresholds[chosen],
                      "fitted_on": args.calibrate, "created": _dt.date.today().isoformat(), "design_iteration": args.design_iteration})
    rep = {"protocol": __doc__.split("\n\n")[1] if __doc__ else "", "calibrated_on": args.calibrate, "applied_to": args.apply,
           "tie_params": params, "features": list(REVIEW_FEATURES), "methods": list(test_scores), "shippable": list(SHIPPABLE),
           "logistic_C_grid": {str(C): cv[C] for C in C_GRID}, "logistic_C": best_C,
           "logistic_coefficients": dict(zip(REVIEW_FEATURES, logit.coef_[0].tolist())),
           "validation": {"n": len(val), "wrong": int(vw.sum()), "audible": int(va.sum()), "methods": validation},
           "test": {"n": len(test), "wrong": int(tw.sum()), "audible": int(ta.sum()), "thresholds_from_validation": thresholds, "methods": test_res},
           "transfer_S2": transfer, "verdict": verdict, "model": model}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(rep, open(args.out, "w"), indent=1)
    print("wrote", args.out)
    if args.ship:
        if adopted and model:
            os.makedirs(os.path.dirname(args.ship) or ".", exist_ok=True)
            json.dump(model, open(args.ship, "w"), indent=1)
            print("shipped", args.ship)
        else:
            print("not shipped (verdict rule failed or v1 kept)")


if __name__ == "__main__":
    main()
