"""Iteration 9: the review list's confidence model on page staves instead of isolated staves.

    python scripts/final_iters/it9_review.py [after]
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from omr.eval.metrics import AUDIBLE_KINDS, align, error_kinds  # noqa: E402
from omr.inference.postprocess import load_review_model, review_features, review_score  # noqa: E402

OUT = "output/final_iters/it9"
IGNORE = {"keySignature-CM"}
T = "output/final_iters"
TEST = {"P1 clean": f"{T}/test/pages_clean_staves.json", "P1 photo": f"{T}/test/pages_photo_staves.json",
        "P2 clean": f"{T}/test/corpus_clean_staves.json", "P2 photo": f"{T}/test/corpus_photo_staves.json"}
DEV = {"dev synth clean": f"{T}/dev/synth_clean_staves.json", "dev synth photo": f"{T}/dev/synth_photo_staves.json"}
DEV_REAL = {"dev real clean (v8 training pages)": f"{T}/dev/real_clean_staves.json",
            "dev real photo (v8 training pages)": f"{T}/dev/real_photo_staves.json"}


def load_pages(path):
    out = []
    for it in json.load(open(path))["items"]:
        raw, conf = it["raw"], it["conf"]
        n = min(len(raw), len(conf))
        out.append({"tokens": raw[:n], "conf": conf[:n], "pred": it["pred"], "gt": it["gt"], "page": it["page"]})
    return out


def load_s1(path):
    d = json.load(open(path))
    ignore = set(d.get("ignore") or [])
    out = []
    for it in d["items"]:
        n = min(len(it["pred"]), len(it["conf"]))
        out.append({"tokens": it["pred"][:n], "conf": it["conf"][:n], "pred": [t for t in it["pred"] if t not in ignore],
                    "gt": [t for t in it["gt"] if t not in ignore], "page": 0})
    return out


def audible(items):
    return np.array([bool(error_kinds(it["pred"], it["gt"]) & set(AUDIBLE_KINDS)) for it in items])


def auc(score, y):
    order = np.argsort(score)
    rank = np.empty(len(score)); rank[order] = np.arange(1, len(score) + 1)
    s = np.asarray(score)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1:
            rank[m] = rank[m].mean()
    n1, n0 = y.sum(), (~y).sum()
    return float((rank[y].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def ece(items, bins=15):
    conf, right = [], []
    for it in items:
        toks = it["tokens"]
        keep = [k for k, t in enumerate(toks) if t not in IGNORE]
        pred = [toks[k] for k in keep]
        ok = {i for i, j in align(pred, it["gt"]) if pred[i] == it["gt"][j]}
        for i, k in enumerate(keep):
            conf.append(it["conf"][k]); right.append(i in ok)
    conf, right = np.array(conf), np.array(right, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    e, rows = 0.0, []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b) if a > 0 else (conf >= a) & (conf <= b)
        if m.sum():
            e += m.sum() / len(conf) * abs(conf[m].mean() - right[m].mean())
            rows.append([round(float(a), 3), round(float(b), 3), int(m.sum()), round(float(conf[m].mean()), 4), round(float(right[m].mean()), 4)])
    low = conf < 0.9
    return {"tokens": int(len(conf)), "accuracy": round(float(right.mean()), 5), "mean_confidence": round(float(conf.mean()), 5),
            "ECE": round(float(e), 5), "tokens_below_0.9": int(low.sum()),
            "accuracy_below_0.9": round(float(right[low].mean()), 4) if low.sum() else None,
            "mean_confidence_below_0.9": round(float(conf[low].mean()), 4) if low.sum() else None, "bins": rows}


def at_load(score, y, k):
    idx = np.argsort(-score, kind="stable")[:k]
    flag = np.zeros(len(score), dtype=bool); flag[idx] = True
    return {"flagged": int(flag.sum()), "load": round(float(flag.mean()), 4), "caught": int((flag & y).sum()),
            "catch": round(float((flag & y).sum() / max(y.sum(), 1)), 4), "precision": round(float((flag & y).sum() / max(flag.sum(), 1)), 4)}


def load_for_catch(score, y, target):
    order = np.argsort(-score, kind="stable")
    caught = np.cumsum(y[order])
    k = int(np.searchsorted(caught, np.ceil(target * y.sum()))) + 1
    return round(k / len(y), 4)


def error_class(it):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common as C
    from compare import opening
    e = C.staff_errors(it["pred"], it["gt"])
    if opening(it["pred"], "keySignature") != opening(it["gt"], "keySignature") or opening(it["pred"], "clef") != opening(it["gt"], "clef"):
        return "opening"
    if e["errors"] and e["errors"] == e["fermata_missed"] + e["fermata_invented"]:
        return "fermata only"
    return "other"


def fit(X, y):
    from sklearn.linear_model import LogisticRegression
    mean, std = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=1.0, max_iter=2000)
    m.fit((X - mean) / std, y)
    return {"mean": mean, "std": std, "coef": m.coef_[0], "intercept": float(m.intercept_[0])}


def apply(model, X):
    z = ((X - model["mean"]) / model["std"]) @ model["coef"] + model["intercept"]
    return 1.0 / (1.0 + np.exp(-z))


def main():
    os.makedirs(OUT, exist_ok=True)
    shipped = load_review_model()
    thr = shipped["threshold"]
    res = {"shipped_model": {"fitted_on": shipped.get("fitted_on"), "threshold": thr, "design_iteration": shipped.get("design_iteration")},
           "sets": {}, "calibration": {}}
    data = {}
    s1 = load_s1("output/postproc/v8_primus_test_ties.json")
    for name, items in [("S1 test (isolated staves, before tie rescoring)", s1)] + [(k, load_pages(p)) for k, p in {**TEST, **DEV, **DEV_REAL}.items()]:
        y = audible(items)
        X = np.array([review_features(it["tokens"], it["conf"]) for it in items], dtype=float)
        sc = np.array([review_score(it["tokens"], it["conf"], shipped) for it in items])
        data[name] = (items, X, y, sc)
        flag = sc >= thr
        res["sets"][name] = {"staves": len(items), "audibly_wrong": int(y.sum()), "share_audibly_wrong": round(float(y.mean()), 4),
                             "shipped": {"load": round(float(flag.mean()), 4), "flagged": int(flag.sum()), "caught": int((flag & y).sum()),
                                         "catch": round(float((flag & y).sum() / max(y.sum(), 1)), 4),
                                         "precision": round(float((flag & y).sum() / max(flag.sum(), 1)), 4), "AUC": round(auc(sc, y), 4)}}
        res["calibration"][name] = ece(items)
        r, c = res["sets"][name], res["calibration"][name]
        print(f"{name:52s} staves {r['staves']:5d} wrong {r['share_audibly_wrong']:.3f} | shipped: load {r['shipped']['load']:.3f} catch "
              f"{r['shipped']['catch']:.3f} prec {r['shipped']['precision']:.3f} AUC {r['shipped']['AUC']:.3f} | token acc {c['accuracy']:.4f} "
              f"conf {c['mean_confidence']:.4f} ECE {c['ECE']:.4f}; below 0.9: acc {c['accuracy_below_0.9']} conf {c['mean_confidence_below_0.9']}")
    Xd = np.vstack([data[k][1] for k in DEV]); yd = np.concatenate([data[k][2] for k in DEV])
    page_model = fit(Xd, yd)
    pages = np.concatenate([np.array([f"{k}/{it['page']}" for it in data[k][0]]) for k in DEV])
    uniq = sorted(set(pages)); rng = np.random.RandomState(0); rng.shuffle(uniq)
    oof = np.zeros(len(yd))
    for f in range(5):
        hold = set(uniq[f::5]); m = np.array([p in hold for p in pages])
        oof[m] = apply(fit(Xd[~m], yd[~m]), Xd[m])
    res["page_model"] = {"fitted_on": list(DEV.values()), "staves": int(len(yd)), "audibly_wrong": int(yd.sum()),
                         "oof_AUC": round(auc(oof, yd), 4), "shipped_AUC_on_development": round(auc(np.concatenate([data[k][3] for k in DEV]), yd), 4),
                         "mean": page_model["mean"].tolist(), "std": page_model["std"].tolist(), "coef": page_model["coef"].tolist(),
                         "intercept": page_model["intercept"]}
    print("page model: development OOF AUC", res["page_model"]["oof_AUC"], "| shipped model on development", res["page_model"]["shipped_AUC_on_development"])
    res["comparison"] = {}
    gains = {}
    for name in TEST:
        items, X, y, sc = data[name]
        k = int((sc >= thr).sum())
        sp = apply(page_model, X)
        a, b = at_load(sc, y, k), at_load(sp, y, k)
        k10 = int(round(0.1 * len(y)))
        res["comparison"][name] = {"flagged": k, "shipped": a, "page_fitted": dict(b, AUC=round(auc(sp, y), 4)),
                                   "at_10pct_load": {"shipped": at_load(sc, y, k10), "page_fitted": at_load(sp, y, k10)},
                                   "min_conf_rule_at_same_load": at_load(-X[:, 0], y, k), "audible_min_conf_rule": at_load(-X[:, 1], y, k)}
        gains[name] = b["catch"] - a["catch"]
        res["comparison"][name]["load_needed"] = {t: {"shipped": load_for_catch(sc, y, float(t)), "page_fitted": load_for_catch(sp, y, float(t)),
                                                      "share_wrong": round(float(y.mean()), 4)} for t in ("0.8", "0.9")}
        flag = sc >= thr
        cls = {}
        for it, yy, ff, s_ in zip(items, y, flag, sc):
            if yy:
                c = cls.setdefault(error_class(it), [0, 0])
                c[0] += 1; c[1] += int(ff)
        res["comparison"][name]["wrong_staves_by_cause"] = {k: {"staves": v[0], "flagged": v[1], "share_flagged": round(v[1] / v[0], 3)} for k, v in cls.items()}
        print("   load needed for 80 / 90 % catch:", res["comparison"][name]["load_needed"]["0.8"], res["comparison"][name]["load_needed"]["0.9"],
              "| wrong staves by cause (staves, flagged at the shipped threshold):", res["comparison"][name]["wrong_staves_by_cause"])
        print(f"{name}: at {k} flags ({a['load']:.3f}): shipped catch {a['catch']:.3f} -> page-fitted {b['catch']:.3f} (AUC {res['sets'][name]['shipped']['AUC']:.3f} -> {auc(sp, y):.3f}); "
              f"at 10 %: {res['comparison'][name]['at_10pct_load']['shipped']['catch']:.3f} -> {res['comparison'][name]['at_10pct_load']['page_fitted']['catch']:.3f}")
    clauses = {"P2 clean or photo catch +5 points": max(gains["P2 clean"], gains["P2 photo"]) >= 0.05 - 1e-9,
               "no fewer caught on any of the four": all(g >= -1e-9 for g in gains.values())}
    res["gains_in_catch"] = {k: round(v, 4) for k, v in gains.items()}
    res["clauses"] = clauses
    res["verdict"] = "SHIP the page-fitted model for page staves" if all(clauses.values()) else "KEEP the shipped model"
    json.dump(res, open(f"{OUT}/review_on_pages.json", "w"), indent=1)
    print(clauses, "->", res["verdict"])


def after():
    shipped = load_review_model(); thr = shipped["threshold"]
    before = json.load(open(f"{OUT}/review_on_pages.json"))
    res = {}
    for name, stem in (("P1 clean", "pages_clean"), ("P1 photo", "pages_photo"), ("P2 clean", "corpus_clean"), ("P2 photo", "corpus_photo")):
        p = f"{T}/combined_final/{stem}_staves.json"
        if not os.path.exists(p):
            continue
        items = load_pages(p); y = audible(items)
        sc = np.array([review_score(it["tokens"], it["conf"], shipped) for it in items]); flag = sc >= thr
        b = before["sets"][name]
        res[name] = {"before": {"share_wrong": b["share_audibly_wrong"], "load": b["shipped"]["load"], "catch": b["shipped"]["catch"],
                                "precision": b["shipped"]["precision"], "AUC": b["shipped"]["AUC"],
                                "load_for_90pct_catch": before["comparison"][name]["load_needed"]["0.9"]["shipped"]},
                     "after": {"staves": len(items), "share_wrong": round(float(y.mean()), 4), "load": round(float(flag.mean()), 4),
                               "catch": round(float((flag & y).sum() / max(y.sum(), 1)), 4), "precision": round(float((flag & y).sum() / max(flag.sum(), 1)), 4),
                               "AUC": round(auc(sc, y), 4), "load_for_90pct_catch": load_for_catch(sc, y, 0.9)}}
        print(name, json.dumps(res[name]))
    json.dump(res, open(f"{OUT}/review_after_fixes.json", "w"), indent=1)


if __name__ == "__main__":
    (after if len(sys.argv) > 1 and sys.argv[1] == "after" else main)()
