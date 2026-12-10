"""Post-decoding rules for a recognised staff: review queue and tie rescoring."""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence

NOTE_PREFIX = "note-"

REVIEW_MIN_CONF = 0.587

AUDIBLE_CLASSES = ("note", "gracenote", "rest", "multirest", "clef", "keySignature")
REVIEW_FEATURES = ("min_conf", "audible_min_conf", "inaudible_min_conf", "audible_second_min_conf", "audible_mean_conf",
                   "mean_log_conf", "audible_sum_log_conf", "n_audible_below_0.9", "n_audible_below_0.6", "n_below_0.9",
                   "n_tokens", "n_grace", "n_accidentals", "n_ties")
REVIEW_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                 "assets", "recognizer", "review_queue_v2.json")


def _tok_class(tok: str) -> str:
    return tok.split("-", 1)[0] if "-" in tok else tok


def _has_accidental(tok: str) -> bool:
    if _tok_class(tok) not in ("note", "gracenote"):
        return False
    pitch = tok.split("-", 1)[1].split("_", 1)[0]
    return any(ch in "#b" for ch in pitch[1:])


def review_features(tokens: Sequence[str], conf: Sequence[float]) -> List[float]:
    """The per-staff signals the review queue is calibrated on, in the order of ``REVIEW_FEATURES``."""
    n = min(len(tokens), len(conf))
    # chord tones were not in the staves the model was fitted on: stripped, with their confidences
    keep = [k for k in range(n) if not str(tokens[k]).startswith("chord-")]
    toks = [str(tokens[k]) for k in keep]
    cs = [float(conf[k]) for k in keep]
    n = len(keep)
    logs = [math.log(max(c, 1e-6)) for c in cs]
    aud = [(c, lg) for t, c, lg in zip(toks, cs, logs) if _tok_class(t) in AUDIBLE_CLASSES]
    inaud = [c for t, c in zip(toks, cs) if _tok_class(t) not in AUDIBLE_CLASSES]
    aud_c = sorted(c for c, _ in aud)
    return [
        min(cs) if cs else 1.0,
        aud_c[0] if aud_c else 1.0,
        min(inaud) if inaud else 1.0,
        aud_c[1] if len(aud_c) > 1 else (aud_c[0] if aud_c else 1.0),
        (sum(aud_c) / len(aud_c)) if aud_c else 1.0,
        (sum(logs) / len(logs)) if logs else 0.0,
        sum(lg for _, lg in aud),
        float(sum(c < 0.9 for c in aud_c)),
        float(sum(c < 0.6 for c in aud_c)),
        float(sum(c < 0.9 for c in cs)),
        float(n),
        float(sum(t.startswith("gracenote-") for t in toks)),
        float(sum(_has_accidental(t) for t in toks)),
        float(sum(t == "tie" for t in toks)),
    ]


def load_review_model(src=REVIEW_MODEL_PATH) -> Optional[dict]:
    if src is None:
        return None
    if isinstance(src, str):
        if not os.path.exists(src):
            return None
        src = json.load(open(src))
    return src if isinstance(src, dict) and src.get("method") else None


def review_score(tokens: Sequence[str], conf: Sequence[float], model: dict) -> float:
    """The staff's review score under ``model``: higher = check first."""
    x = review_features(tokens, conf)
    method = model["method"]
    if method == "logistic":
        idx = {f: i for i, f in enumerate(REVIEW_FEATURES)}
        z = float(model["intercept"])
        for f, mu, sd, w in zip(model.get("features", REVIEW_FEATURES), model["mean"], model["std"], model["coef"]):
            z += float(w) * (x[idx[f]] - float(mu)) / (float(sd) or 1.0)
        return 1.0 / (1.0 + math.exp(-z))
    if method in REVIEW_FEATURES:
        v = x[REVIEW_FEATURES.index(method)]
        return 1.0 - v if method.endswith("conf") else v
    raise ValueError(f"unknown review-queue model {method!r}")


def review_queue(pages: Sequence, threshold: Optional[float] = None, model="default") -> List[Dict]:
    """Staves of a transcription ordered from the one to check first, those past the threshold flagged."""
    if isinstance(model, str) and model == "default":
        model = load_review_model()
    rows = []
    for pi, page in enumerate(pages):
        for si, s in enumerate(getattr(page, "staves", [])):
            conf = list(getattr(s, "confidences", []) or [])
            if not conf:
                continue
            k = min(range(len(conf)), key=lambda i: conf[i])
            toks = list(getattr(s, "tokens", []) or [])
            row = {"page": pi, "staff": si, "system": getattr(s, "system", None), "crop_box": list(getattr(s, "crop_box", ())),
                   "min_confidence": round(float(conf[k]), 4), "least_confident_token": toks[k] if k < len(toks) else None,
                   "token_index": k}
            if model:
                p = review_score(toks, conf, model)
                thr = float(model["threshold"]) if threshold is None else float(threshold)
                row.update({"signal": model["method"], "audible_error_prob": round(p, 4), "flagged": bool(p >= thr)})
            else:
                thr = REVIEW_MIN_CONF if threshold is None else float(threshold)
                row.update({"signal": "min_conf", "flagged": bool(conf[k] < thr)})
            rows.append(row)
    rows.sort(key=(lambda r: -r["audible_error_prob"]) if model else (lambda r: r["min_confidence"]))
    return rows


def _pitch(tok: str) -> Optional[str]:
    if not tok.startswith(NOTE_PREFIX):
        return None
    body = tok[len(NOTE_PREFIX):]
    return body.split("_", 1)[0]


def load_tie_params(src) -> Optional[dict]:
    import json
    import os
    if src is None:
        return None
    if isinstance(src, str):
        if not os.path.exists(src):
            return None
        src = json.load(open(src))
    if isinstance(src, dict) and "params" in src:
        src = src["params"]
    keys = ("t_ins", "t_del", "t_del_same")
    params = {k: src.get(k) for k in keys} if isinstance(src, dict) else None
    return params if params and any(v is not None for v in params.values()) else None


def rescore_ties(tokens: Sequence[str], conf: Sequence[float], tie_gap: Sequence[float],
                 t_ins: Optional[float] = None, t_del: Optional[float] = None,
                 t_del_same: Optional[float] = None, return_index: bool = False):
    """``tie_gap``: the highest tie probability in each gap between tokens (``len(tokens) + 1`` values)."""
    toks = list(tokens)
    n = len(toks)
    out: List[str] = []
    idx: List[int] = []
    if n == 0 or (t_ins is None and t_del is None and t_del_same is None):
        return (toks, list(range(n))) if return_index else toks
    for i, t in enumerate(toks):
        if t == "tie" and (t_del is not None or t_del_same is not None):
            prev_p = next((_pitch(toks[k]) for k in range(i - 1, -1, -1) if _pitch(toks[k])), None)
            next_p = next((_pitch(toks[k]) for k in range(i + 1, n) if _pitch(toks[k])), None)
            same = prev_p is not None and prev_p == next_p
            thr = t_del_same if same else t_del
            if thr is not None and i < len(conf) and conf[i] < thr:
                continue
        out.append(t); idx.append(i)
        if t_ins is not None and _pitch(t) and i + 1 < n and toks[i + 1] != "tie":
            j = i + 1
            if toks[j] == "barline" and j + 1 < n:
                j += 1
            if j < n and _pitch(toks[j]) == _pitch(t):
                gaps = tie_gap[i + 1: j + 1] if i + 1 < len(tie_gap) else []
                if gaps and max(gaps) >= t_ins:
                    out.append("tie"); idx.append(-1)
    return (out, idx) if return_index else out
