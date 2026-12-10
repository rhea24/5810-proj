"""Shared error measures for the final iterations, computed from the per-staff dumps of omr.eval.evaluate_pages."""
from __future__ import annotations

import json
import os
import random
import re
import sys
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from omr.eval.metrics import align, edit_distance  # noqa: E402

_PITCH = re.compile(r"^([A-G])(#{1,2}|b{1,2}|N)?(-?\d)$")


def load_dump(path: str) -> List[Dict]:
    return json.load(open(path, encoding="utf-8"))["items"]


def split_note(tok: str) -> Tuple[str, str]:
    body = tok.split("-", 1)[1]
    pitch, _, dur = body.partition("_")
    return pitch, dur


def staff_errors(pred: Sequence[str], gt: Sequence[str]) -> Dict[str, int]:
    """Error counts of one staff by class; "errors" is the edit distance (the SER numerator)."""
    c = {"errors": edit_distance(pred, gt), "tokens": len(gt), "notes": sum(1 for t in gt if t.startswith("note-")),
         "note_pitch": 0, "acc_only": 0, "fermata_missed": 0, "fermata_invented": 0, "duration": 0, "key_sub": 0,
         "fermatas": sum(1 for t in gt if t.endswith("_fermata"))}
    for i, j in align(pred, gt):
        p, g = pred[i], gt[j]
        if p == g:
            continue
        if p.endswith("_fermata") != g.endswith("_fermata") and p.replace("_fermata", "") == g.replace("_fermata", ""):
            c["fermata_missed" if g.endswith("_fermata") else "fermata_invented"] += 1
            continue
        if p.startswith("note-") and g.startswith("note-"):
            (pp, pd), (gp, gd) = split_note(p), split_note(g)
            if pd == gd and pp != gp:
                c["note_pitch"] += 1
                mp, mg = _PITCH.match(pp), _PITCH.match(gp)
                if mp and mg and mp.group(1) == mg.group(1) and mp.group(3) == mg.group(3):
                    c["acc_only"] += 1
            elif pp == gp:
                c["duration"] += 1
        elif p.startswith("keySignature-") and g.startswith("keySignature-"):
            c["key_sub"] += 1
    return c


def totals(items: Sequence[Dict], pred_key: str = "pred") -> Dict[str, float]:
    tot: Dict[str, float] = {k: 0 for k in ("errors", "tokens", "notes", "note_pitch", "acc_only", "fermata_missed", "fermata_invented",
                                            "duration", "key_sub", "fermatas")}
    exact = 0
    for it in items:
        e = staff_errors(it[pred_key], it["gt"])
        exact += int(e["errors"] == 0)
        for k, v in e.items():
            tot[k] = tot.get(k, 0) + v
    tot["staves"] = len(items)
    tot["exact"] = exact
    tot["SER_pct"] = round(100.0 * tot["errors"] / max(tot["tokens"], 1), 4)
    return tot


def per_page(items: Sequence[Dict], pred_key: str = "pred", field: str = "errors") -> Dict[int, Tuple[int, int]]:
    """{page: (sum of ``field``, truth tokens)} - needs the "page" of each item (--dump-extra)."""
    out: Dict[int, List[int]] = {}
    for it in items:
        e = staff_errors(it[pred_key], it["gt"])
        a = out.setdefault(it["page"], [0, 0])
        a[0] += e[field]
        a[1] += e["tokens"]
    return {k: (v[0], v[1]) for k, v in out.items()}


def paired_bootstrap(a: Dict[int, Tuple[int, int]], b: Dict[int, Tuple[int, int]], n: int = 10000, seed: int = 0,
                     rate: bool = True) -> Dict[str, float]:
    """b minus a over the pages both hold, as pooled rates in points (``rate``) or counts, with its 95 % interval."""
    pages = sorted(set(a) & set(b))
    rng = random.Random(seed)

    def stat(idx):
        ea = sum(a[p][0] for p in idx); eb = sum(b[p][0] for p in idx)
        if not rate:
            return eb - ea
        ta = sum(a[p][1] for p in idx); tb = sum(b[p][1] for p in idx)
        return 100.0 * eb / max(tb, 1) - 100.0 * ea / max(ta, 1)
    obs = stat(pages)
    draws = sorted(stat([pages[rng.randrange(len(pages))] for _ in pages]) for _ in range(n))
    return {"pages": len(pages), "diff": round(obs, 4), "ci95": [round(draws[int(0.025 * n)], 4), round(draws[int(0.975 * n) - 1], 4)],
            "share_not_better": round(sum(1 for d in draws if d >= 0) / n, 4)}


def summary(path: str) -> Dict:
    """The evaluator's own summary (the .json beside the dump)."""
    d = json.load(open(path, encoding="utf-8"))
    s = d["staff_level"]
    if not s:
        return {"staff_recall": round(d["staff_recall"], 4), "SER_pct": 100.0, "NLA_pct": 0.0, "PA_pct": 0.0, "RA_pct": 0.0,
                "exact_pct": 0.0, "sec_per_page": round(d["sec_per_page"], 2)}
    return {"staff_recall": round(d["staff_recall"], 4), "SER_pct": round(100 * s["SER"], 3), "NLA_pct": round(100 * s["NLA"], 3),
            "PA_pct": round(100 * s["PA"], 3), "RA_pct": round(100 * s["RA"], 3), "exact_pct": round(100 * (1 - s["SeqER"]), 2),
            "sec_per_page": round(d["sec_per_page"], 2)}
