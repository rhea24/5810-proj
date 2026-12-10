"""Fermatas: the expression-mark detector as a second opinion on the staff reader."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Tuple

from omr.inference.dynamics import _staff_for

HOLDERS = ("note-", "rest-")


def staff_fermatas(staves, detections, min_conf: float = 0.05) -> Dict[int, List[List[float]]]:
    """{staff index: [[confidence, x centre, y centre, width, height], ...]} of the fermata boxes."""
    out: Dict[int, List[List[float]]] = {}
    for det in detections:
        if det.cls != "fermata" or det.conf < min_conf:
            continue
        si = _staff_for(det, staves)
        if si is None:
            continue
        x0, y0, x1, y1 = det.box
        out.setdefault(si, []).append([round(float(det.conf), 4), round(float(det.cx), 1), round(float(det.cy), 1),
                                       round(float(x1 - x0), 1), round(float(y1 - y0), 1)])
    return out


def fuse(tokens: Sequence[str], xs: Sequence[float], fermatas: Sequence[Sequence[float]], spacing: float,
         mode: str = "add", t_add: float = 0.5, t_rm: float = 0.1, reach_sp: float = 1.5,
         add_reach_sp: float = 1e9) -> Tuple[List[str], int, int]:
    """One staff's tokens after the fusion, the number of fermatas added and the number removed."""
    toks = list(tokens)
    holders = [(i, xs[i]) for i, t in enumerate(toks) if t.startswith(HOLDERS) and i < len(xs)]
    if not holders:
        return toks, 0, 0
    added = removed = 0
    if mode == "arbiter":
        for i, x in holders:
            if toks[i].endswith("_fermata") and not any(f[0] >= t_rm and abs(f[1] - x) <= reach_sp * spacing for f in fermatas):
                toks[i] = toks[i][: -len("_fermata")]
                removed += 1
    for f in sorted(fermatas, key=lambda f: -f[0]):
        if f[0] < t_add:
            continue
        i, x = min(holders, key=lambda h: abs(h[1] - f[1]))
        if abs(x - f[1]) > add_reach_sp * spacing or toks[i].endswith("_fermata"):
            continue
        toks[i] = toks[i] + "_fermata"
        added += 1
    return toks, added, removed


def page_fermatas(binary, detections, min_conf: float = 0.05) -> List[List[float]]:
    """Every fermata box of the page: [confidence, x centre, y centre, width, height, upright (1.0 / 0.0)]."""
    out: List[List[float]] = []
    h, w = binary.shape[:2]
    for det in detections:
        if det.cls != "fermata" or det.conf < min_conf:
            continue
        x0, y0, x1, y1 = [int(round(v)) for v in det.box]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        box = binary[y0:y1, x0:x1]
        upright = 1.0
        if box.size and y1 - y0 >= 4:
            mid = (y1 - y0) // 2
            upright = 1.0 if float((box[:mid] > 0).sum()) >= float((box[mid:] > 0).sum()) else 0.0
        out.append([round(float(det.conf), 4), round(float(det.cx), 1), round(float(det.cy), 1),
                    round(float(det.box[2] - det.box[0]), 1), round(float(det.box[3] - det.box[1]), 1), upright])
    return out


def assign_by_side(staff_lines: Sequence[Sequence[float]], staff_x: Sequence[Tuple[float, float]], spacings: Sequence[float],
                   fermatas: Sequence[Sequence[float]], reach_sp: float = 8.0) -> Dict[int, List[List[float]]]:
    """{staff index: fermatas}: an upright fermata goes to the nearest staff below, an inverted one above."""
    out: Dict[int, List[List[float]]] = {}
    for f in fermatas:
        cx, cy, upright = f[1], f[2], (f[5] if len(f) > 5 else 1.0)
        best, best_d = None, 1e18
        for i, lines in enumerate(staff_lines):
            sp = spacings[i]
            if cx < staff_x[i][0] - sp or cx > staff_x[i][1] + sp:
                continue
            mid = lines[2]
            if upright >= 0.5:
                if cy > mid:
                    continue
                d = max(0.0, lines[0] - cy) / sp
            else:
                if cy < mid:
                    continue
                d = max(0.0, cy - lines[4]) / sp
            if d <= reach_sp and d < best_d:
                best, best_d = i, d
        if best is not None:
            out.setdefault(best, []).append(list(f))
    return out


SETTING_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "assets", "recognizer", "fermata_fusion.json")


def load_setting(path: str = SETTING_PATH) -> Dict:
    d = {"mode": "add", "t_add": 0.5, "t_rm": 0.1, "reach_sp": 1.5, "add_reach_sp": 1.5}
    if os.path.exists(path):
        d.update({k: v for k, v in json.load(open(path)).items() if k in d})
    return d
