"""Volta brackets (first / second endings), found on the page image and written into the token streams."""
import os
from typing import Dict, List

import numpy as np


def volta_on() -> bool:
    return os.environ.get("OMR_VOLTA", "0") == "1"


def _runs(mask: np.ndarray):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))


def find_brackets(binary: np.ndarray, top: int, spacing: float, x0: int, x1: int, ymin: int = 0) -> List[Dict]:
    import cv2
    sp = float(spacing)
    ya, yb = max(0, int(ymin), int(top - 6.0 * sp)), max(0, int(top - 0.9 * sp))
    if yb - ya < 3:
        return []
    band = (binary[ya:yb, :] > 0).astype(np.uint8)
    k = max(5, int(round(4 * sp)))
    opened = cv2.morphologyEx(band, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    out = []
    for i in range(1, n):
        bx, by, bw, bh, _area = stats[i]
        # a volta line is thin (a beam is ~0.5 sp thick)
        if bw < 5 * sp or bh > max(2, 0.3 * sp) or bx + bw < x0 or bx > x1:
            continue
        y = ya + by + bh // 2
        lx, rx = int(bx), int(bx + bw - 1)

        def hook(xc: int) -> float:
            best = 0
            for xx in range(max(0, xc - 2), min(binary.shape[1], xc + 3)):
                col = binary[y:min(binary.shape[0], int(top + sp)), xx] > 0
                run = 0
                for v in col:
                    if not v:
                        break
                    run += 1
                best = max(best, run)
            return best / sp

        hl, hr = hook(lx), hook(rx)
        # the hook ends above the staff (a stem under a beam runs on into it)
        if hl < 1.2 or y + hl * sp >= top - 0.3 * sp:
            continue
        out.append({"x0": lx, "x1": rx, "y": int(y), "hook_left": round(hl, 2), "hook_right": round(hr, 2)})
    return out


def _barline_xs(staff):
    return [(x, t) for t, x in zip(staff.tokens, staff.x_positions) if t.startswith("barline")]


def _insert(staff, idx: int, tok: str, x: int):
    staff.tokens.insert(idx, tok)
    staff.x_positions.insert(idx, x)
    if staff.confidences and len(staff.confidences) >= idx:
        staff.confidences.insert(idx, 1.0)


def apply_voltas(page) -> List[Dict]:
    """Insert ``volta-start-N`` tokens into the staves of every system with a bracket; returns a report."""
    report = []
    systems: Dict[int, List[int]] = {}
    for i, s in enumerate(page.staves):
        systems.setdefault(s.system, []).append(i)
    for sysi, idxs in sorted(systems.items()):
        top_i = min(idxs, key=lambda i: page.staves[i].top)
        ts = page.staves[top_i]
        above = [s.bottom for s in page.staves if s.bottom < ts.top]
        ymin = int(max(above) + 1.5 * ts.spacing) if above else 0
        brackets = find_brackets(page.binary, ts.top, ts.spacing, ts.x0, ts.x1, ymin=ymin)
        for b in brackets:
            sp = ts.spacing
            bars = _barline_xs(ts)
            near = [(abs(x - b["x0"]), x, t) for x, t in bars if x - 1.0 * sp <= b["x0"] <= x + 3.0 * sp]
            if near:
                _, bx, btok = min(near)
            elif not bars or b["x0"] < bars[0][0]:
                bx, btok = None, "start"
            else:
                report.append({"system": sysi, "bracket": b, "skipped": "no barline at its left end"})
                continue
            number = 2 if btok in ("barline-repeat-end", "barline-repeat-both") else 1
            tok = f"volta-start-{number}"
            placed = []
            for si in idxs:
                st = page.staves[si]
                sb = _barline_xs(st)
                if bx is not None:
                    cand = [(abs(x - bx), k) for k, (t, x) in enumerate(zip(st.tokens, st.x_positions))
                            if t.startswith("barline") and abs(x - bx) <= 3.0 * st.spacing]
                    if not cand:
                        continue
                    k = min(cand)[1]
                    _insert(st, k + 1, tok, st.x_positions[k] + 1)
                else:
                    first = next((k for k, t in enumerate(st.tokens)
                                  if t.startswith(("note-", "rest-", "multirest-", "gracenote-"))), None)
                    if first is None or (sb and sb[0][0] < st.x_positions[first]):
                        continue
                    _insert(st, first, tok, max(0, st.x_positions[first] - 1))
                placed.append(si)
            report.append({"system": sysi, "bracket": b, "after": btok, "token": tok, "staves": placed})
    return report
