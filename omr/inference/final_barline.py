"""Is a barline drawn at the right end of a staff image?"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def _staff_lines(ink: np.ndarray) -> Optional[List[float]]:
    h, w = ink.shape
    frac = ink.mean(axis=1)
    rows = np.where(frac > 0.5)[0]
    if len(rows) == 0:
        return None
    groups: List[List[int]] = [[int(rows[0])]]
    for r in rows[1:]:
        if r - groups[-1][-1] <= 1:
            groups[-1].append(int(r))
        else:
            groups.append([int(r)])
    if len(groups) != 5:
        return None
    return [float(np.mean(g)) for g in groups]


def final_barline_drawn(img: np.ndarray, reach_spaces: float = 1.2, cover: float = 0.9,
                        overshoot_spaces: float = 0.4) -> Optional[bool]:
    """True if a stroke spanning the whole staff ends it; None when the five staff lines cannot be found."""
    if img.ndim == 3:
        img = img.mean(axis=2)
    ink = img < 128
    lines = _staff_lines(ink)
    if lines is None:
        return None
    top, bot = lines[0], lines[-1]
    sp = (bot - top) / 4.0
    mid = int(round(lines[2]))
    row_ink = np.where(ink[max(0, mid - 1): mid + 2].any(axis=0))[0]
    if len(row_ink) == 0:
        return None
    x_end = int(row_ink.max())
    t0, t1 = int(np.floor(top)), int(np.ceil(bot))
    span = ink[t0: t1 + 1]
    above = ink[max(0, int(top - overshoot_spaces * sp) - 2): max(0, t0 - 2)]
    below = ink[t1 + 3: int(bot + overshoot_spaces * sp) + 3]
    x_lo = max(0, int(x_end - reach_spaces * sp))
    for x in range(x_end, x_lo - 1, -1):
        cols = slice(max(0, x - 1), x + 2)
        covered = span[:, cols].any(axis=1).mean()
        if covered < cover:
            continue
        # a stem or a note continues past the outer lines; a barline stops at them
        out_above = above[:, cols].any(axis=1).mean() if len(above) else 0.0
        out_below = below[:, cols].any(axis=1).mean() if len(below) else 0.0
        if out_above < 0.5 and out_below < 0.5:
            return True
    return False


def apply_final_barline_rule(tokens: Sequence[str], drawn: Optional[bool], add: bool = False) -> List[str]:
    out = list(tokens)
    if drawn is None:
        return out
    if drawn is False and out and out[-1] == "barline":
        out = out[:-1]
    elif drawn is True and add and out and out[-1] != "barline" and not out[-1].startswith("barline"):
        out = out + ["barline"]
    return out
