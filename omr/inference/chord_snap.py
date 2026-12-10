"""Chord tones snapped to the printed noteheads of their column."""
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CHORD_SNAP = os.environ.get("OMR_CHORD_SNAP", "0") == "1"

LETTERS = "CDEFGAB"
CLEF_BOTTOM = {"clef-G2": 4 * 7 + 2, "clef-G1": 4 * 7 + 4, "clef-F4": 2 * 7 + 4, "clef-F3": 2 * 7 + 6, "clef-F5": 2 * 7 + 2,
               "clef-C3": 3 * 7 + 3, "clef-C4": 3 * 7 + 1, "clef-C1": 4 * 7 + 0, "clef-C2": 3 * 7 + 5, "clef-C5": 2 * 7 + 6}
SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"
KEY_FIFTHS = {"CM": 0, "GM": 1, "DM": 2, "AM": 3, "EM": 4, "BM": 5, "F#M": 6, "C#M": 7,
              "FM": -1, "BbM": -2, "EbM": -3, "AbM": -4, "DbM": -5, "GbM": -6, "CbM": -7,
              "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
              "Dm": -1, "Gm": -2, "Cm": -3, "Fm": -4, "Bbm": -5, "Ebm": -6, "Abm": -7}
PITCH = re.compile(r"^([A-G])(#{1,2}|b{1,2}|n)?(-?\d+)$")


def _env(name, default, cast=float):
    return cast(os.environ.get(name, default))


def settings() -> Dict:
    return {"window": _env("OMR_CHORD_SNAP_WINDOW", "3", int), "theta": _env("OMR_CHORD_SNAP_THETA", "0.25"),
            "move_cost": _env("OMR_CHORD_SNAP_MOVE_COST", "0.03"), "x_offset_sp": _env("OMR_CHORD_SNAP_X_OFFSET", "0.1"),
            "col_w_sp": _env("OMR_CHORD_SNAP_COL_W", "1.4"), "head_h_sp": _env("OMR_CHORD_SNAP_HEAD_H", "1.0"),
            "displace_sp": 1.15, "line_mask_sp": 0.12,
            "below_main": _env("OMR_CHORD_SNAP_BELOW_MAIN", "1", int), "add_gain": _env("OMR_CHORD_SNAP_ADD", "0.2"),
            "max_add": _env("OMR_CHORD_SNAP_MAX_ADD", "2", int),
            "add_single": _env("OMR_CHORD_SNAP_ADD_SINGLE", "0", int), "add_range": _env("OMR_CHORD_SNAP_ADD_RANGE", "0", int)}


def _step(pitch: str) -> Optional[Tuple[int, str]]:
    m = PITCH.match(pitch)
    if not m:
        return None
    return int(m.group(3)) * 7 + LETTERS.index(m.group(1)), (m.group(2) or "")


def _key_acc(key: Optional[str]) -> Dict[str, str]:
    f = KEY_FIFTHS.get(key or "CM", 0)
    if f > 0:
        return {L: "#" for L in SHARP_ORDER[:f]}
    if f < 0:
        return {L: "b" for L in FLAT_ORDER[:-f]}
    return {}


def _pitch_name(step: int, acc: str) -> str:
    return f"{LETTERS[step % 7]}{'' if acc == 'n' else acc}{step // 7}"


class Column:
    """The vertical ink profile of one stack's column on one staff."""

    def __init__(self, binary: np.ndarray, staff_lines: Sequence[float], spacing: float, bottom_step: int, x: float,
                 step_lo: int, step_hi: int, displaced: bool, cfg: Dict):
        self.sp, self.bottom_step, self.bottom_y = float(spacing), bottom_step, float(staff_lines[-1])
        self.cfg = cfg
        h, w = binary.shape[:2]
        y_top = int(np.floor(self.y_of(step_hi) - cfg["head_h_sp"] * spacing))
        y_bot = int(np.ceil(self.y_of(step_lo) + cfg["head_h_sp"] * spacing))
        self.y0 = max(0, y_top)
        y1 = min(h - 1, max(self.y0, y_bot))
        half = cfg["col_w_sp"] * spacing / 2
        offs = [0.0, -cfg["displace_sp"] * spacing, cfg["displace_sp"] * spacing] if displaced else [0.0]
        prof = np.zeros(y1 - self.y0 + 1, dtype=float)
        for dx in offs:
            x0, x1 = int(round(x + dx - half)), int(round(x + dx + half))
            x0, x1 = max(0, x0), min(w - 1, x1)
            if x1 <= x0:
                continue
            p = (binary[self.y0:y1 + 1, x0:x1 + 1] > 127).mean(axis=1)
            prof = np.maximum(prof, p)
        rows = np.arange(self.y0, y1 + 1, dtype=float)
        mask = np.ones(len(rows), dtype=bool)
        top = float(staff_lines[0])
        line_ys = [float(v) for v in staff_lines]
        y = top - spacing
        while y >= rows[0] - spacing:
            line_ys.append(y)
            y -= spacing
        y = self.bottom_y + spacing
        while y <= rows[-1] + spacing:
            line_ys.append(y)
            y += spacing
        tol = max(1.0, cfg["line_mask_sp"] * spacing)
        for ly in line_ys:
            mask &= np.abs(rows - ly) > tol
        self.rows, self.gain = rows, np.where(mask, prof - cfg["theta"], 0.0)

    def y_of(self, step: int) -> float:
        return self.bottom_y - (step - self.bottom_step) * self.sp / 2.0

    def cover(self, step: int) -> np.ndarray:
        return np.abs(self.rows - self.y_of(step)) <= self.cfg["head_h_sp"] * self.sp / 2.0

    def score(self, steps: Sequence[int]) -> float:
        if not steps:
            return 0.0
        c = np.zeros(len(self.rows), dtype=bool)
        for s in steps:
            c |= self.cover(s)
        return float(self.gain[c].sum()) / self.sp       # in head-heights of perfectly inked rows, roughly


def place(col: Column, main: int, guesses: Sequence[int], window: int, move_cost: float, below_main: bool = True,
          add_gain: float = 0.0, max_add: int = 0, add_range: int = 0) -> Tuple[List[Optional[int]], List[int]]:
    cur: List[Optional[int]] = list(guesses)
    ok = (lambda s: s < main) if below_main else (lambda s: True)

    def total(assign):
        steps = [main] + [s for s in assign if s is not None]
        if len(set(steps)) < len(steps) or not all(ok(s) for s in assign if s is not None):
            return -1e9
        pen = sum(move_cost * abs(s - g) for s, g in zip(assign, guesses) if s is not None)
        return col.score(steps) - pen

    best_total = total(cur)
    if best_total <= -1e8:
        seen = {main}
        for k, g in enumerate(cur):
            if not ok(g):
                g = main - 1
            while g in seen:
                g -= 1
            cur[k] = g
            seen.add(g)
        best_total = total(cur)
    for _ in range(3):
        changed = False
        for k, g in enumerate(guesses):
            options = [None] + list(range(g - window, g + window + 1))
            for opt in options:
                trial = list(cur)
                trial[k] = opt
                t = total(trial)
                if t > best_total + 1e-9:
                    best_total, cur, changed = t, trial, True
        if not changed:
            break
    added: List[int] = []
    if add_gain > 0 and max_add > 0:
        steps = [main] + [s for s in cur if s is not None]
        lo = min(steps) - max(window, add_range)
        for _ in range(max_add):
            base_score = col.score(steps + added)
            best, best_g = None, add_gain
            for cand in range(lo, main):
                if cand in steps or cand in added:
                    continue
                g = col.score(steps + added + [cand]) - base_score
                if g > best_g:
                    best, best_g = cand, g
            if best is None:
                break
            added.append(best)
    return cur, added


def snap_staff(tokens: List[str], x_positions: Sequence[float], binary: np.ndarray, staff_lines: Sequence[float],
               spacing: float, report: Optional[Dict] = None) -> List[str]:
    cfg = settings()
    out: List[str] = []
    clef, key = "clef-G2", None
    bar_acc: Dict[int, str] = {}
    i, n = 0, len(tokens)
    rep = report if report is not None else {}
    for k in ("stacks", "tones", "moved", "dropped", "kept"):
        rep.setdefault(k, 0)
    while i < n:
        t = tokens[i]
        if t.startswith("clef-"):
            clef = t
        elif t.startswith("keySignature-"):
            key = t.split("-", 1)[1]
        elif t.startswith("barline"):
            bar_acc = {}
        if not t.startswith("note-"):
            out.append(t)
            i += 1
            continue
        j = i + 1
        while j < n and tokens[j].startswith("chord-"):
            j += 1
        ms = _step(t.split("-", 1)[1].split("_")[0])
        if ms is not None and ms[1]:
            bar_acc[ms[0]] = ms[1]
        chord = [_step(c.split("-", 1)[1]) for c in tokens[i + 1:j]]
        single_ok = bool(cfg["add_single"]) and cfg["add_gain"] > 0
        if (j == i + 1 and not single_ok) or ms is None or clef not in CLEF_BOTTOM or i >= len(x_positions) or any(s is None for s in chord):
            out.extend(tokens[i:j])
            i = j
            continue
        guesses = [s[0] for s in chord]
        allsteps = guesses + [ms[0]]
        displaced = any(abs(a - b) == 1 for a in allsteps for b in allsteps)
        w = cfg["window"]
        col = Column(binary, staff_lines, spacing, CLEF_BOTTOM[clef], float(x_positions[i]) + cfg["x_offset_sp"] * spacing,
                     min(allsteps) - max(w, cfg["add_range"]), max(allsteps) + w, displaced, cfg)
        placed, added = place(col, ms[0], guesses, w, cfg["move_cost"], bool(cfg["below_main"]), cfg["add_gain"], cfg["max_add"],
                              cfg["add_range"])
        rep["stacks"] += 1
        new_chord: List[str] = []
        for c, s, p in zip(tokens[i + 1:j], chord, placed):
            rep["tones"] += 1
            if p is None:
                rep["dropped"] += 1
                continue
            if p == s[0]:
                rep["kept"] += 1
                new_chord.append(c)
                continue
            rep["moved"] += 1
            acc = bar_acc.get(p, _key_acc(key).get(LETTERS[p % 7], ""))
            new_chord.append("chord-" + _pitch_name(p, acc))
        for p in added:
            rep["added"] = rep.get("added", 0) + 1
            acc = bar_acc.get(p, _key_acc(key).get(LETTERS[p % 7], ""))
            new_chord.append("chord-" + _pitch_name(p, acc))
        new_chord.sort(key=lambda c: -_step(c.split("-", 1)[1])[0])
        out.append(t)
        out.extend(new_chord)
        for c in new_chord:
            s = _step(c.split("-", 1)[1])
            if s is not None and s[1]:
                bar_acc[s[0]] = s[1]
        i = j
    return out
