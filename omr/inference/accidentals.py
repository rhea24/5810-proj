"""An accidental holds for the rest of its bar."""
from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"
_PITCH = re.compile(r"^([A-G])(bb|b|##|#)?(-?\d)$")
_ALTER = {None: 0, "#": 1, "##": 2, "b": -1, "bb": -2}
_SIGN = {0: "", 1: "#", 2: "##", -1: "b", -2: "bb"}


def carry_on() -> bool:
    return os.environ.get("OMR_ACCIDENTAL_CARRY", "1") == "1"


def sign_check_on() -> bool:
    return os.environ.get("OMR_ACCIDENTAL_SIGN_CHECK", "0") == "1"


def key_fifths(token: str) -> Optional[int]:
    from omr.music.semantic import KEY_FIFTHS
    return KEY_FIFTHS.get(token.split("-", 1)[1]) if token.startswith("keySignature-") else None


def key_alter(fifths: int, letter: str) -> int:
    if fifths > 0 and letter in SHARP_ORDER[:fifths]:
        return 1
    if fifths < 0 and letter in FLAT_ORDER[:-fifths]:
        return -1
    return 0


def _split(tok: str) -> Optional[Tuple[str, str, str, int, str]]:
    """(kind, letter, octave, alteration, rest) of a note / chord / grace token, or None."""
    for kind in ("note-", "chord-", "gracenote-"):
        if tok.startswith(kind):
            body = tok[len(kind):]
            pitch, sep, rest = body.partition("_")
            m = _PITCH.match(pitch)
            if not m:
                return None
            return kind, m.group(1), m.group(3), _ALTER[m.group(2)], sep + rest
    return None


# the diatonic step (octave * 7 + letter index) of each clef's bottom line
CLEF_BOTTOM = {"G2": 30, "G1": 32, "F4": 18, "F3": 20, "F5": 16, "C3": 24, "C4": 22, "C1": 28, "C2": 26, "C5": 20}
HEAD_DX_SP = 0.2          # the reader's x lies this far left of the head's centre


def sign_left(binary, staff_lines: Sequence[float], spacing: float, clef: str, x: float, letter: str, octave: str) -> bool:
    """Is an accidental printed just left of the head: a long vertical stroke with ink wider than a stem?"""
    import numpy as np
    if clef not in CLEF_BOTTOM:
        return True
    sp = float(spacing)
    step = int(octave) * 7 + "CDEFGAB".index(letter)
    yh = float(staff_lines[-1]) - (step - CLEF_BOTTOM[clef]) * sp / 2.0
    xc = x + HEAD_DX_SP * sp
    h, w = binary.shape[:2]
    x0, x1 = int(max(0, xc - 2.0 * sp)), int(min(w, xc - 0.65 * sp))
    y0, y1 = int(max(0, yh - 1.6 * sp)), int(min(h, yh + 1.6 * sp))
    if x1 - x0 < 2 or y1 - y0 < 4:
        return False
    box = (binary[y0:y1, x0:x1] > 127)
    rows = np.arange(y0, y1, dtype=float)
    lines = [float(v) for v in staff_lines]
    top, bot = lines[0], lines[-1]
    ly = top - sp
    while ly >= y0 - sp:
        lines.append(ly)
        ly -= sp
    ly = bot + sp
    while ly <= y1 + sp:
        lines.append(ly)
        ly += sp
    keep = np.ones(len(rows), dtype=bool)
    for v in lines:
        keep &= np.abs(rows - v) > max(1.0, 0.12 * sp)
    m = box & keep[:, None]
    best = 0
    for c in range(m.shape[1]):
        run = longest = 0
        for r in range(m.shape[0]):
            if m[r, c]:
                run += 1
            elif keep[r]:
                run = 0
            longest = max(longest, run)
        best = max(best, longest)
    if best < 1.2 * sp * 0.75:          # masked rows are not counted: about a quarter of the stroke
        return False
    band = m[int(max(0, yh - 0.5 * sp - y0)):int(max(0, yh + 0.5 * sp - y0)) + 1]
    cols = np.nonzero(band.any(axis=0))[0] if band.size else np.array([])
    return bool(cols.size and cols.max() - cols.min() + 1 >= 0.45 * sp)


def _line_rows(staff_lines: Sequence[float], spacing: float, y0: int, y1: int):
    lines = [float(v) for v in staff_lines]
    top, bot = lines[0], lines[-1]
    ly = top - spacing
    while ly >= y0 - spacing:
        lines.append(ly)
        ly -= spacing
    ly = bot + spacing
    while ly <= y1 + spacing:
        lines.append(ly)
        ly += spacing
    return lines


def locate_head(binary, staff_lines: Sequence[float], spacing: float, clef: str, x: float, letter: str, octave: str,
                reach: Tuple[float, float] = (1.0, 1.6)) -> Optional[Tuple[int, int, float]]:
    """(left, right, y) of the filled head nearest the reader's x on that line or space, or None."""
    import numpy as np
    if clef not in CLEF_BOTTOM:
        return None
    sp = float(spacing)
    h, w = binary.shape[:2]
    step = int(octave) * 7 + "CDEFGAB".index(letter)
    yh = float(staff_lines[-1]) - (step - CLEF_BOTTOM[clef]) * sp / 2.0
    lines = _line_rows(staff_lines, sp, int(yh - 2 * sp), int(yh + 2 * sp))
    rows = [r for r in range(int(yh - 0.3 * sp), int(yh + 0.3 * sp) + 1)
            if 0 <= r < h and all(abs(r - v) > max(1.0, 0.12 * sp) for v in lines)]
    if not rows:
        return None
    xc = x + HEAD_DX_SP * sp
    xa, xb = int(max(0, xc - (reach[0] + 1.5) * sp)), int(min(w, xc + (reach[1] + 1.5) * sp))
    if xb - xa < 2:
        return None
    full = (binary[rows, xa:xb] > 127).mean(axis=0) >= 0.8
    d = np.diff(np.concatenate([[0], full.astype(np.int8), [0]]))
    runs = [(xa + s0, xa + e0) for s0, e0 in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])
            if e0 - s0 >= 0.7 * sp and xc - reach[0] * sp <= xa + (s0 + e0) / 2 <= xc + reach[1] * sp]
    if not runs:
        return None
    left, right = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - xc))
    return int(left), int(right), yh


def sign_left_located(binary, staff_lines: Sequence[float], spacing: float, clef: str, x: float, letter: str,
                      octave: str) -> Optional[bool]:
    """As :func:`sign_left`, with the head located first: the reader's x can sit on the head itself."""
    import numpy as np
    if clef not in CLEF_BOTTOM:
        return None
    sp = float(spacing)
    h, w = binary.shape[:2]
    head = locate_head(binary, staff_lines, spacing, clef, x, letter, octave)
    if head is None:
        return None
    left, yh = head[0], head[2]
    lines = _line_rows(staff_lines, sp, int(yh - 2 * sp), int(yh + 2 * sp))
    x0, x1 = int(max(0, left - 2.0 * sp)), int(max(0, left - 0.2 * sp))
    y0, y1 = int(max(0, yh - 1.8 * sp)), int(min(h, yh + 1.6 * sp))
    if x1 - x0 < 2 or y1 - y0 < 4:
        return None
    keep = np.array([all(abs(r - v) > max(1.0, 0.12 * sp) for v in lines) for r in range(y0, y1)])
    m = (binary[y0:y1, x0:x1] > 127) & keep[:, None]
    best = 0
    for c in range(m.shape[1]):
        run = longest = 0
        for r in range(m.shape[0]):
            if m[r, c]:
                run += 1
            elif keep[r]:
                run = 0
            longest = max(longest, run)
        best = max(best, longest)
    return best >= 1.6 * sp * 0.75       # a head is ~1 spacing tall, a flat's stem ~2.3


def carry_accidentals(tokens: Sequence[str], x_positions: Optional[Sequence[float]] = None, binary=None,
                      staff_lines: Optional[Sequence[float]] = None, spacing: Optional[float] = None) -> Tuple[List[str], int]:
    """The staff's tokens with each bar's accidentals carried, and the number of heads changed."""
    image = binary is not None and x_positions is not None and staff_lines is not None and spacing
    out: List[str] = []
    fifths, clef = 0, None
    in_force: Dict[Tuple[str, str], int] = {}
    changed = 0
    for i, tok in enumerate(tokens):
        if tok.startswith("barline"):
            in_force = {}
        elif tok.startswith("clef-"):
            clef = tok[5:]
        elif tok.startswith("keySignature-"):
            f = key_fifths(tok)
            fifths = f if f is not None else fifths
            in_force = {}
        else:
            p = _split(tok)
            if p is not None:
                kind, letter, octave, alter, rest = p
                kd = key_alter(fifths, letter)
                held = in_force.get((letter, octave))
                x = float(x_positions[i]) if image and i < len(x_positions) else None
                if held is not None and alter == kd and held != kd:
                    if not image or x is None or not sign_left(binary, staff_lines, spacing, clef, x, letter, octave):
                        tok = f"{kind}{letter}{_SIGN[held]}{octave}{rest}"
                        changed += 1
                        alter = held
                if alter != kd and held is None and image and x is not None \
                        and not sign_left(binary, staff_lines, spacing, clef, x, letter, octave):
                    if kind == "note-" and sign_check_on() and                             sign_left_located(binary, staff_lines, spacing, clef, x, letter, octave) is False:
                        tok = f"{kind}{letter}{_SIGN[kd]}{octave}{rest}"
                        changed += 1
                elif alter != kd or held is not None:
                    in_force[(letter, octave)] = alter
        out.append(tok)
    return out, changed
