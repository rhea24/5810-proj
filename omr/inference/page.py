"""Full-page pipeline: photo/scan of sheet music to staves, tokens and MIDI."""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .dynamics import MARKING_KINDS
from .recognize import StaffRecognizer, normalize_background


@dataclass
class Staff:
    lines: List[int]               # 5 y-coordinates (deskewed image)
    spacing: float
    x0: int
    x1: int
    crop_box: Tuple[int, int, int, int] = (0, 0, 0, 0)   # x0,y0,x1,y1 in the deskewed image
    system: int = 0
    index_in_system: int = 0
    tokens: List[str] = field(default_factory=list)
    confidences: List[float] = field(default_factory=list)
    x_positions: List[int] = field(default_factory=list)
    # [x, {written value: probability}] per note and rest; keyed by x because later steps keep a token's x
    value_posteriors: List[list] = field(default_factory=list)
    clef_check: Optional[Dict] = None

    @property
    def top(self) -> int:
        return self.lines[0]

    @property
    def bottom(self) -> int:
        return self.lines[-1]


@dataclass
class PageResult:
    angle: float
    image: np.ndarray                  # deskewed, normalised grayscale (see ``scale``)
    binary: np.ndarray                 # ink = 255
    staves: List[Staff]
    n_systems: int
    parts: List[List[int]]             # per part: staff indices in reading order
    part_tokens: List[List[str]] = field(default_factory=list)
    scale: float = 1.0                 # image = input * scale (input coordinates = ours / scale)
    braces: List[Tuple[int, int]] = field(default_factory=list)   # (upper, lower) staff indices joined by a brace

    def to_json(self) -> Dict:
        return {
            "angle": self.angle,
            "scale": self.scale,
            "n_staves": len(self.staves),
            "n_systems": self.n_systems,
            "staves": [dict({"lines": s.lines, "spacing": s.spacing, "crop_box": s.crop_box, "system": s.system,
                             "tokens": s.tokens, "confidences": s.confidences, "x_positions": s.x_positions},
                            **({"value_posteriors": s.value_posteriors} if s.value_posteriors else {})) for s in self.staves],
            "parts": self.parts,
            "part_tokens": self.part_tokens,
            "braces": [list(b) for b in self.braces],
        }


PAGE_ABLATION: set = set()
D6_BEFORE = ("legacy_binarize", "legacy_quad", "no_rescue", "no_min_spacing", "legacy_paper")


def set_page_ablation(names) -> set:
    from omr.inference import recognize as _rec
    active = set()
    for n in names or ():
        active.update(D6_BEFORE if n == "d6-before" else [n])
    unknown = active - set(D6_BEFORE)
    if unknown:
        raise ValueError(f"unknown page ablation switch(es): {sorted(unknown)}")
    PAGE_ABLATION.clear()
    PAGE_ABLATION.update(active)
    _rec.PAPER_ESTIMATE_SCALE = 1 if "legacy_paper" in active else 4
    return set(active)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Adaptive binarisation plus a global threshold kept below the paper texture; returns ink = 255."""
    h, w = gray.shape
    paper = float(np.median(gray))
    mad = float(np.median(np.abs(gray[::4, ::4].astype(np.float32) - paper)))
    block = max(15, (min(h, w) // 40) | 1)
    legacy = "legacy_binarize" in PAGE_ABLATION
    c = 15 if legacy else int(max(15, 3.0 * mad))
    binv = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, c)
    t_otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t = float(t_otsu) if legacy else min(float(t_otsu), paper - max(25.0, 6.0 * mad))
    glob = (gray < t).astype(np.uint8) * 255
    # a global threshold marking more than ~12 % of the page caught a shadow or the desk, not ink
    if not legacy and glob.mean() / 255.0 > 0.12:
        return binv
    return cv2.bitwise_or(binv, glob)


def _projection_score(binary_small: np.ndarray, angle: float) -> float:
    h, w = binary_small.shape
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rot = cv2.warpAffine(binary_small, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    proj = rot.sum(axis=1).astype(np.float64) / 255.0
    return float((proj ** 2).sum())


def estimate_skew(binary: np.ndarray, max_angle: float = 12.0) -> float:
    """Angle in degrees (counter-clockwise positive, as cv2.getRotationMatrix2D) that levels the staves."""
    h, w = binary.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(binary, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = (small > 64).astype(np.uint8) * 255
    best_a, best_s = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-6, 1.0):
        s = _projection_score(small, a)
        if s > best_s:
            best_a, best_s = a, s
    for step in (0.25, 0.05):
        center = best_a
        for a in np.arange(center - 4 * step, center + 4 * step + 1e-6, step):
            s = _projection_score(small, a)
            if s > best_s:
                best_a, best_s = a, s
    return float(best_a)


def refine_skew(binary_rotated: np.ndarray, span: float = 0.4, step: float = 0.025) -> float:
    """Residual skew found on long horizontal ink only: chords and beams can pull the coarse estimate off."""
    h, w = binary_rotated.shape
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 40), 1))
    lines = cv2.morphologyEx(binary_rotated, cv2.MORPH_OPEN, k)
    if lines.sum() / 255.0 < 2.0 * w:
        return 0.0
    best_a, best_s = 0.0, _projection_score(lines, 0.0)
    for a in np.arange(-span, span + 1e-6, step):
        if abs(a) < 1e-9:
            continue
        sc = _projection_score(lines, float(a))
        if sc > best_s:
            best_a, best_s = float(a), sc
    return best_a


def rotate_image(img: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    if abs(angle) < 1e-3:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def keystone_correct(gray: np.ndarray, binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
    h, w = binary.shape
    edges = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 20), 1)))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720, threshold=max(50, w // 10), minLineLength=w // 3, maxLineGap=w // 50)
    if lines is None or len(lines) < 4:
        return gray, binary, False
    segs = [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4)]
    segs = [s for s in segs if abs(math.degrees(math.atan2(s[3] - s[1], s[2] - s[0]))) < 5]
    if len(segs) < 4:
        return gray, binary, False
    segs.sort(key=lambda s: (s[1] + s[3]) / 2)
    top, bot = segs[: max(1, len(segs) // 5)], segs[-max(1, len(segs) // 5):]

    def mean_angle(ss):
        return float(np.mean([math.atan2(s[3] - s[1], s[2] - s[0]) for s in ss]))

    at, ab = mean_angle(top), mean_angle(bot)
    if abs(at - ab) < math.radians(0.35):
        return gray, binary, False
    yt = float(np.mean([(s[1] + s[3]) / 2 for s in top]))
    yb = float(np.mean([(s[1] + s[3]) / 2 for s in bot]))
    cx = w / 2.0
    src = np.float32([
        [0, yt - math.tan(at) * cx], [w, yt + math.tan(at) * cx],
        [w, yb + math.tan(ab) * cx], [0, yb - math.tan(ab) * cx],
    ])
    dst = np.float32([[0, yt], [w, yt], [w, yb], [0, yb]])
    H = cv2.getPerspectiveTransform(src, dst)
    gray2 = cv2.warpPerspective(gray, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    bin2 = cv2.warpPerspective(binary, H, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return gray2, bin2, True


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def detect_page_quad(gray: np.ndarray) -> Optional[np.ndarray]:
    """Corners (tl, tr, br, bl) of the sheet when the photo shows a background around it, else None."""
    h, w = gray.shape
    sc = 1000.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
    bh, bw = max(2, small.shape[0] // 30), max(2, small.shape[1] // 30)
    border = np.concatenate([small[:bh].ravel(), small[-bh:].ravel(), small[:, :bw].ravel(), small[:, -bw:].ravel()])
    if np.median(border) > 170:
        return None
    blur = cv2.GaussianBlur(small, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    frac = mask.mean() / 255.0
    if frac > 0.93 or frac < 0.15:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 0.3 * small.shape[0] * small.shape[1]:
        return None
    peri = cv2.arcLength(c, True)
    approx = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        a = cv2.approxPolyDP(c, eps * peri, True)
        if len(a) == 4:
            approx = a
            break
    if approx is None:
        rect = cv2.minAreaRect(c)
        approx = cv2.boxPoints(rect)
    quad = _order_quad(np.array(approx, np.float32)) / sc
    full = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    if np.abs(quad - full).max() < 0.03 * max(h, w):
        return None
    if "legacy_quad" in PAGE_ABLATION:
        return quad
    margin = 0.01 * max(h, w)
    on_border = sum(1 for x, y in quad if x < margin or y < margin or x > w - margin or y > h - margin)
    if on_border >= 2:
        return None
    for i in range(4):
        p0, p1, p2 = quad[i - 1], quad[i], quad[(i + 1) % 4]
        v1, v2 = p0 - p1, p2 - p1
        cosang = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6))
        if abs(np.degrees(np.arccos(np.clip(cosang, -1, 1))) - 90.0) > 25.0:
            return None
    return quad


def rectify_page(gray: np.ndarray, quad: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = quad
    wa, wb = np.linalg.norm(br - bl), np.linalg.norm(tr - tl)
    ha, hb = np.linalg.norm(tr - br), np.linalg.norm(tl - bl)
    W, H = int(max(wa, wb)), int(max(ha, hb))
    if W < 50 or H < 50:
        return gray
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(gray, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _long_runs(row: np.ndarray, min_len: int) -> Tuple[int, int, int]:
    nz = row > 0
    if not nz.any():
        return 0, 0, 0
    d = np.diff(np.concatenate([[0], nz.astype(np.int8), [0]]))
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0]
    lens = ends - starts
    keep = lens >= min_len
    if not keep.any():
        return 0, 0, 0
    return int(lens[keep].sum()), int(starts[keep].min()), int(ends[keep].max() - 1)


def detect_staff_lines(binary: np.ndarray, min_run_frac: float = 0.15, min_rel: float = 0.0
                       ) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    return _detect_staff_lines(binary, min_run_frac, min_rel)


def _detect_staff_lines(binary: np.ndarray, min_run_frac: float = 0.15, min_rel: float = 0.0
                        ) -> Tuple[List[Tuple[int, int, int, int]], np.ndarray]:
    """Candidate staff lines as (y_center, thickness, x0, x1)."""
    h, w = binary.shape
    proj = binary.sum(axis=1).astype(np.float64) / 255.0
    if proj.max() <= 0:
        return [], proj
    min_run = max(20, int(min_run_frac * w))
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, w // 200), 1))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)
    run_len = np.zeros(h, dtype=np.int32)
    run_x0 = np.zeros(h, dtype=np.int32)
    run_x1 = np.zeros(h, dtype=np.int32)
    cand_rows = np.nonzero(proj >= min_run)[0]
    piece = max(12, int(0.04 * w))                   # pieces shorter than this are symbols, not line fragments
    for y in cand_rows:
        L, a, b = _long_runs(closed[y], piece)
        run_len[y], run_x0[y], run_x1[y] = L, a, b
    rows = run_len >= min_run
    lines = []
    y = 0
    max_thick = max(6, h // 100)
    while y < h:
        if rows[y]:
            y0 = y
            while y < h and rows[y]:
                y += 1
            y1 = y - 1
            thick = y1 - y0 + 1
            if thick <= max_thick:
                yc = (y0 + y1) // 2
                best = max(range(y0, y1 + 1), key=lambda r: run_len[r])
                lines.append((yc, thick, int(run_x0[best]), int(run_x1[best])))
            else:
                seg = proj[y0:y1 + 1]
                mins = [i for i in range(1, len(seg) - 1) if seg[i] < seg[i - 1] and seg[i] <= seg[i + 1]]
                bounds = [y0] + [y0 + m for m in mins] + [y1 + 1]
                for a, b in zip(bounds[:-1], bounds[1:]):
                    if 0 < b - a <= max_thick:
                        yc = (a + b - 1) // 2
                        best = max(range(a, b), key=lambda r: run_len[r])
                        lines.append((yc, b - a, int(run_x0[best]), int(run_x1[best])))
        else:
            y += 1
    return lines, proj


def _line_fills(closed: np.ndarray, ys: Sequence[float], x0: int, x1: int) -> List[float]:
    """Inked share of each line's columns: staff lines are nearly continuous, slur and beam rows are not."""
    h, w = closed.shape
    out = []
    for y in ys:
        yi = int(round(y))
        if yi < 0 or yi >= h or x1 <= x0:
            out.append(0.0)
            continue
        band = closed[max(0, yi - 1): min(h, yi + 2), max(0, x0): min(w, x1 + 1)]
        out.append(float((band.max(axis=0) > 0).mean()) if band.size else 0.0)
    return out


def group_staves(lines: Sequence[Tuple[int, int, int, int]], page_w: int,
                 binary: Optional[np.ndarray] = None, spacing: Optional[float] = None) -> List[Staff]:
    if len(lines) < 5:
        return []
    lines = sorted(lines, key=lambda l: l[0])
    ys = np.array([l[0] for l in lines], dtype=np.float64)
    gaps = np.diff(ys)
    gaps = gaps[gaps > 0]
    if len(gaps) == 0:
        return []
    if spacing is None:
        hist_gaps = np.sort(gaps)
        spacing = float(np.median(hist_gaps[: max(1, len(hist_gaps) * 3 // 5)]))
    tol = 0.3 * spacing
    closed = None
    if binary is not None:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, binary.shape[1] // 200), 1))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k)

    def find_near(y_target: float, x0: int, x1: int, start: int) -> Optional[int]:
        best, best_d = None, tol + 1
        for k in range(start, len(lines)):
            if ys[k] > y_target + tol:
                break
            if ys[k] < y_target - tol:
                continue
            ov = min(x1, lines[k][3]) - max(x0, lines[k][2])
            if ov < 0.6 * min(x1 - x0, lines[k][3] - lines[k][2]):
                continue
            d = abs(ys[k] - y_target)
            if d < best_d:
                best, best_d = k, d
        return best

    candidates = []
    for i in range(len(lines)):
        x0, x1 = lines[i][2], lines[i][3]
        group_y: List[float] = [ys[i]]
        group_idx: List[int] = [i]
        sp = spacing
        missing = 0
        last_idx = i
        for _ in range(4):
            target = group_y[-1] + sp
            nxt = find_near(target, x0, x1, last_idx + 1)
            if nxt is None:
                if missing >= 1:
                    break
                missing += 1
                group_y.append(target)
                continue
            group_idx.append(nxt)
            group_y.append(ys[nxt])
            last_idx = nxt
            real = [ys[k] for k in group_idx]
            if len(real) >= 2:
                sp = float((real[-1] - real[0]) / (len(group_y) - 1))
        if not (len(group_y) == 5 and len(group_idx) >= 4 and group_y[-1] == ys[group_idx[-1]]):
            continue
        sel = [lines[k] for k in group_idx]
        sp = float((group_y[-1] - group_y[0]) / 4.0)
        gx0 = int(min(l[2] for l in sel))
        gx1 = int(max(l[3] for l in sel))
        if not (gx1 - gx0 > 0.08 * page_w and gx1 - gx0 > 12 * sp):
            continue
        if closed is not None:
            fills = _line_fills(closed, group_y, gx0, gx1)
            if sum(f >= 0.4 for f in fills) < 3:
                continue
            score = float(sum(fills))
        else:
            score = float(len(group_idx))
        candidates.append((score, group_y[0], group_y, group_idx, gx0, gx1, sp))

    candidates.sort(key=lambda c: (-c[0], c[1]))
    kept: List[Tuple[float, float, List[int]]] = []
    staves: List[Staff] = []
    for score, top, group_y, group_idx, gx0, gx1, sp in candidates:
        bottom = group_y[-1]
        clash = False
        for k_top, k_bottom, k_idx in kept:
            if (top <= k_bottom and bottom >= k_top) or set(group_idx) & set(k_idx):
                clash = True
                break
        if clash:
            continue
        kept.append((top, bottom, group_idx))
        staves.append(Staff(lines=[int(round(v)) for v in group_y], spacing=sp, x0=gx0, x1=gx1))
    staves.sort(key=lambda s: s.top)
    return staves


def _gap_split(binary: np.ndarray, upper: Staff, lower: Staff) -> float:
    """The emptiest row band between two staves: notes on many ledger lines can reach past the midpoint."""
    sp = float(max(upper.spacing, lower.spacing))
    a, b = int(upper.bottom + sp), int(lower.top - sp)
    mid = (upper.bottom + lower.top) / 2.0
    if b - a < 3:
        return mid
    x0, x1 = int(min(upper.x0, lower.x0)), int(max(upper.x1, lower.x1))
    prof = (binary[a:b + 1, x0:x1 + 1] > 0).sum(axis=1).astype(np.float64)
    k = max(1, int(round(0.5 * sp)))
    sm = np.convolve(prof, np.ones(k) / k, mode="same")
    lo = sm.min()
    cands = np.nonzero(sm <= lo + 1e-6)[0]
    best = cands[np.argmin(np.abs(a + cands - mid))]
    return float(a + best)


def crop_boxes(staves: List[Staff], binary: np.ndarray, margin_mult: float = 1.3, max_mult: float = 4.0) -> None:
    tall = os.environ.get("OMR_CROP_TALL", "0") == "1"
    h, w = binary.shape
    for k, s in enumerate(staves):
        sp = s.spacing
        base_top = s.top - margin_mult * sp
        base_bot = s.bottom + margin_mult * sp
        lim_top = s.top - (8.0 if tall else max_mult) * sp
        lim_bot = s.bottom + (6.0 if tall else max_mult) * sp
        if k > 0:
            split = _gap_split(binary, staves[k - 1], s) if tall else None
            lim_top = max(lim_top, split if split is not None else (staves[k - 1].bottom + s.top) / 2.0)
        if k + 1 < len(staves):
            split = _gap_split(binary, s, staves[k + 1]) if tall else None
            lim_bot = min(lim_bot, split if split is not None else (s.bottom + staves[k + 1].top) / 2.0)
        lim_top, lim_bot = int(max(0, lim_top)), int(min(h - 1, lim_bot))
        # left: skip the system bracket / brace / joining barline (PRIMUS incipits start at bare staff lines)
        x0, x1 = max(0, s.x0 + int(0.6 * sp)), min(w, s.x1 + int(0.15 * sp))
        region = binary[lim_top:lim_bot + 1, x0:x1]
        prof = region.sum(axis=1) / 255.0
        ink_rows = np.nonzero(prof > max(2, 0.004 * (x1 - x0)))[0]
        top, bot = base_top, base_bot
        if len(ink_rows):
            top = min(top, lim_top + ink_rows.min() - 0.3 * sp)
            bot = max(bot, lim_top + ink_rows.max() + 0.3 * sp)
        top = int(max(lim_top, top)); bot = int(min(lim_bot, bot))
        s.crop_box = (x0, top, x1, bot)


def _true_left(s: Staff, binary: np.ndarray) -> int:
    """The staff's left end, followed leftward from x0 along its own lines across a clef or a brace."""
    sp = float(s.spacing)
    rows = [int(round(y)) for y in s.lines]
    h = binary.shape[0]
    x, left, gap = int(s.x0), int(s.x0), 0
    while x > 0 and gap <= 2 * sp:
        x -= 1
        n = sum(1 for y in rows if binary[max(0, y - 3):min(h, y + 4), x].any())
        if n >= 3:
            left, gap = x, 0
        else:
            gap += 1
    return left


def _body_left(s: Staff, binary: np.ndarray) -> int:
    """Where the staff's body begins, walked leftward from its middle; a part name beside it is left out."""
    sp = float(s.spacing)
    rows = [int(round(y)) for y in s.lines]
    h = binary.shape[0]
    x = int((s.x0 + s.x1) // 2)
    left, gap = x, 0
    while x > 0 and gap <= 0.5 * sp:
        x -= 1
        n = sum(1 for y in rows if binary[max(0, y - 2):min(h, y + 3), x].any())
        if n >= 4:
            left, gap = x, 0
        else:
            gap += 1
    return left


def _vertical_run(binary: np.ndarray, x: int, y: int, limit: int) -> int:
    h = binary.shape[0]
    n, a = 1, y - 1
    while a >= 0 and binary[a, x] and n <= limit:
        n += 1
        a -= 1
    a = y + 1
    while a < h and binary[a, x] and n <= limit:
        n += 1
        a += 1
    return n


def _track_end(s: Staff, binary: np.ndarray, start: int, direction: int, lines_only_after_gap: bool = False) -> int:
    """``lines_only_after_gap``: after a gap only ink that looks like staff lines is followed, not a brace."""
    h, w = binary.shape
    sp = float(s.spacing)
    rows = [float(y) for y in s.lines]
    x, last, gap = int(start), int(start), 0
    limit, confirm, g_min = max(3, int(round(0.5 * sp))), max(3, int(round(0.5 * sp))), max(2, int(round(0.15 * sp)))
    after_gap, run = False, 0
    while 0 < x < w - 1 and gap <= 1.5 * sp:
        x += direction
        n = 0
        for i, y in enumerate(rows):
            yi = int(round(y))
            lo = max(0, yi - 2)
            col = binary[lo:min(h, yi + 3), x]
            hits = np.nonzero(col)[0]
            if hits.size:
                if after_gap and _vertical_run(binary, x, lo + int(hits[len(hits) // 2]), limit) > limit:
                    continue
                n += 1
                rows[i] = 0.8 * y + 0.2 * (lo + float(hits.mean()))
        if after_gap:
            if n >= 3:
                run += 1
                if run >= confirm:
                    last, gap, after_gap, run = x, 0, False, 0
            else:
                gap += 1 + run
                run = 0
        elif n >= 3:
            last, gap = x, 0
        else:
            gap += 1
            after_gap = lines_only_after_gap and gap >= g_min
    return last


def track_extents(staves: List[Staff], binary: np.ndarray, lines_only_after_gap: bool = False) -> None:
    """Each staff's x0 / x1 followed outward along its lines: a one-row ink run stops where they drift."""
    for s in staves:
        x1 = _track_end(s, binary, s.x1, +1)
        x0 = _track_end(s, binary, s.x0, -1, lines_only_after_gap)
        s.x0, s.x1 = min(s.x0, x0), max(s.x1, x1)


def _joined(a: Staff, b: Staff, binary: np.ndarray, page_left: Optional[int] = None) -> bool:
    sp = max(a.spacing, b.spacing)
    gap_top, gap_bot = a.bottom + 1, b.top - 1
    gap = gap_bot - gap_top + 1
    if gap <= 0:
        return True
    if gap > 24 * sp:
        return False
    strip = binary[gap_top:gap_bot + 1]
    if strip.size == 0:
        return False
    col = strip.sum(axis=0) / 255.0 / float(gap)
    left_edge = min(a.x0, b.x0) if page_left is None else min(a.x0, b.x0, int(page_left))
    x_lo = max(0, int(left_edge - 3 * sp))
    x_hi = min(binary.shape[1], int(max(a.x0, b.x0) + 2 * sp))
    if os.environ.get("OMR_PAGE_TRUE_LEFT", "0") == "1":
        la, lb = _true_left(a, binary), _true_left(b, binary)
        x_lo = max(0, int(min(la, lb, left_edge) - 3 * sp))
        x_hi = min(binary.shape[1], int(max(x_hi, max(la, lb) + 2 * sp)))
    if os.environ.get("OMR_PAGE_BODY_LEFT", "0") == "1":
        x_hi = min(binary.shape[1], int(max(x_hi, max(_body_left(a, binary), _body_left(b, binary)) + 2 * sp)))
    left = float(col[x_lo:x_hi].max()) if x_hi > x_lo else 0.0
    if left >= 0.9:
        return True
    if gap > 12 * sp:
        return False
    if left >= 0.6:
        return True
    x_lo = max(a.x0, b.x0); x_hi = min(a.x1, b.x1)
    if x_hi > x_lo:
        strong = col[x_lo:x_hi] >= 0.7
        runs = int(np.sum(strong[1:] & ~strong[:-1]) + (1 if strong[0] else 0))
        if runs >= 2:
            return True
    if gap < 4.5 * sp:
        return True
    return False


def _add_tilted_staves(staves: List[Staff], lines, binary: np.ndarray) -> List[Staff]:
    """Lines are read again on a copy thickened by a few rows, where a locally tilted line is one run."""
    if not staves:
        return staves
    h, w = binary.shape
    thick = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    extra, _ = _detect_staff_lines(thick)
    sp = float(np.median([s.spacing for s in staves]))
    covered = [(s.top - 1.5 * sp, s.bottom + 1.5 * sp) for s in staves]
    free = [l for l in extra if not any(a <= l[0] <= b for a, b in covered)]
    if len(free) < 5:
        return staves
    if os.environ.get("OMR_PAGE_TILT_BANDS", "0") == "1":
        new = _tilted_by_band(staves, free, binary)
    else:
        new = group_staves(free, w, binary)
        new = [s for s in new if abs(s.spacing - sp) <= 0.25 * sp]
    if not new:
        return staves
    return sorted(staves + new, key=lambda s: s.top)


def _tilted_by_band(staves: List[Staff], free, binary: np.ndarray) -> List[Staff]:
    w = binary.shape[1]
    sizes = sorted({round(s.spacing, 1) for s in staves})
    sp = float(np.median([s.spacing for s in staves]))
    bands: List[list] = []
    for l in sorted(free, key=lambda l: l[0]):
        if bands and l[0] - bands[-1][-1][0] <= 2.5 * sp:
            bands[-1].append(l)
        else:
            bands.append([l])
    new: List[Staff] = []
    for band in bands:
        if len(band) < 5:
            continue
        best: List[Staff] = []
        for q in sizes:
            got = [s for s in group_staves(band, w, binary, spacing=q) if abs(s.spacing - q) <= 0.25 * q]
            if len(got) > len(best):
                best = got
        for s in best:
            if not any(s.top <= o.bottom and s.bottom >= o.top for o in new):
                new.append(s)
    return new


def group_systems(staves: List[Staff], binary: np.ndarray) -> int:
    if not staves:
        return 0
    sys_id = 0
    staves[0].system = 0
    staves[0].index_in_system = 0
    # the page's robust left staff edge (a quarter of the staves may report a truncated left end)
    page_left = int(np.percentile([s.x0 for s in staves], 25)) if len(staves) >= 4 else None
    for k in range(1, len(staves)):
        a, b = staves[k - 1], staves[k]
        joined = _joined(a, b, binary, page_left)
        if not joined:
            sys_id += 1
        b.system = sys_id
        b.index_in_system = 0 if not joined else a.index_in_system + 1
    return sys_id + 1


def unify_system_extents(staves: List[Staff]) -> None:
    by_sys: Dict[int, List[Staff]] = {}
    for s in staves:
        by_sys.setdefault(s.system, []).append(s)
    for group in by_sys.values():
        if len(group) < 2:
            continue
        x0 = int(np.median([s.x0 for s in group]))   # median: robust to a bracket or a faint line end
        x1 = int(max(s.x1 for s in group))
        for s in group:
            s.x0, s.x1 = x0, x1


# how far left of the staff start (in spacings) a brace piece touching the staff region must reach
BRACE_LEFT_REACH = 0.3
BRACE_D38 = os.environ.get("OMR_D38_BRACES", "1") != "0"


def _ink_run(row: np.ndarray, start: int) -> int:
    x = start
    while x < row.shape[0] and row[x]:
        x += 1
    return x - start


def detect_braces(staves: List[Staff], binary: np.ndarray) -> List[Tuple[int, int]]:
    """(upper, lower) staff pairs joined by a curly brace: its left edge wanders, a bracket's is straight."""
    pairs: List[Tuple[int, int]] = []
    if os.environ.get("OMR_BRACES", "1") == "0":
        return pairs
    h, w = binary.shape
    starts: Dict[int, list] = {}
    for s in staves:
        starts.setdefault(s.system, []).append(s.x0)
    # a staff start errs left by a spacing or two at most (brace ink) but right without bound (a clef)
    sys_lo = {k: float(np.percentile(v, 25)) for k, v in starts.items()}
    sys_hi = {k: float(np.median(v)) for k, v in starts.items()}
    for k in range(1, len(staves)):
        a, b = staves[k - 1], staves[k]
        if a.system != b.system:
            continue
        sp = max(a.spacing, b.spacing)
        x_pair = min(a.x0, b.x0)
        if BRACE_D38:
            x_lo, x0 = min(x_pair, sys_lo[a.system]), max(x_pair, sys_hi[a.system])
        else:
            x_lo = x0 = x_pair
        # the brace tip can touch the staff's left end, so the band reaches slightly past x0
        xa, xb = max(0, int(x_lo - 2.5 * sp)), min(w, int(x0 + 0.4 * sp))
        ya, yb = max(0, int(a.top - 0.5 * sp)), min(h, int(b.bottom + 0.5 * sp))
        if xb - xa < 3 or yb - ya < 4 * sp:
            continue
        win = (binary[ya:yb, xa:xb] > 0).astype(np.uint8)
        win = cv2.morphologyEx(win, cv2.MORPH_CLOSE, np.ones((max(3, int(0.5 * sp)), 3), np.uint8))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
        span = b.bottom - a.top
        # a piece touching the band's right border is a clef or key signature
        reach = BRACE_LEFT_REACH if BRACE_D38 else 1.0
        keep = [i for i in range(1, n) if stats[i][3] >= 0.2 * span and 0.25 * sp <= stats[i][2] <= 3.0 * sp
                and (stats[i][0] + stats[i][2] < (xb - xa) - 1 or stats[i][0] + xa <= x0 - reach * sp)]
        if not keep:
            continue
        mask = np.isin(lab, keep)
        rows = np.nonzero(mask.any(axis=1))[0]
        if len(rows) < 0.6 * span:
            continue
        left = np.array([np.argmax(mask[r]) for r in rows], dtype=np.float32)
        if BRACE_D38:
            sel = left <= float(left.max()) - 0.2 * sp
            dev = [r for r, l in zip(rows[sel], left[sel]) if _ink_run(mask[r], int(l)) < 1.0 * sp]
            # the longest run of bulging rows, gaps of up to one spacing bridged
            best, start, prev = (0, 0, -1), None, None
            for r in dev + [None]:
                if r is None or (prev is not None and r - prev > 1.0 * sp):
                    if start is not None and prev - start + 1 > best[0]:
                        best = (prev - start + 1, start, prev)
                    start = r
                elif start is None:
                    start = r
                prev = r
            if best[0] < 0.5 * span or best[1] > (a.top - ya) + 2.5 * sp or best[2] < (b.bottom - ya) - 2.5 * sp:
                continue
        inner = left[int(0.1 * len(rows)): max(int(0.1 * len(rows)) + 2, int(0.9 * len(rows)))]
        if float(inner.std()) >= 0.08 * sp and float(inner.max() - inner.min()) >= 0.4 * sp:
            pairs.append((k - 1, k))
    return pairs


def assign_parts(staves: List[Staff]) -> List[List[int]]:
    n_per_system: Dict[int, int] = {}
    for s in staves:
        n_per_system[s.system] = max(n_per_system.get(s.system, 0), s.index_in_system + 1)
    n_parts = max(n_per_system.values()) if n_per_system else 0
    parts: List[List[int]] = [[] for _ in range(n_parts)]
    for i, s in enumerate(staves):
        parts[s.index_in_system].append(i)
    return [p for p in parts if p]


STATE_KINDS = ("clef-", "keySignature-", "timeSignature-")


def merged_part_indices(staff_token_lists: Sequence[Sequence[str]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    state = {"clef-": None, "keySignature-": None, "timeSignature-": None}
    for si, toks in enumerate(staff_token_lists):
        toks = list(toks)
        i = 0
        while i < len(toks) and toks[i].startswith(STATE_KINDS):
            kind = next(k for k in STATE_KINDS if toks[i].startswith(k))
            if state[kind] != toks[i]:
                out.append((si, i))
                state[kind] = toks[i]
            i += 1
        for j in range(i, len(toks)):
            if toks[j].startswith(STATE_KINDS):
                kind = next(k for k in STATE_KINDS if toks[j].startswith(k))
                state[kind] = toks[j]
            out.append((si, j))
    return out


def merge_part_tokens(staff_token_lists: Sequence[Sequence[str]]) -> List[str]:
    """Concatenate one part's staves, dropping a clef, key or metre restated unchanged at a staff's start."""
    lists = [list(toks) for toks in staff_token_lists]
    return [lists[si][ti] for si, ti in merged_part_indices(lists)]


def merge_part_origins(staff_token_lists: Sequence[Sequence[str]], staff_origins: Sequence[Sequence]) -> List:
    lists = [list(toks) for toks in staff_token_lists]
    return [staff_origins[si][ti] for si, ti in merged_part_indices(lists)]


def apply_bar_repair(page: "PageResult", metre_hint: Optional[Dict[int, Tuple[int, int]]] = None) -> List[Dict]:
    """Repair each part's bars against its metre; ``page.metre_out[part]`` is the metre at the page's end."""
    from omr.inference.dynamics import MARKING_KINDS
    from omr.music.bar_repair import DEFAULT_STEPS, metre_at_end, posteriors_by_token, repair_part
    metre_hint = metre_hint or {}
    reports = []
    page.metre_out = {}
    for pi, part in enumerate(page.parts):
        staves = [page.staves[i] for i in part]
        if not staves:
            continue
        posts = [posteriors_by_token(st.tokens, st.x_positions, st.value_posteriors) for st in staves]
        steps = tuple(x for x in os.environ.get("OMR_BAR_REPAIR_STEPS", ",".join(DEFAULT_STEPS)).split(",") if x)
        kw = {"triplet_cost": float(os.environ["OMR_BAR_TRIPLET_COST"])} if os.environ.get("OMR_BAR_TRIPLET_COST") else {}
        if os.environ.get("OMR_BAR_VALUE_MARGIN"):
            kw["value_margin"] = float(os.environ["OMR_BAR_VALUE_MARGIN"])
        new, rep = repair_part([st.tokens for st in staves], posts, metre_hint.get(pi), steps=steps, **kw)
        for st, lst in zip(staves, new):
            conf_of = {}
            ci = 0
            for t, tok in enumerate(st.tokens):
                if not tok.startswith(MARKING_KINDS) and ci < len(st.confidences):
                    conf_of[t] = st.confidences[ci]
                    ci += 1
            toks, xs, cs = [], [], []
            for tok, t in lst:
                if t is not None and t < len(st.x_positions):
                    x = st.x_positions[t]
                else:
                    x = xs[-1] if xs else (st.x_positions[0] if st.x_positions else st.x0)
                toks.append(tok)
                xs.append(x)
                if not tok.startswith(MARKING_KINDS):
                    cs.append(conf_of.get(t, 1.0) if t is not None else 1.0)
            if len(st.x_positions) >= len(st.tokens):
                st.tokens, st.x_positions, st.confidences = toks, xs, cs
        page.metre_out[pi] = metre_at_end([tok for lst in new for tok, _ in lst], metre_hint.get(pi))
        reports.append({"part": pi, "counts": rep.get("counts"), "before": rep.get("before"), "after": rep.get("after"),
                        "actions": [a for a in rep.get("actions", []) if a["action"] != "none"],
                        "unrepaired": [a for a in rep.get("actions", []) if a["action"] == "none"],
                        "time_signatures": rep.get("time_signatures")})
    return reports


class PagePipeline:
    def __init__(self, recognizer: StaffRecognizer, keystone: bool = True, beam: int = 0):
        self.rec = recognizer
        self.keystone = keystone
        self.beam = beam
        self.metre_hint: Dict[int, Tuple[int, int]] = {}
        self.defer_bar_repair = False
        self.bar_report: List[Dict] = []

    @staticmethod
    def _rescue_short_staves(staves: List[Staff], binary: np.ndarray) -> List[Staff]:
        """Second pass with a lower run threshold: blur breaks the lines of short final systems into pieces."""
        if not staves or "no_rescue" in PAGE_ABLATION:
            return staves
        sp_med = float(np.median([s.spacing for s in staves]))
        lines2, _ = detect_staff_lines(binary, min_run_frac=0.06)
        extra: List[Staff] = []
        for s in group_staves(lines2, binary.shape[1], binary):
            if abs(s.spacing - sp_med) > 0.15 * sp_med:
                continue
            if any(abs(s.top - t.top) < 3.0 * sp_med for t in staves + extra):
                continue
            extra.append(s)
        if not extra:
            return staves
        return sorted(staves + extra, key=lambda s: s.top)

    def analyze(self, image: np.ndarray, deskew: bool = True, page_crop: bool = True) -> PageResult:
        page = self._analyze_once(image, deskew=deskew, page_crop=page_crop)
        self.upscale_report = None
        thr = float(os.environ.get("OMR_UPSCALE_SMALL", "0") or 0)
        if thr > 0:
            sp = float(np.median([s.spacing for s in page.staves])) / max(page.scale, 1e-6) if page.staves else 0.0
            if sp < thr:
                target = float(os.environ.get("OMR_UPSCALE_TARGET", "20") or 20)
                f = min(target / sp, 4.0) if sp > 0 else 2.0
                gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                big = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
                page2 = self._analyze_once(big, deskew=deskew, page_crop=page_crop)
                if page2.staves and len(page2.staves) >= len(page.staves):
                    page2.scale *= f
                    self.upscale_report = {"spacing": sp, "factor": f, "staves_before": len(page.staves),
                                           "staves_after": len(page2.staves)}
                    return page2
        return page

    def _analyze_once(self, image: np.ndarray, deskew: bool = True, page_crop: bool = True) -> PageResult:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scale = 1.0
        if max(h, w) > 4800:
            scale = 4800.0 / max(h, w)
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        self.page_quad = None
        if page_crop:
            quad = detect_page_quad(gray)
            if quad is not None:
                gray = rectify_page(gray, quad)
                self.page_quad = quad
        norm = normalize_background(gray)
        binary = binarize(norm)
        angle = 0.0
        if deskew:
            angle = estimate_skew(binary)
            if os.environ.get("OMR_SKEW_REFINE", "0") == "1":
                angle += refine_skew(rotate_image(binary, angle, 0) if abs(angle) > 0.05 else binary)
            if abs(angle) > 0.05:
                norm = rotate_image(norm, angle, 255)
                binary = binarize(norm)
        if self.keystone:
            norm, binary, did = keystone_correct(norm, binary)
            if did:
                binary = binarize(norm)
        lines, _ = detect_staff_lines(binary)
        staves = group_staves(lines, binary.shape[1], binary)
        if os.environ.get("OMR_PAGE_TILT", "0") == "1":
            staves = _add_tilted_staves(staves, lines, binary)
        extent = os.environ.get("OMR_PAGE_TRACK_EXTENT", "late")
        if extent == "1":
            track_extents(staves, binary)
        # paper texture can only form "staves" a few pixels apart: real staff spacing is >= 0.25 % of the width
        min_sp = max(4.0, 0.0025 * binary.shape[1])
        if "no_min_spacing" not in PAGE_ABLATION:
            staves = [s for s in staves if s.spacing >= min_sp]
        staves = self._rescue_short_staves(staves, binary)
        n_systems = group_systems(staves, binary)
        # braces are looked for next to each staff's own left end
        braces = detect_braces(staves, binary)
        if extent == "late":
            track_extents(staves, binary, lines_only_after_gap=True)
        unify_system_extents(staves)
        crop_boxes(staves, binary)
        parts = assign_parts(staves)
        return PageResult(angle=angle, image=norm, binary=binary, staves=staves, n_systems=n_systems, parts=parts, scale=scale,
                          braces=braces)

    def recognize(self, page: PageResult) -> PageResult:
        # OMR_READ_XSCALE: crops stretched for an engraving that sets its notes closer than the training renders
        xs = float(os.environ.get("OMR_READ_XSCALE", "1") or 1)
        crops = []
        for s in page.staves:
            x0, y0, x1, y1 = s.crop_box
            c = page.image[y0:y1 + 1, x0:x1 + 1]
            if abs(xs - 1.0) > 1e-3:
                c = cv2.resize(c, (max(1, int(round(c.shape[1] * xs))), c.shape[0]), interpolation=cv2.INTER_LINEAR)
            crops.append(c)
        results = self.rec.recognize_batch(crops, beam=self.beam) if crops else []
        for s, r in zip(page.staves, results):
            s.tokens = r["tokens"]
            s.confidences = r["confidences"]
            s.x_positions = ([s.crop_box[0] + x for x in r["x_positions"]] if abs(xs - 1.0) <= 1e-3
                             else [s.crop_box[0] + int(round(x / xs)) for x in r["x_positions"]])
            if r.get("value_posteriors") is not None:
                s.value_posteriors = [[x, vp] for x, vp in zip(s.x_positions, r["value_posteriors"]) if vp]
        from omr.inference.clefs import check_page, clef_check_on
        if clef_check_on() and abs(xs - 1.0) <= 1e-3:
            self.clef_report = check_page(page.staves, crops, page.binary)
        if chord_snap_on():
            from omr.inference.chord_snap import snap_staff
            self.chord_snap_report = {}
            for s in page.staves:
                if any(tok.startswith("chord-") for tok in s.tokens):
                    old_tokens, old_x, old_c = s.tokens, s.x_positions, s.confidences
                    s.tokens = snap_staff(old_tokens, old_x, page.binary, s.lines, s.spacing, report=self.chord_snap_report)
                    s.x_positions, s.confidences = _aligned_after_snap(old_tokens, old_x, old_c, s.tokens)
        if glyph_drop_on():
            from omr.inference.tempo import metronome_glyphs
            self.glyph_drop_report = []
            for k, s in enumerate(page.staves):
                if not any(t.startswith("note-") for t in s.tokens) or len(s.x_positions) < len(s.tokens):
                    continue
                gx = [x for _, x in metronome_glyphs(page.image, s, head_max_sp=1.45)]
                if not gx:
                    continue
                s.tokens, s.x_positions, s.confidences, n = drop_glyph_notes(s.tokens, s.x_positions, s.confidences, gx,
                                                                             float(s.spacing))
                if n:
                    self.glyph_drop_report.append({"staff": k, "glyphs": gx, "dropped": n})
        from omr.inference.keys import key_smooth_on, respell, smooth_keys, staff_key
        if key_smooth_on() and page.staves and len({s.system for s in page.staves}) == len(page.staves):
            order = sorted(range(len(page.staves)), key=lambda i: page.staves[i].top)
            keys = [staff_key(page.staves[i].tokens) for i in order]
            self.key_report = {"read": keys, "used": smooth_keys(keys), "respelled": 0}
            for i, k_old, k_new in zip(order, keys, self.key_report["used"]):
                st = page.staves[i]
                if k_new is not None and k_new != k_old and len(st.x_positions) >= len(st.tokens):
                    new_tokens, c = respell(st.tokens, k_old, k_new)
                    # at most one key signature token is added or dropped: its x follows
                    xs, cs = list(st.x_positions), list(st.confidences)
                    if len(new_tokens) != len(st.tokens):
                        j = next((q for q, (a, b) in enumerate(zip(st.tokens, new_tokens)) if a != b), min(len(st.tokens), len(new_tokens)))
                        if len(new_tokens) > len(st.tokens):
                            xs.insert(j, xs[j] if j < len(xs) else (xs[-1] if xs else 0))
                            cs.insert(j, 1.0)
                        else:
                            xs.pop(j)
                            if j < len(cs):
                                cs.pop(j)
                    st.tokens, st.x_positions, st.confidences = new_tokens, xs, cs
                    self.key_report["respelled"] += c
        from omr.inference.keys import key_vote_on, vote_page_keys
        if key_vote_on():
            self.key_vote_report = vote_page_keys(page.staves, two_staff_prior=os.environ.get("OMR_KEY_VOTE_TWO", "0") == "1")
        from omr.inference.accidentals import carry_accidentals, carry_on
        if carry_on():
            self.carry_report = 0
            for s in page.staves:
                if len(s.x_positions) >= len(s.tokens):
                    s.tokens, n = carry_accidentals(s.tokens, s.x_positions, page.binary, s.lines, float(s.spacing))
                    self.carry_report += n
        from omr.music.bar_repair import bar_repair_on
        if bar_repair_on() and not self.defer_bar_repair:
            self.bar_report = apply_bar_repair(page, self.metre_hint)
        page.part_tokens = [merge_part_tokens([page.staves[i].tokens for i in part]) for part in page.parts]
        return page

    def run(self, image: np.ndarray, deskew: bool = True, page_crop: bool = True) -> PageResult:
        return self.recognize(self.analyze(image, deskew=deskew, page_crop=page_crop))


# the top line of each clef as a diatonic step (octave * 7 + letter index, C = 0)
_CLEF_TOP_STEP = {"G2": 38, "G1": 40, "F4": 26, "F3": 28, "F5": 24, "C1": 36, "C2": 34, "C3": 32, "C4": 30, "C5": 28}
_PITCH_RE = re.compile(r"^([A-G])(?:#{1,2}|b{1,2}|N)?(-?\d)$")


def glyph_drop_on() -> bool:
    return os.environ.get("OMR_TEMPO_GLYPH_DROP", "0") == "1"


def drop_glyph_notes(tokens: Sequence[str], xs: Sequence[float], confs: Sequence[float], glyph_xs: Sequence[float],
                     spacing: float, min_steps: int = 4, x_tol_sp: float = 1.0) -> Tuple[List[str], List[float], List[float], int]:
    """Drop notes read from a tempo mark's glyph above the staff; returns tokens, xs, confidences, count."""
    heads = [g + 0.6 * spacing for g in glyph_xs]
    clef = None
    out_t, out_x, out_c, dropped = [], [], [], 0
    for i, tok in enumerate(tokens):
        if tok.startswith("clef-"):
            clef = tok[5:]
        x = xs[i] if i < len(xs) else None
        if tok.startswith("note-") and x is not None and clef in _CLEF_TOP_STEP and heads:
            m = _PITCH_RE.match(tok[5:].split("_", 1)[0])
            if m:
                step = int(m.group(2)) * 7 + "CDEFGAB".index(m.group(1))
                if step - _CLEF_TOP_STEP[clef] >= min_steps and min(abs(x - h) for h in heads) <= x_tol_sp * spacing:
                    dropped += 1
                    continue
        out_t.append(tok)
        if x is not None:
            out_x.append(x)
        if i < len(confs):
            out_c.append(confs[i])
    return out_t, out_x, out_c, dropped


def chord_snap_on() -> bool:
    return os.environ.get("OMR_CHORD_SNAP", "0") == "1"


def _aligned_after_snap(old_tokens: Sequence[str], old_x: Sequence[int], old_conf: Sequence[float],
                        new_tokens: Sequence[str]) -> Tuple[List[int], List[float]]:
    """The snap keeps the non-chord tokens in order: they keep their x, a chord tone takes its main note's."""
    keep = [(x, c) for tok, x, c in zip(old_tokens, old_x, old_conf) if not tok.startswith("chord-")]
    xs: List[int] = []
    cs: List[float] = []
    k = 0
    last = (old_x[0] if old_x else 0, 1.0)
    for tok in new_tokens:
        if tok.startswith("chord-"):
            xs.append(last[0]); cs.append(last[1])
            continue
        last = keep[k] if k < len(keep) else last
        k += 1
        xs.append(last[0]); cs.append(last[1])
    return xs, cs


def draw_overlay(page: PageResult) -> np.ndarray:
    vis = cv2.cvtColor(page.image, cv2.COLOR_GRAY2BGR)
    colors = [(0, 160, 255), (60, 200, 60), (255, 120, 0), (200, 0, 200), (0, 200, 200)]
    for i, s in enumerate(page.staves):
        c = colors[s.system % len(colors)]
        x0, y0, x1, y1 = s.crop_box
        cv2.rectangle(vis, (x0, y0), (x1, y1), c, 2)
        for y in s.lines:
            cv2.line(vis, (s.x0, y), (s.x1, y), (0, 0, 255), 1)
        cv2.putText(vis, f"S{s.system}.{s.index_in_system} ({len(s.tokens)} tok)", (x0 + 4, max(12, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1, cv2.LINE_AA)
        # confidences are the recognizer's, one per token it read: inserted markings have an x but none
        read = [(tok, x) for tok, x in zip(s.tokens, s.x_positions) if not tok.startswith(MARKING_KINDS)]
        for (tok, x), conf in zip(read, s.confidences):
            col = (60, 200, 60) if conf >= 0.8 else ((0, 165, 255) if conf >= 0.5 else (0, 0, 255))
            cv2.line(vis, (x, y1 - 6), (x, y1 - 1), col, 2)
            if conf < 0.5:
                cv2.putText(vis, tok.split("-")[0][:8], (x - 10, min(vis.shape[0] - 2, y1 + 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1, cv2.LINE_AA)
    return vis


def main(argv=None):
    import argparse
    from omr import DEFAULT_CKPT
    from omr.music.midi import Part, Score, write_midi
    from omr.music.semantic import parse_sequence

    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--out", default="output/page.mid")
    ap.add_argument("--overlay", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--tempo", type=int, default=100)
    ap.add_argument("--no-deskew", action="store_true")
    ap.add_argument("--beam", type=int, default=0)
    args = ap.parse_args(argv)
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    pipe = PagePipeline(StaffRecognizer(args.ckpt), beam=args.beam)
    page = pipe.run(img, deskew=not args.no_deskew)
    print(f"skew={page.angle:.2f} deg, staves={len(page.staves)}, systems={page.n_systems}, parts={len(page.parts)}")
    for i, s in enumerate(page.staves):
        print(f"  staff {i} (system {s.system}, part {s.index_in_system}): {' '.join(s.tokens)}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    score = Score(parts=[Part(name=f"Part {i+1}", events=parse_sequence(t)) for i, t in enumerate(page.part_tokens)], tempo=args.tempo)
    write_midi(score, args.out)
    print("wrote", args.out)
    if args.overlay:
        cv2.imwrite(args.overlay, draw_overlay(page))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(page.to_json(), f, indent=1)


if __name__ == "__main__":
    main()
