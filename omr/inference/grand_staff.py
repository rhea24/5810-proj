"""The two staves of a grand staff read together: shared barlines, values checked against each other."""
import os
from typing import Dict, List

import numpy as np


def grand_staff_on() -> bool:
    return os.environ.get("OMR_GRAND_STAFF", "0") == "1"


def _bar_xs(staff) -> List[int]:
    return [x for t, x in zip(staff.tokens, staff.x_positions) if t.startswith("barline")]


def _stroke_through(binary: np.ndarray, staff, x: int) -> bool:
    sp = float(staff.spacing)
    y0, y1 = int(staff.lines[0]), int(staff.lines[-1]) + 1
    best = 0.0
    for xx in range(int(max(0, x - 0.4 * sp)), int(min(binary.shape[1], x + 0.4 * sp + 1))):
        best = max(best, float((binary[y0:y1, xx] > 0).mean()))
    return best >= 0.9


def _clef_at(tokens, k: int) -> str:
    clef = "G2"
    for t in tokens[:k]:
        if t.startswith("clef-"):
            clef = t[5:]
    return clef


def sync_grand_barlines(page) -> List[Dict]:
    from omr.inference.accidentals import _PITCH, locate_head
    report = []
    for a, b in getattr(page, "braces", []) or []:
        for src, dst in ((a, b), (b, a)):
            S, D = page.staves[src], page.staves[dst]
            sp = float(D.spacing)
            for k, (tok, x) in enumerate(zip(S.tokens, S.x_positions)):
                if not tok.startswith("barline"):
                    continue
                if any(abs(x - y) <= 1.5 * sp for y in _bar_xs(D)):
                    continue
                if not D.x_positions or x <= min(D.x_positions) or x >= max(D.x_positions) + 1.5 * sp:
                    continue
                if not _stroke_through(page.binary, D, x):
                    continue
                at = next((i for i, xx in enumerate(D.x_positions) if xx > x), len(D.tokens))
                D.tokens.insert(at, tok)
                D.x_positions.insert(at, int(x))
                if D.confidences and len(D.confidences) >= at:
                    D.confidences.insert(at, 1.0)
                rec = {"staff": dst, "x": int(x), "token": tok, "dropped": None}
                # a phantom note read in the barline's place
                for j in range(at + 1, min(at + 3, len(D.tokens))):
                    t2 = D.tokens[j]
                    if not t2.startswith("note-"):
                        continue
                    if D.x_positions[j] - x > 0.8 * sp:
                        break
                    m = _PITCH.match(t2[5:].split("_", 1)[0])
                    if not m:
                        break
                    head = locate_head(page.binary, D.lines, sp, _clef_at(D.tokens, j), D.x_positions[j], m.group(1),
                                       m.group(3), reach=(0.8, 0.8))
                    if head is None:
                        rec["dropped"] = [t2, int(D.x_positions[j])]
                        del D.tokens[j]
                        del D.x_positions[j]
                        if D.confidences and len(D.confidences) > j:
                            del D.confidences[j]
                    break
                report.append(rec)
    return report


def _metre_len(tokens, k: int, m=None):
    from fractions import Fraction
    for t in tokens[:k]:
        if t.startswith("timeSignature-"):
            v = t.split("-", 1)[1]
            if v in ("C", "C/"):
                m = Fraction(4) if v == "C" else Fraction(2)
            elif "/" in v:
                a, b = v.split("/")
                try:
                    m = Fraction(int(a) * 4, int(b))
                except ValueError:
                    pass
    return m


def _bars(staff):
    out, cur, left = [], [], -1
    for i, (t, x) in enumerate(zip(staff.tokens, staff.x_positions)):
        if t.startswith("barline"):
            out.append((left, x, cur))
            cur, left = [], x
        else:
            cur.append(i)
    if cur:
        out.append((left, 10 ** 9, cur))
    return out


def _timed(tokens, idxs):
    from omr.music.semantic import parse_token
    out = []
    for i in idxs:
        t = tokens[i]
        if t.startswith("tuplet"):
            return None
        if t.startswith(("note-", "rest-")):
            e = parse_token(t)
            if e.duration is None:
                return None
            out.append((i, e.duration))
    return out


def _onsets(timed, change=None):
    from fractions import Fraction
    pos, out = Fraction(0), {}
    for i, d in timed:
        if change and change[0] == i:
            d = change[1]
        out[i] = pos
        pos += d
    return out, pos


def align_grand_values(page, metre_hint=None) -> List[Dict]:
    """``metre_hint[part]``: the time signature (num, den) in force at the page's top."""
    from fractions import Fraction
    from omr.music.bar_repair import P_FLOOR, _retime, _value, posteriors_by_token
    report = []
    metre_hint = metre_hint or {}
    start_metre: Dict[int, object] = {}
    for pi, part in enumerate(getattr(page, "parts", []) or []):
        h = metre_hint.get(pi)
        m = Fraction(4 * h[0], h[1]) if h else None
        for si in part:
            start_metre[si] = m
            m = _metre_len(page.staves[si].tokens, len(page.staves[si].tokens), m)
    for a, b in getattr(page, "braces", []) or []:
        for src, dst in ((a, b), (b, a)):
            S, P = page.staves[dst], page.staves[src]       # S is checked against its partner P
            sp = float(S.spacing)
            post = posteriors_by_token(S.tokens, S.x_positions, S.value_posteriors)
            pbars = _bars(P)
            for xl, xr, idxs in _bars(S):
                metre = _metre_len(S.tokens, idxs[0] if idxs else 0, start_metre.get(dst))
                if metre is None:
                    continue
                pb = [pbr for pbr in pbars if abs(pbr[0] - xl) <= 1.5 * sp and abs(pbr[1] - xr) <= 1.5 * sp]
                if len(pb) != 1:
                    continue
                st, pt = _timed(S.tokens, idxs), _timed(P.tokens, pb[0][2])
                if not st or not pt:
                    continue
                s_on, s_len = _onsets(st)
                p_on, p_len = _onsets(pt)
                if s_len == metre or p_len != metre:
                    continue
                anchors = [(P.x_positions[i], p_on[i]) for i, _ in pt]

                def score(onsets):
                    agree = disagree = 0
                    for i, _ in st:
                        near = [o for x, o in anchors if abs(x - S.x_positions[i]) <= 0.6 * sp]
                        if not near:
                            continue
                        if onsets[i] in near:
                            agree += 1
                        else:
                            disagree += 1
                    return agree, disagree

                cands = []
                for i, d in st:
                    dist = post[i] or {}
                    for name, p in dist.items():
                        v = _value(name)
                        new = _retime(S.tokens[i], name)
                        if v is None or new is None or v == d or p < P_FLOOR:
                            continue
                        on, ln = _onsets(st, (i, v))
                        if ln != metre:
                            continue
                        ag, dis = score(on)
                        cands.append((ag, dis, i, new, round(float(p), 4)))
                good = [c for c in cands if c[0] >= 2 and c[1] == 0]
                if not good:
                    report.append({"staff": dst, "bar_x": [xl, xr], "fixed": None, "candidates": len(cands)})
                    continue
                good.sort(key=lambda c: -c[0])
                if len(good) > 1 and good[1][0] == good[0][0]:
                    report.append({"staff": dst, "bar_x": [xl, xr], "fixed": None, "tied": [c[3] for c in good[:2]]})
                    continue
                ag, _, i, new, p = good[0]
                report.append({"staff": dst, "bar_x": [xl, xr], "fixed": [S.tokens[i], new], "p": p, "agree": ag})
                S.tokens[i] = new
    return report
