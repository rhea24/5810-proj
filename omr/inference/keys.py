"""A part's key signature read consistently from system to system."""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence, Tuple

from omr.inference.accidentals import _SIGN, _split, key_alter, key_fifths

NAMES = {0: "CM", 1: "GM", 2: "DM", 3: "AM", 4: "EM", 5: "BM", 6: "F#M", 7: "C#M",
         -1: "FM", -2: "BbM", -3: "EbM", -4: "AbM", -5: "DbM", -6: "GbM", -7: "CbM"}


def key_smooth_on() -> bool:
    return os.environ.get("OMR_KEY_SMOOTH", "0") == "1"


def staff_key(tokens: Sequence[str]) -> Optional[int]:
    for t in tokens:
        if t.startswith("keySignature-"):
            return key_fifths(t)
        if t.startswith(("note-", "rest-", "multirest-", "gracenote-", "barline")):
            return None
    return None


def smooth_keys(keys: Sequence[Optional[int]]) -> List[Optional[int]]:
    out = list(keys)
    for _ in range(4):
        idx = [i for i, k in enumerate(out) if k is not None]
        runs = []
        for i in idx:
            if runs and runs[-1][0] == out[i]:
                runs[-1][1].append(i)
            else:
                runs.append((out[i], [i]))
        changed = False
        for r, (k, members) in enumerate(runs):
            if len(members) != 1 or len(runs) == 1:
                continue
            prev = runs[r - 1] if r > 0 else None
            nxt = runs[r + 1] if r + 1 < len(runs) else None
            cands = [c for c in (prev, nxt) if c is not None]
            best = max(cands, key=lambda c: (len(c[1]), c is prev))
            if len(best[1]) >= 2 or (prev is not None and nxt is not None and prev[0] == nxt[0]):
                out[members[0]] = best[0]
                changed = True
        if not changed:
            break
    last = next((k for k in out if k is not None), None)
    for i, k in enumerate(out):
        if k is None:
            out[i] = last
        else:
            last = k
    return out


def respell(tokens: Sequence[str], old: Optional[int], new: Optional[int]) -> Tuple[List[str], int]:
    """The staff's tokens with key ``old`` replaced by ``new`` and the number of heads changed."""
    if new is None or old == new:
        return list(tokens), 0
    old_f = old or 0
    out: List[str] = []
    changed = 0
    altered: Dict[Tuple[str, str], int] = {}
    key_done = False
    for t in tokens:
        if t.startswith("keySignature-") and not key_done:
            key_done = True
            if new != 0:
                out.append(f"keySignature-{NAMES[new]}")
            continue
        if not key_done and t.startswith(("note-", "rest-", "multirest-", "gracenote-", "barline", "timeSignature-")):
            key_done = True
            if new != 0:
                out.append(f"keySignature-{NAMES[new]}")
        if t.startswith("barline"):
            altered = {}
        p = _split(t)
        if p is not None:
            kind, letter, octave, alter, rest = p
            if (letter, octave) in altered:
                pass
            elif alter == key_alter(old_f, letter):
                na = key_alter(new, letter)
                if na != alter:
                    t = f"{kind}{letter}{_SIGN[na]}{octave}{rest}"
                    changed += 1
            else:
                altered[(letter, octave)] = alter     # a printed accidental: this line or space is the reader's own
        out.append(t)
    return out, changed


# OMR_KEY_VOTE=1: a real key change is printed in every part of a system at once, so the staves vote on it

def key_vote_on() -> bool:
    return os.environ.get("OMR_KEY_VOTE", "0") == "1"


def end_key(tokens: Sequence[str], opening: int) -> int:
    seen_music = False
    k = opening
    for t in tokens:
        if t.startswith(("note-", "rest-", "multirest-", "gracenote-", "barline")):
            seen_music = True
        elif t.startswith("keySignature-") and seen_music:
            k = key_fifths(t)
    return k


def agree_keys(opening: Sequence[Sequence[int]], ends: Sequence[Sequence[Optional[int]]],
               two_staff_prior: bool = False) -> List[List[int]]:
    """``opening[s][p]``, ``ends[s][p]``: the keys of part p's staff in system s; returns the keys to use."""
    S, P = len(opening), len(opening[0])
    used = [list(row) for row in opening]
    if S < 2 or P < 2:
        return used

    def majority(values, of):
        best = max(set(values), key=values.count)
        return best if values.count(best) * 2 > of else None

    home = [majority([opening[s][p] for s in range(S)], S) for p in range(P)]
    d0 = [None if home[p] is None else opening[0][p] - home[p] for p in range(P)]
    moved = majority([d for d in d0 if d is not None] or [0], P)
    if not (moved is not None and moved != 0):
        for p in range(P):
            if d0[p]:
                used[0][p] = home[p]
    for s in range(1, S):
        expect = [ends[s - 1][p] if ends[s - 1][p] is not None else used[s - 1][p] for p in range(P)]
        delta = [opening[s][p] - expect[p] for p in range(P)]
        d = majority(delta, P)
        if d is not None:
            used[s] = [expect[p] + d for p in range(P)]
        elif P >= 3 or two_staff_prior:
            used[s] = list(expect)
        used[s] = [k if -7 <= k <= 7 else opening[s][p] for p, k in enumerate(used[s])]
    return used


def vote_page_keys(staves, two_staff_prior: bool = False) -> Dict:
    """Apply ``agree_keys`` to a page whose systems all hold the same number of staves; returns a report."""
    systems: Dict[int, List] = {}
    for st in staves:
        systems.setdefault(st.system, []).append(st)
    rows = [sorted(systems[k], key=lambda st: st.index_in_system) for k in sorted(systems)]
    report = {"systems": len(rows), "changed": [], "respelled": 0}
    if len(rows) < 2 or len({len(r) for r in rows}) != 1 or len(rows[0]) < 2:
        return report
    opening = [[staff_key(st.tokens) or 0 for st in r] for r in rows]
    ends = []
    for r, ks in zip(rows, opening):
        ends.append([(lambda e, k: e if e != k else None)(end_key(st.tokens, k), k) for st, k in zip(r, ks)])
    used = agree_keys(opening, ends, two_staff_prior=two_staff_prior)
    for si, r in enumerate(rows):
        for pi, st in enumerate(r):
            k_old, k_new = opening[si][pi], used[si][pi]
            if k_new == k_old or len(st.x_positions) < len(st.tokens):
                continue
            new_tokens, c = respell(st.tokens, k_old, k_new)
            xs, cs = list(st.x_positions), list(st.confidences)
            if len(new_tokens) != len(st.tokens):            # at most one key signature token added or dropped
                j = next((q for q, (a, b) in enumerate(zip(st.tokens, new_tokens)) if a != b), min(len(st.tokens), len(new_tokens)))
                if len(new_tokens) > len(st.tokens):
                    xs.insert(j, xs[j] if j < len(xs) else (xs[-1] if xs else 0))
                    cs.insert(j, 1.0)
                else:
                    xs.pop(j)
                    if j < len(cs):
                        cs.pop(j)
            st.tokens, st.x_positions, st.confidences = new_tokens, xs, cs
            report["changed"].append({"system": si, "part": pi, "read": k_old, "used": k_new, "heads": c})
            report["respelled"] += c
    return report
