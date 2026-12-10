"""A bar that fails the length check (:mod:`omr.music.bar_check`) is repaired by the cheapest explanation."""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .bar_check import Bar, check_bars, summary
from .semantic import parse_duration, parse_token

TAU = 5.0              # largest loss of log-probability a value repair may cost
MAX_CHANGES = 3
P_FLOOR = 1e-4


def _value(name: str) -> Optional[Fraction]:
    return parse_duration(name)[0]


def _retime(tok: str, name: str) -> Optional[str]:
    if tok.endswith("~"):
        return None
    fermata = tok.endswith("_fermata")
    body = tok[:-len("_fermata")] if fermata else tok
    suffix = "_fermata" if fermata else ""
    if body.startswith("note-"):
        if "_" not in body:
            return None
        head, _ = body.split("_", 1)
        return f"{head}_{name}{suffix}"
    if body.startswith("rest-"):
        return f"rest-{name}{suffix}"
    return None


def _written(tok: str) -> Optional[str]:
    body = tok.rstrip("~").replace("_fermata", "")
    if body.startswith("note-"):
        return body.split("_", 1)[1] if "_" in body else None
    if body.startswith("rest-"):
        return body[5:]
    return None


def _split_points(tokens: Sequence[str], bar: Bar) -> Optional[List[int]]:
    if not bar.expected or bar.length % bar.expected != 0 or bar.length < 2 * bar.expected:
        return None
    pos, out = Fraction(0), []
    for i, r in zip(bar.timed, bar.ratios):
        pos += parse_token(tokens[i]).duration * r
        if pos % bar.expected == 0 and pos < bar.length:
            out.append(i)
    return out if len(out) == bar.length / bar.expected - 1 else None


def _triplets(tokens: Sequence[str], bar: Bar) -> Optional[List[int]]:
    ev = [(parse_token(tokens[i]), r) for i, r in zip(bar.timed, bar.ratios)]
    n = len(ev)
    best: Dict[Tuple[int, Fraction], Tuple[int, Tuple[int, ...]]] = {(0, Fraction(0)): (0, ())}
    for k in range(n):
        for (kk, pos), (g, groups) in sorted([x for x in best.items() if x[0][0] == k], key=lambda x: x[0][1]):
            e, r = ev[k]
            if e.duration is None:
                continue
            nxt = (k + 1, pos + e.duration * r)
            if nxt[1] <= bar.expected and (nxt not in best or best[nxt][0] > g):
                best[nxt] = (g, groups)
            if k + 3 <= n and r == 1:
                three = ev[k:k + 3]
                v = e.duration
                if (all(x.duration == v and x.dots == 0 and rr == 1 and x.kind in ("note", "rest") for x, rr in three)
                        and e.dots == 0 and (pos % (2 * v)) == 0):
                    nxt3 = (k + 3, pos + 2 * v)
                    if nxt3[1] <= bar.expected and (nxt3 not in best or best[nxt3][0] > g + 1):
                        best[nxt3] = (g + 1, groups + (k,))
    end = best.get((n, bar.expected))
    return list(end[1]) if end and end[0] > 0 else None


def _values(tokens: Sequence[str], bar: Bar, post: Callable[[int], Optional[Dict[str, float]]], tau: float,
            max_changes: int) -> Optional[Tuple[float, Dict[int, str]]]:
    opts = []
    for i, r in zip(bar.timed, bar.ratios):
        tok = tokens[i]
        e = parse_token(tok)
        cur = _written(tok)
        o = [(e.duration * r, 0.0, None)]
        dist = post(i) if post else None
        if dist and cur is not None and e.kind in ("note", "rest"):
            p_cur = max(dist.get(cur, 0.0), P_FLOOR)
            for name, p in dist.items():
                if name == cur or p < P_FLOOR:
                    continue
                v = _value(name)
                new = _retime(tok, name)
                if v is None or new is None:
                    continue
                o.append((v * r, math.log(p_cur) - math.log(p), new))
        opts.append((i, o))
    states: Dict[Fraction, Tuple[float, int, Tuple]] = {Fraction(0): (0.0, 0, ())}
    for i, o in opts:
        nxt: Dict[Fraction, Tuple[float, int, Tuple]] = {}
        for pos, (c, nch, edits) in states.items():
            for d, dc, new in o:
                p2 = pos + d
                if p2 > bar.expected:
                    continue
                c2, n2 = c + dc, nch + (new is not None)
                if c2 > tau or n2 > max_changes:
                    continue
                if p2 not in nxt or nxt[p2][0] > c2:
                    nxt[p2] = (c2, n2, edits + (((i, new),) if new else ()))
        states = nxt
        if not states:
            return None
    end = states.get(bar.expected)
    if end is None or not end[2]:
        return None
    return end[0], dict(end[2])


def vet_time_signatures(tokens: Sequence[str], metre: Optional[Tuple[int, int]] = None,
                        horizon: int = 8) -> Tuple[List[int], List[Dict]]:
    """Token indices of the time signatures the bars contradict, with a report."""
    from .bar_check import SECTION_BARLINES, split_bars
    from .semantic import measure_length
    drop, report = [], []
    cur = measure_length(*metre) if metre else None
    seen_timed = False
    open_bar = False
    last_bar = None
    for i, tok in enumerate(tokens):
        ev = parse_token(tok)
        if ev.kind in ("note", "rest", "multirest"):
            seen_timed = True
            open_bar = True
        elif ev.kind == "barline":
            last_bar = tok
            open_bar = False
        elif ev.kind == "time" and ev.time_num and ev.time_den:
            new = measure_length(ev.time_num, ev.time_den)
            if cur is None or new == cur:
                cur = new
                continue
            nxt = next((j for j in range(i + 1, len(tokens)) if tokens[j].startswith("timeSignature-")), len(tokens))
            seg = [b for b in split_bars(tokens[i + 1:nxt]) if b.timed and b.length > 0][:horizon]
            fill_new = sum(1 for b in seg if b.length == new)
            fill_old = sum(1 for b in seg if b.length == cur)
            section = (not seen_timed) or last_bar in SECTION_BARLINES or open_bar
            keep = fill_new > fill_old or (fill_new == fill_old and section)
            report.append({"token": i, "time": tok, "fills_new": fill_new, "fills_old": fill_old, "kept": keep})
            if keep:
                cur = new
            else:
                drop.append(i)
    return drop, report


TRIPLET_COST = 1.0     # cost of one inferred triplet group, in nats
DEFAULT_STEPS = ("metre", "joint")
VALUE_MARGIN = 2.0     # a value change must win by this many nats


def _joint(tokens: Sequence[str], bar: Bar, post: Optional[Callable[[int], Optional[Dict[str, float]]]], tau: float,
           max_changes: int, c_t: float, margin: float = 0.0) -> Optional[Tuple[float, Dict[int, str], List[int]]]:
    best = _joint_solve(tokens, bar, post, tau, max_changes, c_t, None)
    if best is None or margin <= 0 or not best[1]:
        return best
    for i in best[1]:
        alt = _joint_solve(tokens, bar, post, tau, max_changes, c_t, set(bar.timed) - {i})
        if alt is not None and alt[0] <= best[0] + margin:
            return _joint_solve(tokens, bar, post, tau, max_changes, c_t, {-1})
    return best


def _joint_solve(tokens, bar, post, tau, max_changes, c_t, allowed):
    ev = [(parse_token(tokens[i]), r, i) for i, r in zip(bar.timed, bar.ratios)]
    n = len(ev)
    opts = []
    for e, r, i in ev:
        o = [(e.duration * r if e.duration is not None else None, 0.0, None)]
        dist = post(i) if post else None
        cur = _written(tokens[i])
        if dist and cur is not None and e.kind in ("note", "rest") and e.duration is not None and (allowed is None or i in allowed):
            p_cur = max(dist.get(cur, 0.0), P_FLOOR)
            for name, p in dist.items():
                if name == cur or p < P_FLOOR:
                    continue
                v, new = _value(name), _retime(tokens[i], name)
                if v is not None and new is not None:
                    o.append((v * r, math.log(p_cur) - math.log(p), new))
        opts.append(o)
    best: Dict[Tuple[int, Fraction], Tuple[float, float, int, Tuple, Tuple]] = {(0, Fraction(0)): (0.0, 0.0, 0, (), ())}
    for k in range(n):
        for (kk, pos), (tc, vc, nch, edits, groups) in [x for x in best.items() if x[0][0] == k]:
            for d, dc, new in opts[k]:
                if d is None:
                    continue
                p2 = pos + d
                if p2 > bar.expected or vc + dc > tau or nch + (new is not None) > max_changes:
                    continue
                key = (k + 1, p2)
                cand = (tc + dc, vc + dc, nch + (new is not None), edits + (((ev[k][2], new),) if new else ()), groups)
                if key not in best or best[key][0] > cand[0]:
                    best[key] = cand
            e, r, _ = ev[k]
            if k + 3 <= n and r == 1 and e.duration is not None and e.dots == 0 and pos % (2 * e.duration) == 0:
                three = ev[k:k + 3]
                if all(x.duration == e.duration and x.dots == 0 and rr == 1 and x.kind in ("note", "rest") for x, rr, _ in three):
                    p2 = pos + 2 * e.duration
                    key = (k + 3, p2)
                    if p2 <= bar.expected:
                        cand = (tc + c_t, vc, nch, edits, groups + (k,))
                        if key not in best or best[key][0] > cand[0]:
                            best[key] = cand
    end = best.get((n, bar.expected))
    if end is None or (not end[3] and not end[4]):
        return None
    return end[0], dict(end[3]), list(end[4])


def repair_bars(tokens: Sequence[str], posterior: Optional[Callable[[int], Optional[Dict[str, float]]]] = None,
                metre: Optional[Tuple[int, int]] = None, tau: float = TAU, max_changes: int = MAX_CHANGES,
                steps: Sequence[str] = DEFAULT_STEPS,
                triplet_cost: float = TRIPLET_COST, value_margin: float = VALUE_MARGIN) -> Tuple[List[str], List[Optional[int]], Dict]:
    """Repair the part's failing bars; returns (new tokens, source index of each or None if inserted, report)."""
    tokens = list(tokens)
    before = summary(check_bars(tokens, metre))
    drop = set()
    metre_report: List[Dict] = []
    if "metre" in steps:
        bad, metre_report = vet_time_signatures(tokens, metre)
        drop.update(bad)
    vetted = [t if i not in drop else "tie" for i, t in enumerate(tokens)]  # "tie": a token that takes no time
    bars = check_bars(vetted, metre)
    replace: Dict[int, str] = {}
    after: Dict[int, List[str]] = {}
    before_tok: Dict[int, List[str]] = {}
    actions = []
    k = 0
    while k < len(bars):
        b = bars[k]
        if not b.fails:
            k += 1
            continue
        act = None
        pts = _split_points(tokens, b) if ("split" in steps and b.status == "long") else None
        if pts:
            for i in pts:
                after.setdefault(i, []).append("barline")
            act = {"bar": b.index, "action": "split", "at": pts}
        if act is None and "merge" in steps:
            if b.status == "short" and k + 1 < len(bars) and bars[k + 1].expected == b.expected \
                    and b.end < len(tokens) and tokens[b.end] == "barline" \
                    and bars[k + 1].status in ("short", "closing") and b.length + bars[k + 1].length == b.expected:
                drop.add(b.end)
                act = {"bar": b.index, "action": "merge", "with": bars[k + 1].index}
                actions.append(act)
                k += 2
                continue
        if act is None and "joint" in steps:
            res = _joint(tokens, b, posterior, tau, max_changes, triplet_cost, value_margin)
            if res:
                cost, edits, groups = res
                replace.update(edits)
                for g in groups:
                    before_tok.setdefault(b.timed[g], []).append("tuplet-start-3")
                    after.setdefault(b.timed[g + 2], []).append("tuplet-end")
                act = {"bar": b.index, "action": "joint", "cost": round(cost, 3), "groups": len(groups),
                       "changes": [[tokens[i], t] for i, t in sorted(edits.items())]}
        if act is None and "tuplets" in steps and b.status == "long":
            groups = _triplets(tokens, b)
            if groups:
                for g in groups:
                    before_tok.setdefault(b.timed[g], []).append("tuplet-start-3")
                    after.setdefault(b.timed[g + 2], []).append("tuplet-end")
                act = {"bar": b.index, "action": "triplets", "groups": len(groups)}
        if act is None and "values" in steps and posterior is not None:
            res = _values(tokens, b, posterior, tau, max_changes)
            if res:
                cost, edits = res
                replace.update(edits)
                act = {"bar": b.index, "action": "values", "cost": round(cost, 3),
                       "changes": [[tokens[i], t] for i, t in sorted(edits.items())]}
        if act is None:
            act = {"bar": b.index, "action": "none", "status": b.status, "length": str(b.length), "expected": str(b.expected)}
        actions.append(act)
        k += 1
    out: List[str] = []
    src: List[Optional[int]] = []
    for i, t in enumerate(tokens):
        for x in before_tok.get(i, []):
            out.append(x); src.append(None)
        if i not in drop:
            out.append(replace.get(i, t)); src.append(i)
        for x in after.get(i, []):
            out.append(x); src.append(None)
    report = {"before": before, "after": summary(check_bars(out, metre)), "actions": actions, "time_signatures": metre_report,
              "edits": {"replace": replace, "before": before_tok, "after": after, "drop": sorted(drop)},
              "counts": dict({a: sum(1 for x in actions if x["action"] == a) for a in ("split", "merge", "triplets", "values", "joint", "none")},
                             time_signatures_dropped=len([x for x in metre_report if not x["kept"]]))}
    return out, src, report


def bar_repair_on(part_sheet: bool = False) -> bool:
    import os
    v = os.environ.get("OMR_BAR_REPAIR", "")
    if v in ("0", "1"):
        return v == "1"
    return part_sheet


def posteriors_by_token(tokens: Sequence[str], x_positions: Sequence[int], value_posteriors: Sequence) -> List[Optional[Dict]]:
    by_x: Dict[int, List[Dict]] = {}
    for x, vp in value_posteriors or []:
        by_x.setdefault(int(x), []).append(vp)
    used: Dict[int, int] = {}
    out: List[Optional[Dict]] = []
    for t, tok in enumerate(tokens):
        vp = None
        if tok.startswith(("note-", "rest-")) and t < len(x_positions):
            x = int(x_positions[t])
            k = used.get(x, 0)
            if k < len(by_x.get(x, [])):
                vp = by_x[x][k]
                used[x] = k + 1
        out.append(vp)
    return out


def repair_part(staff_tokens: Sequence[Sequence[str]], staff_posteriors: Optional[Sequence[Sequence[Optional[Dict]]]] = None,
                metre: Optional[Tuple[int, int]] = None, **kw) -> Tuple[List[List[Tuple[str, Optional[int]]]], Dict]:
    """Repair one part read as several staves; returns per staff (token, source index or None), and the report."""
    flat: List[str] = []
    orig: List[Tuple[int, int]] = []
    for k, toks in enumerate(staff_tokens):
        for t, tok in enumerate(toks):
            flat.append(tok)
            orig.append((k, t))

    def post(i):
        if not staff_posteriors:
            return None
        k, t = orig[i]
        return staff_posteriors[k][t] if t < len(staff_posteriors[k]) else None

    new, src, rep = repair_bars(flat, post, metre, **kw)
    out: List[List[Tuple[str, Optional[int]]]] = [[] for _ in staff_tokens]
    last_k = 0
    pending: List[str] = []
    for tok, i in zip(new, src):
        if i is None:
            if tok.startswith("tuplet-start"):
                pending.append(tok)
            else:
                out[last_k].append((tok, None))
            continue
        k, t = orig[i]
        for p in pending:
            out[k].append((p, None))
        pending = []
        out[k].append((tok, t))
        last_k = k
    for p in pending:
        out[last_k].append((p, None))
    return out, rep


def metre_at_end(tokens: Sequence[str], metre: Optional[Tuple[int, int]] = None) -> Optional[Tuple[int, int]]:
    for tok in tokens:
        if tok.startswith("timeSignature-"):
            ev = parse_token(tok)
            if ev.time_num and ev.time_den:
                metre = (ev.time_num, ev.time_den)
    return metre
