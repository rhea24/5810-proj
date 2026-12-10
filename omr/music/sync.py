"""Measure synchronisation across the parts of a score."""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .semantic import DURATIONS, Event, measure_length, parse_token

STATE_KINDS = ("clef", "key", "time")
TIMED = ("note", "rest")
SCALE_MAX_DEVIATION = Fraction(1, 4)
# scaling moves every later onset in the bar
SCALE_REPAIRS = False

_REST_VALUES: List[Tuple[Fraction, str]] = sorted(
    [(Fraction(v), k) for k, v in DURATIONS.items() if k not in ("quadruple_whole", "double_whole", "two_hundred_fifty_sixth")],
    reverse=True)


@dataclass
class Measure:
    events: List[Event] = field(default_factory=list)
    barline: Optional[Event] = None                     # closing barline (None = end of part)
    time_num: int = 4
    time_den: int = 4

    def duration(self) -> Fraction:
        if sync_tuplets():
            return sum((e.duration * r for e, r in zip(self.events, _ratios(self.events))
                        if e.kind in TIMED and e.duration is not None), Fraction(0))
        return sum((e.duration for e in self.events if e.kind in TIMED and e.duration is not None), Fraction(0))

    def nominal(self) -> Fraction:
        return measure_length(self.time_num, self.time_den)


def sync_tuplets() -> bool:
    """OMR_SYNC_TUPLETS=1: tuplet notes count at the tuplet's ratio, as the timeline plays them."""
    return os.environ.get("OMR_SYNC_TUPLETS", "0") == "1"


def _ratios(events: Sequence[Event]) -> List[Fraction]:
    """Tuplet ratio per event (1 outside a tuplet), counted as ``midi.render_part`` does."""
    from .midi import TUPLET_RATIOS
    out, ratio, left = [], Fraction(1), 0
    for ev in events:
        r = Fraction(1)
        if ev.kind == "tuplet":
            if ev.value == "start":
                ratio, left = TUPLET_RATIOS.get(ev.count or 3, Fraction(2, 3)), ev.count or 3
            else:
                ratio, left = Fraction(1), 0
        elif ev.kind in TIMED and ev.duration is not None:
            r = ratio
            if left:
                left -= 1
                if left == 0:
                    ratio = Fraction(1)
        out.append(r)
    return out


def _open_tuplet(events: Sequence[Event]) -> bool:
    left = 0
    for ev in events:
        if ev.kind == "tuplet":
            left = (ev.count or 3) if ev.value == "start" else 0
        elif ev.kind in TIMED and ev.duration is not None and left:
            left -= 1
    return left > 0


def split_measures(events: Sequence[Event]) -> List[Measure]:
    measures: List[Measure] = []
    cur = Measure()
    time_num, time_den = 4, 4
    for ev in events:
        if ev.kind == "time" and ev.time_num and ev.time_den:
            time_num, time_den = ev.time_num, ev.time_den
            cur.time_num, cur.time_den = time_num, time_den
            cur.events.append(ev)
        elif ev.kind == "barline":
            cur.barline = ev
            cur.time_num, cur.time_den = time_num, time_den
            measures.append(cur)
            cur = Measure(time_num=time_num, time_den=time_den)
        elif ev.kind == "multirest":
            n = max(1, ev.count or 1)
            for k in range(n):
                m = Measure(time_num=time_num, time_den=time_den)
                m.events = list(cur.events) if k == 0 else []
                m.events.append(_rest_event(measure_length(time_num, time_den)))
                m.barline = parse_token("barline")
                measures.append(m)
            cur = Measure(time_num=time_num, time_den=time_den)
        else:
            cur.time_num, cur.time_den = time_num, time_den
            cur.events.append(ev)
    if cur.events:
        cur.time_num, cur.time_den = time_num, time_den
        measures.append(cur)
    return measures


def _rest_event(d: Fraction) -> Event:
    ev = Event(kind="rest", token=f"rest-{_dur_name(d)}", duration=d)
    return ev


def _dur_name(d: Fraction) -> str:
    for v, name in _REST_VALUES:
        if v == d:
            return name
    for v, name in _REST_VALUES:
        if v * Fraction(3, 2) == d:
            return name + "."
    return "quarter"


def rests_for(d: Fraction) -> List[Event]:
    out: List[Event] = []
    remaining = d
    guard = 0
    while remaining > 0 and guard < 64:
        guard += 1
        chosen = None
        for v, name in _REST_VALUES:
            if v * Fraction(3, 2) <= remaining:
                chosen = (v * Fraction(3, 2), name + ".")
                break
            if v <= remaining:
                chosen = (v, name)
                break
        if chosen is None:
            break
        out.append(Event(kind="rest", token=f"rest-{chosen[1]}", duration=chosen[0]))
        remaining -= chosen[0]
    return out


def _split_at(measure: Measure, at: Fraction) -> Tuple[Measure, Measure]:
    a = Measure(time_num=measure.time_num, time_den=measure.time_den)
    b = Measure(time_num=measure.time_num, time_den=measure.time_den, barline=measure.barline)
    a.barline = parse_token("barline")
    t = Fraction(0)
    side = a
    left_tail = None       # (events, index) before the tie of a split note's left half
    rs = _ratios(measure.events) if sync_tuplets() else [Fraction(1)] * len(measure.events)
    for ev, r in zip(measure.events, rs):
        if ev.kind == "chord":
            side.events.append(ev)
            if left_tail is not None:
                evs, k = left_tail
                evs.insert(k, ev)
                left_tail = (evs, k + 1)
            continue
        left_tail = None
        if ev.kind not in TIMED or ev.duration is None:
            (a if t < at else b).events.append(ev)
            continue
        if t + ev.duration * r <= at:
            a.events.append(ev)
            side = a
        elif t >= at:
            b.events.append(ev)
            side = b
        else:
            left = (at - t) / r
            right = ev.duration - left
            if ev.kind == "note":
                a.events.append(replace(ev, duration=left, token=ev.token + "~", fermata=False))
                a.events.append(Event(kind="tie", token="tie"))
                b.events.append(replace(ev, duration=right, token=ev.token + "~"))
                left_tail = (a.events, len(a.events) - 1)
            else:
                a.events.extend(rests_for(left))
                b.events.extend(rests_for(right))
            side = b
        t += ev.duration * r
    return a, b


def _trim(measure: Measure, target: Fraction) -> Measure:
    out = Measure(time_num=measure.time_num, time_den=measure.time_den, barline=measure.barline)
    t = Fraction(0)
    kept_note = False
    tup = sync_tuplets()
    rs = _ratios(measure.events) if tup else [Fraction(1)] * len(measure.events)
    for ev, r in zip(measure.events, rs):
        if ev.kind == "chord":
            if kept_note:
                out.events.append(ev)
            continue
        if ev.kind not in TIMED or ev.duration is None:
            if t < target or ev.kind in STATE_KINDS:
                out.events.append(ev)
            continue
        if t >= target:
            break
        if t + ev.duration * r > target:
            ev = replace(ev, duration=(target - t) / r)
        out.events.append(ev)
        kept_note = ev.kind == "note"
        t += ev.duration * r
    if tup and _open_tuplet(out.events):
        out.events.append(parse_token("tuplet-end"))
    return out


def _pad(measure: Measure, target: Fraction) -> Measure:
    d = measure.duration()
    if d >= target:
        return measure
    out = Measure(events=list(measure.events), barline=measure.barline, time_num=measure.time_num, time_den=measure.time_den)
    if sync_tuplets() and _open_tuplet(out.events):
        out.events.append(parse_token("tuplet-end"))
    out.events.extend(rests_for(target - d))
    return out


def _n_timed(measure: Measure) -> int:
    return sum(1 for e in measure.events if e.kind in TIMED and e.duration is not None)


def _scale(measure: Measure, target: Fraction) -> Measure:
    d = measure.duration()
    if d <= 0 or d == target:
        return measure
    f = target / d
    out = Measure(barline=measure.barline, time_num=measure.time_num, time_den=measure.time_den)
    for ev in measure.events:
        if ev.kind in TIMED and ev.duration is not None:
            ev = replace(ev, duration=ev.duration * f)
        out.events.append(ev)
    return out


def repair_barlines(measures: List[Measure], tol: Fraction = Fraction(1, 8), stats: Optional[Dict] = None) -> List[Measure]:
    """Split double-length measures (missed barline) and merge halves (spurious barline)."""
    out: List[Measure] = []
    if stats is None:
        stats = {}
    stats.setdefault("split", 0); stats.setdefault("merge", 0)
    i = 0
    while i < len(measures):
        m = measures[i]
        nominal = m.nominal()
        d = m.duration()
        if d >= 2 * nominal - tol and nominal > 0:
            rest = m
            while rest.duration() >= 2 * nominal - tol:
                a, rest = _split_at(rest, nominal)
                out.append(a)
                stats["split"] += 1
            out.append(rest)
            i += 1
            continue
        if i + 1 < len(measures) and 0 < d < nominal - tol:
            nxt = measures[i + 1]
            if abs(d + nxt.duration() - nominal) <= tol and nxt.nominal() == nominal:
                merged = Measure(events=m.events + nxt.events, barline=nxt.barline, time_num=m.time_num, time_den=m.time_den)
                out.append(merged)
                stats["merge"] += 1
                i += 2
                continue
        out.append(m)
        i += 1
    return out


def _fit_bar_count(ms: List[Measure], ref: int, stats: Dict) -> List[Measure]:
    ms = list(ms)
    guard = 0
    while len(ms) > ref and len(ms) > 1 and guard < 500:
        guard += 1
        best_i, best_d = 0, None
        for i in range(len(ms) - 1):
            d = ms[i].duration() + ms[i + 1].duration()
            if best_d is None or d < best_d:
                best_i, best_d = i, d
        a, b = ms[best_i], ms[best_i + 1]
        merged = Measure(events=a.events + b.events, barline=b.barline, time_num=a.time_num, time_den=a.time_den)
        ms[best_i:best_i + 2] = [merged]
        stats["merge"] = stats.get("merge", 0) + 1
    while len(ms) < ref and ms and guard < 500:
        guard += 1
        i = max(range(len(ms)), key=lambda k: ms[k].duration())
        m = ms[i]
        if m.duration() <= 0:
            break
        a, b = _split_at(m, m.nominal() if m.duration() > m.nominal() else m.duration() / 2)
        ms[i:i + 1] = [a, b]
        stats["split"] = stats.get("split", 0) + 1
    return ms


def drop_empty_measures(ms: List[Measure]) -> List[Measure]:
    out: List[Measure] = []
    carry: List[Event] = []
    for k, m in enumerate(ms):
        timed = any(e.kind in TIMED or e.kind == "multirest" for e in m.events)
        if not timed and k + 1 < len(ms):
            carry.extend(m.events)
            continue
        if carry:
            m = Measure(events=carry + m.events, barline=m.barline, time_num=m.time_num, time_den=m.time_den)
            carry = []
        out.append(m)
    return out


def synchronize_parts(parts: Sequence[Sequence[Event]], tol: Fraction = Fraction(1, 8), scale_repairs: Optional[bool] = None,
                      bar_hint: Optional[int] = None) -> Tuple[List[List[Event]], Dict]:
    """Align several parts bar by bar. Returns (new event lists, report)."""
    use_scale = SCALE_REPAIRS if scale_repairs is None else bool(scale_repairs)
    raw = [drop_empty_measures(split_measures(p)) for p in parts]
    stats: Dict = {}
    split = []
    # barlines are read more reliably than durations: a part with the consensus bar count keeps its barlines
    raw_counts = Counter(len(r) for r in raw)
    consensus = None
    if len(raw) > 2:
        val, cnt = raw_counts.most_common(1)[0]
        if cnt * 2 > len(raw):
            consensus = val
    if bar_hint is not None and bar_hint >= 1:
        consensus = bar_hint
    for r in raw:
        local: Dict = {}
        rep = repair_barlines(r, tol, local)
        if consensus is not None and len(r) == consensus and len(rep) != consensus:
            rep = r
        else:
            for k, v in local.items():
                stats[k] = stats.get(k, 0) + v
        split.append(rep)
    counts = [len(ms) for ms in split]
    if len(split) > 1 and len(set(counts)) > 1:
        implied = []
        for ms in split:
            total = sum((m.duration() for m in ms), Fraction(0))
            nominal = Counter(m.nominal() for m in ms).most_common(1)[0][0] if ms else Fraction(4)
            implied.append(int(round(float(total / nominal))) if nominal > 0 else len(ms))
        implied_ref = int(sorted(implied)[len(implied) // 2])
        # keep an existing bar count (pick-ups and final bars stay intact)
        ref = min(sorted(set(counts)), key=lambda c: (abs(c - implied_ref), -counts.count(c)))
        if consensus is not None and counts.count(consensus) * 2 > len(counts):
            ref = consensus
        if bar_hint is not None and bar_hint >= 1:
            ref = bar_hint
        for pi, ms in enumerate(split):
            if len(ms) != ref:
                split[pi] = _fit_bar_count(ms, ref, stats)
    elif bar_hint is not None and bar_hint >= 1 and counts and counts[0] != bar_hint:
        for pi, ms in enumerate(split):
            split[pi] = _fit_bar_count(ms, bar_hint, stats)
    n_meas = max((len(s) for s in split), default=0)
    report = {"parts": len(parts), "measures": n_meas, "padded": 0, "trimmed": 0, "scaled": 0,
              "split_or_merged": stats.get("split", 0) + stats.get("merge", 0),
              "measure_counts": [len(s) for s in split], "bar_hint": bar_hint}
    fixed: List[List[Measure]] = [[] for _ in parts]
    for i in range(n_meas):
        present = [s[i] for s in split if i < len(s)]
        lengths = [m.duration() for m in present if m.duration() > 0]
        nominal = Counter(m.nominal() for m in present).most_common(1)[0][0] if present else Fraction(4)
        if lengths:
            mode, cnt = Counter(lengths).most_common(1)[0]
            target = mode if (cnt >= max(2, (len(present) + 1) // 2) or len(present) == 1) and mode <= nominal else nominal
        else:
            target = nominal
        for pi, s in enumerate(split):
            if i < len(s):
                m = s[i]
                d = m.duration()
                if d < target - tol or d > target + tol:
                    if use_scale and abs(d - target) <= SCALE_MAX_DEVIATION * target and _n_timed(m) >= 2:
                        m = _scale(m, target); report["scaled"] += 1
                    elif d < target:
                        m = _pad(m, target); report["padded"] += 1
                    else:
                        m = _trim(m, target); report["trimmed"] += 1
                if m.barline is None:
                    m.barline = parse_token("barline")
                fixed[pi].append(m)
            else:
                m = Measure(time_num=present[0].time_num if present else 4, time_den=present[0].time_den if present else 4,
                            barline=parse_token("barline"))
                m.events = rests_for(target)
                fixed[pi].append(m); report["padded"] += 1
    out_events: List[List[Event]] = []
    for ms in fixed:
        evs: List[Event] = []
        for m in ms:
            evs.extend(m.events)
            if m.barline is not None:
                evs.append(m.barline)
        out_events.append(evs)
    return out_events, report
