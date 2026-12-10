"""Sanity checks on a read part: does every bar hold the time its time signature asks for?"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .semantic import measure_length, parse_token

TUPLET_RATIOS = {2: Fraction(3, 2), 3: Fraction(2, 3), 4: Fraction(3, 4), 5: Fraction(4, 5), 6: Fraction(2, 3),
                 7: Fraction(4, 7), 9: Fraction(8, 9)}
SECTION_BARLINES = ("barline-double", "barline-final", "barline-repeat-start", "barline-repeat-end", "barline-repeat-both")


@dataclass
class Bar:
    index: int
    start: int
    end: int                            # token index of its closing barline
    length: Fraction                    # notes and rests, in quarters
    expected: Optional[Fraction]
    status: str = "ok"
    timed: List[int] = field(default_factory=list)
    ratios: List[Fraction] = field(default_factory=list)
    metre: str = ""

    @property
    def fails(self) -> bool:
        return self.status in ("short", "long")

    def as_dict(self) -> Dict:
        return {"bar": self.index, "tokens": [self.start, self.end], "length": str(self.length),
                "expected": None if self.expected is None else str(self.expected), "metre": self.metre, "status": self.status}


def _metre_name(num: int, den: int) -> str:
    return f"{num}/{den}"


def split_bars(tokens: Sequence[str], metre: Optional[Tuple[int, int]] = None) -> List[Bar]:
    """The part's bars, status undecided; ``metre``: the time signature in force before the first token."""
    bars: List[Bar] = []
    num, den = metre if metre else (None, None)
    ratio, left = Fraction(1), 0
    cur = Bar(index=0, start=0, end=0, length=Fraction(0), expected=None)
    for i, tok in enumerate(tokens):
        ev = parse_token(tok)
        if ev.kind == "time" and ev.time_num and ev.time_den:
            if cur.timed:
                # a time signature inside a bar starts a new section: the bar before it ends without a barline
                cur.end = i
                cur.expected = measure_length(num, den) if num else None
                cur.metre = _metre_name(num, den) if num else ""
                bars.append(cur)
                cur = Bar(index=len(bars), start=i, end=i, length=Fraction(0), expected=None)
            num, den = ev.time_num, ev.time_den
        elif ev.kind == "tuplet":
            if ev.value == "start":
                ratio, left = TUPLET_RATIOS.get(ev.count or 3, Fraction(2, 3)), ev.count or 3
            else:
                ratio, left = Fraction(1), 0
        elif ev.kind in ("note", "rest") and ev.duration is not None:
            cur.length += ev.duration * ratio
            cur.timed.append(i)
            cur.ratios.append(ratio)
            if left:
                left -= 1
                if left == 0:
                    ratio = Fraction(1)
        elif ev.kind == "multirest":
            cur.timed.append(i)
            cur.ratios.append(Fraction(1))
        elif ev.kind == "barline":
            cur.end = i
            cur.expected = measure_length(num, den) if num else None
            cur.metre = _metre_name(num, den) if num else ""
            bars.append(cur)
            cur = Bar(index=len(bars), start=i + 1, end=i + 1, length=Fraction(0), expected=None)
    if cur.timed:
        cur.end = len(tokens)
        cur.expected = measure_length(num, den) if num else None
        cur.metre = _metre_name(num, den) if num else ""
        bars.append(cur)
    return bars


def check_bars(tokens: Sequence[str], metre: Optional[Tuple[int, int]] = None) -> List[Bar]:
    bars = split_bars(tokens, metre)
    for k, b in enumerate(bars):
        kinds = [parse_token(tokens[i]) for i in b.timed]
        if any(e.kind == "multirest" for e in kinds):
            b.status = "multirest"
            continue
        if b.expected is None:
            b.status = "no_metre"
            continue
        if b.length == b.expected:
            b.status = "ok"
            continue
        if len(kinds) == 1 and kinds[0].kind == "rest" and kinds[0].duration == 4:
            b.status = "whole_rest"
            continue
        if not b.timed:
            b.status = "ok"  # an empty bar is a barline read twice
            continue
        # with ``metre`` given the part was read from its middle: its first bar is no pickup
        first_of_section = (k == 0 and metre is None) or (k > 0 and tokens[bars[k - 1].end] in SECTION_BARLINES) or any(
            tokens[i].startswith("timeSignature-") for i in range(b.start, b.timed[0]))
        last_of_section = (b.end >= len(tokens) or tokens[b.end] in SECTION_BARLINES or k == len(bars) - 1
                           or tokens[b.end].startswith("timeSignature-"))
        if b.length < b.expected and first_of_section:
            b.status = "pickup"
        elif b.length < b.expected and last_of_section:
            b.status = "closing"
        else:
            b.status = "short" if b.length < b.expected else "long"
    return bars


def summary(bars: Sequence[Bar]) -> Dict:
    c = Counter(b.status for b in bars)
    checked = sum(v for k, v in c.items() if k not in ("no_metre", "multirest"))
    failing = c.get("short", 0) + c.get("long", 0)
    return {"bars": len(bars), "checked": checked, "failing": failing,
            "pass_rate": round(1 - failing / checked, 4) if checked else None, "status": dict(c)}


def check_metre(bars: Sequence[Bar], min_bars: int = 4) -> List[Dict]:
    """Sections whose most common bar length is not the metre's: the time signature itself was misread."""
    out = []
    run: List[Bar] = []
    for b in list(bars) + [None]:
        if b is not None and run and b.metre == run[-1].metre:
            run.append(b)
            continue
        if run and run[0].expected is not None:
            lengths = Counter(x.length for x in run if x.status not in ("multirest", "whole_rest") and x.timed)
            if sum(lengths.values()) >= min_bars:
                mode, n = lengths.most_common(1)[0]
                if mode != run[0].expected:
                    out.append({"metre": run[0].metre, "bars": [run[0].index, run[-1].index], "expected": str(run[0].expected),
                                "most_common_length": str(mode), "share": round(n / sum(lengths.values()), 3)})
        run = [b] if b is not None else []
    return out


# (lowest, highest) sounding MIDI note
RANGES = {"Violin": (55, 105), "Viola": (48, 93), "Cello": (36, 84), "Flute": (60, 98), "Oboe": (58, 93),
          "Clarinet": (50, 94), "Trumpet": (52, 84)}


def check_range(tokens: Sequence[str], instrument: str) -> List[Tuple[int, str]]:
    lo_hi = RANGES.get(instrument)
    if lo_hi is None:
        return []
    out = []
    for i, tok in enumerate(tokens):
        ev = parse_token(tok)
        if ev.kind in ("note", "gracenote", "chord") and ev.midi is not None and not (lo_hi[0] <= ev.midi <= lo_hi[1]):
            out.append((i, tok))
    return out
