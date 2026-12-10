"""Ensemble timeline: every part of a score on one shared clock (the "conductor")."""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .midi import FERMATA_MULT, NoteList, Score, expand_repeats, render_part
from .semantic import measure_length

TPB = 480                     # MIDI ticks per quarter note
FERMATA_VOTE_TOL = Fraction(1, 8)
RIT_FACTORS = (0.85, 0.75)
MAJOR_KEY_NAMES = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F#", 7: "C#",
                   -1: "F", -2: "Bb", -3: "Eb", -4: "Ab", -5: "Db", -6: "Gb", -7: "Cb"}
MINOR_KEY_NAMES = {0: "Am", 1: "Em", 2: "Bm", 3: "F#m", 4: "C#m", 5: "G#m", 6: "D#m", 7: "A#m",
                   -1: "Dm", -2: "Gm", -3: "Cm", -4: "Fm", -5: "Bbm", -6: "Ebm", -7: "Abm"}


def program_family(program: int, is_percussion: bool = False) -> str:
    if is_percussion:
        return "percussion"
    if program < 8:
        return "keyboard"
    if program < 16:
        return "mallets"
    if program < 24:
        return "organ"
    if program < 32:
        return "guitar"
    if program < 40:
        return "bass"
    if program in (46,):
        return "harp"
    if program == 47:
        return "timpani"
    if program < 48:
        return "strings"
    if program < 52:
        return "strings"
    if program < 56:
        return "voice"
    if program < 64:
        return "brass"
    if program < 80:
        return "woodwind"
    return "synth"


# (name keyword, pan -64..63, volume 0..127): modern American seating seen from the audience
SEATING: List[Tuple[str, int, int]] = [   # specific names first ("violin ii" before "violin i", ...)
    ("violin ii", -22, 100), ("violin 2", -22, 100), ("violin i", -42, 104), ("violin 1", -42, 104),
    ("viola", 14, 100), ("violoncello", 32, 104), ("cello", 32, 104), ("contrabassoon", 20, 94), ("contrabass", 46, 104),
    ("double bass", 46, 104), ("piccolo", -14, 88), ("flute", -10, 96), ("oboe", 8, 96), ("english horn", 12, 94),
    ("bass clarinet", -18, 94), ("clarinet", -16, 96), ("bassoon", 16, 96), ("saxophone", -6, 94),
    ("horn", -30, 92), ("trumpet", 18, 90), ("cornet", 18, 90), ("trombone", 32, 90), ("tuba", 42, 92),
    ("euphonium", 36, 90), ("timpani", 0, 92), ("percussion", 6, 88), ("harpsichord", 0, 104), ("harp", -48, 100),
    ("celesta", -38, 92), ("glockenspiel", 24, 84), ("xylophone", 26, 86), ("piano", 0, 108), ("organ", 0, 100),
    ("soprano", -30, 104), ("alto", -10, 104), ("tenor", 10, 104), ("bass voice", 30, 104), ("choir", 0, 104),
    ("violin", -36, 104), ("guitar", 0, 104),
]


def seating(name: str, program: int, family: str) -> Tuple[int, int]:
    low = name.lower()
    for key, pan, vol in SEATING:
        if key in low:
            return pan, vol
    return {"strings": (0, 104), "brass": (24, 90), "woodwind": (0, 96), "keyboard": (0, 108)}.get(family, (0, 100))


@dataclass
class PartInfo:
    name: str
    program: int = 0
    transpose: int = 0
    is_percussion: bool = False
    group: Optional[str] = None
    staff_role: str = ""
    family: str = "keyboard"

    @property
    def instrument(self) -> str:
        return self.group or self.name


@dataclass
class TNote:
    part: int
    pitch: int                     # sounding MIDI pitch
    written: int
    start: Fraction                # score time, quarter notes, repeats expanded
    duration: Fraction
    velocity: int
    measure: int = 0
    beat: Fraction = Fraction(0)   # offset from the start of the measure
    staccato: bool = False
    tenuto: bool = False
    accent: bool = False
    legato: bool = False
    fermata: bool = False
    grace: bool = False
    ornament: bool = False
    chord: bool = False
    added: bool = False
    source_idx: Optional[int] = None

    @property
    def end(self) -> Fraction:
        return self.start + self.duration


@dataclass
class MeasureInfo:
    index: int
    number: int                    # bar number as printed (pick-up = 0)
    start: Fraction
    length: Fraction
    num: int = 4
    den: int = 4
    fifths: int = 0                # concert key signature

    @property
    def end(self) -> Fraction:
        return self.start + self.length

    @property
    def nominal(self) -> Fraction:
        return measure_length(self.num, self.den)

    @property
    def beat_unit(self) -> Fraction:
        """Quarter notes per counted beat (dotted quarter in 6/8, half in 2/2)."""
        if self.den == 8 and self.num % 3 == 0 and self.num > 3:
            return Fraction(3, 2)
        return Fraction(4, self.den)

    @property
    def n_beats(self) -> int:
        return max(1, int(round(float(self.nominal / self.beat_unit))))


class TempoMap:
    """Piecewise-constant tempo over score time; ``points`` = [(qn, bpm)], each held until the next."""

    def __init__(self, points: Sequence[Tuple[float, float]], default_bpm: float = 100.0):
        pts: Dict[float, float] = {}
        for q, b in sorted(((float(q), float(b)) for q, b in points), key=lambda p: p[0]):
            pts[max(0.0, q)] = max(5.0, b)
        if not pts or min(pts) > 0:
            pts[0.0] = pts[min(pts)] if pts else float(default_bpm)
        self.q = sorted(pts)
        self.bpm = [pts[q] for q in self.q]
        self.sec = [0.0]
        for i in range(1, len(self.q)):
            self.sec.append(self.sec[-1] + (self.q[i] - self.q[i - 1]) * 60.0 / self.bpm[i - 1])

    def _idx(self, qn: float) -> int:
        return max(0, bisect.bisect_right(self.q, float(qn)) - 1)

    def bpm_at(self, qn: float) -> float:
        return self.bpm[self._idx(qn)]

    def seconds(self, qn: float) -> float:
        i = self._idx(qn)
        return self.sec[i] + (float(qn) - self.q[i]) * 60.0 / self.bpm[i]

    def qn_at(self, seconds: float) -> float:
        i = max(0, bisect.bisect_right(self.sec, float(seconds)) - 1)
        return self.q[i] + (float(seconds) - self.sec[i]) * self.bpm[i] / 60.0

    def scaled(self, factor: float) -> "TempoMap":
        return TempoMap([(q, b * factor) for q, b in zip(self.q, self.bpm)])

    def compressed(self, rel_tol: float = 0.003) -> "TempoMap":
        keep = [(self.q[0], self.bpm[0])]
        for q, b in zip(self.q[1:], self.bpm[1:]):
            if abs(b - keep[-1][1]) > rel_tol * keep[-1][1]:
                keep.append((q, b))
        return TempoMap(keep)

    def points(self) -> List[Tuple[float, float]]:
        return list(zip(self.q, self.bpm))


@dataclass
class Timeline:
    parts: List[PartInfo]
    notes: List[TNote]
    measures: List[MeasureInfo]
    tempo_marks: List[Tuple[Fraction, int]]
    fermatas: List[Tuple[Fraction, Fraction]]                       # (onset, held span)
    pedal: Dict[int, List[Tuple[Fraction, int]]] = field(default_factory=dict)
    hairpins: Dict[int, List[Tuple[Fraction, Fraction, str]]] = field(default_factory=dict)
    markers: List[Tuple[Fraction, str]] = field(default_factory=list)
    keys: List[Tuple[Fraction, int]] = field(default_factory=list)
    length: Fraction = Fraction(0)
    base_tempo: int = 100
    title: str = ""
    composer: str = ""
    fermata_report: Dict[str, int] = field(default_factory=lambda: {"read": 0, "applied": 0, "rejected": 0})
    tempo_words: List[Dict] = field(default_factory=list)

    def measure_at(self, t: Fraction) -> int:
        starts = [m.start for m in self.measures]
        return max(0, bisect.bisect_right(starts, t) - 1)

    def notes_of(self, part: int) -> List[TNote]:
        return [n for n in self.notes if n.part == part]

    def fifths_at(self, t: Fraction) -> int:
        f = 0
        for tk, k in self.keys:
            if tk <= t:
                f = k
        return f

    def literal_tempo_map(self, fermata_hold: float = float(FERMATA_MULT)) -> TempoMap:
        marks = [(0.0, float(self.base_tempo))] + [(float(t), float(b)) for t, b in self.tempo_marks]
        base = TempoMap(marks, self.base_tempo)
        if not self.fermatas or fermata_hold <= 1.0:
            return base
        bounds = set(base.q)
        for t, d in self.fermatas:
            bounds.add(float(t))
            bounds.add(float(t + d))
        pts = []
        for q in sorted(bounds):
            b = base.bpm_at(q)
            if any(float(t) <= q < float(t + d) for t, d in self.fermatas):
                b /= fermata_hold
            pts.append((q, b))
        return TempoMap(pts)

    def duration_seconds(self, tempo_map: Optional[TempoMap] = None) -> float:
        tm = tempo_map or self.literal_tempo_map()
        return tm.seconds(float(self.length))


def _concert_fifths(fifths: int, transpose: int) -> int:
    f = fifths + (transpose * 7) % 12
    while f > 6:
        f -= 12
    while f < -6:
        f += 12
    return f


def fermata_holds(parts: Sequence[NoteList], has_origins: bool, tol: Fraction = FERMATA_VOTE_TOL
                  ) -> Tuple[List[Tuple[Fraction, Fraction]], Dict[str, int]]:
    read = sorted((t, d, pi) for pi, nl in enumerate(parts) for t, d in nl.fermatas)
    if len(parts) <= 1:
        return [(t, d) for t, d, _ in read], {"read": len(read), "applied": len(read), "rejected": 0}
    clusters: List[List[Tuple[Fraction, Fraction, int]]] = []
    for t, d, pi in read:
        if clusters and t - clusters[-1][0][0] <= tol:
            clusters[-1].append((t, d, pi))
        else:
            clusters.append([(t, d, pi)])

    def sounding(nl: NoteList, at: Fraction) -> bool:
        if any(n.start <= at < n.start + n.duration for n in nl):
            return True
        return any(s <= at < s + d for s, d, is_read in getattr(nl, "rests", []) if is_read or not has_origins)

    held: List[Tuple[Fraction, Fraction]] = []
    for cl in clusters:
        t0 = cl[0][0]
        carriers = {pi for _, _, pi in cl}
        n_sounding = len(carriers) + sum(1 for pi, nl in enumerate(parts) if pi not in carriers and sounding(nl, t0))
        c = len(carriers)
        if 2 * c >= n_sounding and (c >= 2 or n_sounding == 1):
            held.append((t0, max(t + d for t, d, _ in cl) - t0))
    return held, {"read": len(read), "applied": len(held), "rejected": len(clusters) - len(held)}


def tempo_word_points(words: Sequence[Dict], measures: Sequence[MeasureInfo], printed: Sequence[Tuple[Fraction, int]],
                      base: int) -> Tuple[List[Tuple[Fraction, float]], List[Dict]]:
    if not words or not measures:
        return [], []
    starts = [m.start for m in measures]
    events: List[Tuple[Fraction, int, str, object]] = [(t, 0, "printed", float(b)) for t, b in printed]
    seen = set()
    for w in sorted(words, key=lambda w: (int(w.get("bar", -1)), str(w.get("kind")))):
        bar, kind = int(w.get("bar", -1)), str(w.get("kind", ""))
        key = (bar, kind, w.get("factor") if kind == "relative" else None, w.get("bpm") if kind == "absolute" else None)
        if not 0 <= bar < len(measures) or key in seen:
            continue
        seen.add(key)
        events.append((starts[bar], 1, kind, w))
    events.sort(key=lambda e: (e[0], e[1]))
    printed_now = cur = float(base)
    pts: List[Tuple[Fraction, float]] = []
    applied: List[Dict] = []
    restore: Optional[Tuple[Fraction, float]] = None
    restored_at: Optional[Fraction] = None
    for t, _, kind, val in events:
        if restore is not None and t >= restore[0]:
            # the rit. has run out: back in tempo first, so a word here works on the printed tempo
            pts.append(restore)
            cur, restored_at = restore[1], restore[0]
            restore = None
        if kind == "printed":
            printed_now = cur = float(val)
            restore = None
            continue
        w = val
        bar = int(w["bar"])
        if kind == "rit":
            pts.append((t, cur * RIT_FACTORS[0]))
            if bar + 1 < len(measures):
                pts.append((starts[bar + 1], cur * RIT_FACTORS[1]))
            cur *= RIT_FACTORS[1]
            restore = (starts[bar + 2], printed_now) if bar + 2 < len(measures) else None
        elif kind == "a_tempo":
            if cur == printed_now and restored_at != t:
                continue
            if cur != printed_now:
                cur = printed_now
                pts.append((t, cur))
            restore = None
        elif kind == "relative" and w.get("factor"):
            cur *= float(w["factor"])
            pts.append((t, cur))
            restore = None
        elif kind == "absolute" and w.get("bpm"):
            if bar == 0 or any(t <= pt < measures[bar].end for pt, _ in printed):
                continue
            printed_now = cur = float(w["bpm"])
            pts.append((t, cur))
            restore = None
        else:
            continue
        entry = {**w, "time": float(t), "bpm_after": round(cur, 2)}
        if kind == "rit" and restore is not None:
            entry["until"] = float(restore[0])
        applied.append(entry)
    if restore is not None:
        pts.append(restore)
    by_time: Dict[Fraction, float] = {}
    for t, b in pts:
        by_time[t] = b
    printed_times = {t for t, _ in printed}
    return [(t, round(b, 2)) for t, b in sorted(by_time.items()) if t not in printed_times], applied


def build_timeline(score: Score, expand: bool = True) -> Timeline:
    parts: List[PartInfo] = []
    notes: List[TNote] = []
    per_part = []
    length = Fraction(0)
    for pi, part in enumerate(score.parts):
        fam = program_family(part.program, part.is_percussion)
        parts.append(PartInfo(name=part.name, program=part.program, transpose=part.transpose, is_percussion=part.is_percussion,
                              group=part.group, staff_role=part.staff_role, family=fam))
        # repeats re-use the printed event objects, so an expanded note maps back to its event by identity
        evs = expand_repeats(part.events) if expand else list(part.events)
        printed = {id(e): i for i, e in enumerate(part.events)}
        nl, tempos, total = render_part(evs, expand=False, fermata_mult=Fraction(1))
        per_part.append((nl, tempos))
        length = max(length, total)
        for n in nl:
            sounding = n.midi + (0 if part.is_percussion else part.transpose)
            src = printed.get(id(evs[n.source_idx])) if n.source_idx is not None and n.source_idx < len(evs) else None
            notes.append(TNote(part=pi, pitch=max(0, min(127, sounding)), written=n.midi, start=n.start, duration=n.duration,
                               velocity=n.velocity, staccato=n.staccato, tenuto=n.tenuto, accent=n.accent, legato=n.legato,
                               fermata=n.fermata, grace=n.grace, ornament=n.ornament, chord=n.chord, added=n.added,
                               source_idx=src))
    ref = max(range(len(per_part)), key=lambda i: len(per_part[i][0].barlines)) if per_part else 0
    measures: List[MeasureInfo] = []
    if per_part:
        nl = per_part[ref][0]
        bounds = sorted({Fraction(0)} | {b for b in nl.barlines if 0 < b < length})
        if not bounds or bounds[-1] < length:
            bounds.append(length)
        meters = nl.meters or [(Fraction(0), 4, 4)]
        key_part = next((i for i, p in enumerate(parts) if p.transpose == 0 and not p.is_percussion), ref)
        key_tr = parts[key_part].transpose if parts else 0
        keys = [(t, _concert_fifths(f, key_tr)) for t, f in per_part[key_part][0].keys]
        for k in range(len(bounds) - 1):
            s, e = bounds[k], bounds[k + 1]
            num, den = 4, 4
            for tm, a, b in meters:
                if tm <= s:
                    num, den = a, b
            f = 0
            for tk, kk in keys:
                if tk <= s:
                    f = kk
            measures.append(MeasureInfo(index=k, number=k + 1, start=s, length=e - s, num=num, den=den, fifths=f))
        if len(measures) > 1 and measures[0].length < measures[0].nominal:
            for m in measures:
                m.number -= 1
    else:
        keys = []
    starts = [m.start for m in measures]
    for n in notes:
        mi = max(0, bisect.bisect_right(starts, n.start) - 1) if starts else 0
        n.measure = mi
        n.beat = n.start - (measures[mi].start if measures else Fraction(0))
    notes.sort(key=lambda n: (n.start, n.part, -n.pitch))
    marks: Dict[Fraction, int] = {}
    for nl, tempos in per_part:
        for t, b in tempos:
            marks.setdefault(t, b)
    printed = sorted(marks.items())
    base = int(score.tempo)
    if printed and printed[0][0] == 0:
        base = printed[0][1]
    word_points, words_applied = tempo_word_points(getattr(score, "tempo_words", None) or [], measures, printed, base)
    tempo_marks = sorted(printed + word_points, key=lambda p: p[0])
    has_origins = any(e.extra.get("origin") is not None for part in score.parts for e in part.events)
    held, fermata_report = fermata_holds([nl for nl, _ in per_part], has_origins)
    merged: List[Tuple[Fraction, Fraction]] = []
    for t, d in held:
        if merged and t - merged[-1][0] <= Fraction(1, 4):
            t0, d0 = merged[-1]
            merged[-1] = (t0, max(d0, t + d - t0))
        else:
            merged.append((t, d))
    merged = [(t, min(d, Fraction(8))) for t, d in merged]
    markers = sorted({(t, txt) for nl, _ in per_part for t, txt in nl.markers})
    return Timeline(parts=parts, notes=notes, measures=measures, tempo_marks=tempo_marks, fermatas=merged,
                    pedal={i: list(nl.pedal) for i, (nl, _) in enumerate(per_part) if nl.pedal},
                    hairpins={i: list(nl.hairpins) for i, (nl, _) in enumerate(per_part) if nl.hairpins},
                    markers=list(markers), keys=keys, length=length, base_tempo=base,
                    title=score.title, composer=getattr(score, "composer", ""),
                    fermata_report=fermata_report, tempo_words=words_applied)


@dataclass
class Performance:
    tempo_map: TempoMap
    velocity: List[int]                       # per timeline note
    dur_factor: List[float]
    offset_s: List[float]
    offset_qn: List[float]
    cc: Dict[int, List[Tuple[float, int, int]]] = field(default_factory=dict)   # per part: (qn, controller, value)
    mix: Dict[int, Dict[str, int]] = field(default_factory=dict)
    markers: List[Tuple[float, str]] = field(default_factory=list)
    key_modes: List[Tuple[float, int, str]] = field(default_factory=list)        # (qn, fifths, 'major'|'minor')
    profile_name: str = "literal"
    report: Dict = field(default_factory=dict)

    def note_times(self, tl: Timeline, i: int) -> Tuple[float, float]:
        """Performed (onset, offset) in seconds of timeline note ``i``."""
        n = tl.notes[i]
        q0 = float(n.start) + self.offset_qn[i]
        q1 = q0 + float(n.duration) * self.dur_factor[i]
        return self.tempo_map.seconds(q0) + self.offset_s[i], self.tempo_map.seconds(q1) + self.offset_s[i]


def articulation_factor(n: TNote) -> float:
    if n.staccato:
        return 0.5
    if n.tenuto or n.legato or n.grace or n.ornament:
        return 1.0
    return max(0.6, 1.0 - 0.02 / max(float(n.duration), 0.05))


def default_mix(tl: Timeline, reverb: int = 40) -> Dict[int, Dict[str, int]]:
    mix = {}
    for i, p in enumerate(tl.parts):
        pan, vol = seating(p.instrument, p.program, p.family)
        mix[i] = {"volume": vol, "pan": pan, "reverb": reverb}
    return mix


def literal_performance(tl: Timeline, fermata_hold: float = float(FERMATA_MULT)) -> Performance:
    n = len(tl.notes)
    return Performance(tempo_map=tl.literal_tempo_map(fermata_hold), velocity=[x.velocity for x in tl.notes],
                       dur_factor=[articulation_factor(x) for x in tl.notes], offset_s=[0.0] * n, offset_qn=[0.0] * n,
                       cc={pi: [(float(t), 64, v) for t, v in ev] for pi, ev in tl.pedal.items()},
                       mix=default_mix(tl), profile_name="literal")


def allocate_channels(parts: Sequence[PartInfo]) -> List[int]:
    """One channel per instrument (9 = drums); past 15 instruments, same program or family share."""
    chans = [c for c in range(16) if c != 9]
    units: Dict[object, List[int]] = {}
    for i, p in enumerate(parts):
        key = ("perc",) if p.is_percussion else ("grp", p.group) if p.group else ("part", i)
        units.setdefault(key, []).append(i)
    melodic = [k for k in units if k[0] != "perc"]
    unit_chan: Dict[object, int] = {}
    if len(melodic) <= len(chans):
        for k, c in zip(melodic, chans):
            unit_chan[k] = c
    else:
        by_prog: Dict[int, List[object]] = {}
        for k in melodic:
            by_prog.setdefault(parts[units[k][0]].program, []).append(k)
        progs = list(by_prog)
        if len(progs) <= len(chans):
            for prog, c in zip(progs, chans):
                for k in by_prog[prog]:
                    unit_chan[k] = c
        else:
            by_fam: Dict[str, List[int]] = {}
            for prog in progs:
                by_fam.setdefault(program_family(prog), []).append(prog)
            c_iter = iter(chans)
            fam_chan = {}
            for fam, plist in by_fam.items():
                for prog in plist:
                    try:
                        c = next(c_iter)
                    except StopIteration:
                        c = fam_chan.get(fam, chans[-1])
                    fam_chan.setdefault(fam, c)
                    for k in by_prog[prog]:
                        unit_chan[k] = c
    out = [0] * len(parts)
    for k, members in units.items():
        for i in members:
            out[i] = 9 if k[0] == "perc" else unit_chan[k]
    return out


def _key_name(fifths: int, mode: str = "major") -> str:
    f = max(-7, min(7, int(fifths)))
    return (MINOR_KEY_NAMES if mode == "minor" else MAJOR_KEY_NAMES)[f]


def write_performance_midi(tl: Timeline, perf: Performance, path: str, parts: Optional[Sequence[int]] = None,
                           title: Optional[str] = None, markers: bool = True, count_in: int = 0) -> str:
    import mido

    sel = list(range(len(tl.parts))) if parts is None else [p for p in parts if 0 <= p < len(tl.parts)]
    channels = allocate_channels(tl.parts)
    mid = mido.MidiFile(type=1, ticks_per_beat=TPB)
    shift_q = 0.0
    first_m = tl.measures[0] if tl.measures else None
    if count_in and first_m is not None:
        shift_q = float(first_m.nominal) * count_in

    def tick(q: float) -> int:
        return max(0, int(round((q + shift_q) * TPB)))

    tm = perf.tempo_map
    cond: List[Tuple[int, int, object]] = []
    cond.append((0, 0, mido.MetaMessage("track_name", name=title or tl.title or "OMR score", time=0)))
    if tl.composer:
        cond.append((0, 0, mido.MetaMessage("text", text=f"Composer: {tl.composer}", time=0)))
    cond.append((0, 0, mido.MetaMessage("copyright", text="Transcribed by the OMR system (CIS 5810)", time=0)))
    last_meter = None
    for m in tl.measures:
        if (m.num, m.den) != last_meter and m.den in (1, 2, 4, 8, 16, 32):
            cond.append((tick(float(m.start)), 1, mido.MetaMessage("time_signature", numerator=m.num, denominator=m.den,
                                                                       clocks_per_click=36 if m.beat_unit == Fraction(3, 2) else 24,
                                                                       notated_32nd_notes_per_beat=8)))
            last_meter = (m.num, m.den)
    if count_in and first_m is not None and first_m.den in (1, 2, 4, 8, 16, 32):
        cond.append((0, 1, mido.MetaMessage("time_signature", numerator=first_m.num, denominator=first_m.den)))
    key_events = perf.key_modes or [(float(t), f, "major") for t, f in (tl.keys or [(Fraction(0), 0)])]
    last_key = None
    for q, f, mode in key_events:
        name = _key_name(f, mode)
        if name != last_key:
            cond.append((tick(q), 1, mido.MetaMessage("key_signature", key=name)))
            last_key = name
    pts = tm.points()
    if count_in:
        cond.append((0, 2, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(pts[0][1]))))
    for q, b in pts:
        cond.append((tick(q), 2, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(max(5.0, min(400.0, b))))))
    if markers:
        for q, txt in sorted(set([(float(t), s) for t, s in tl.markers] + list(perf.markers))):
            cond.append((tick(q), 3, mido.MetaMessage("marker", text=str(txt)[:60])))
    tracks_events: List[Tuple[str, List[Tuple[int, int, object]]]] = [("conductor", cond)]

    if count_in and first_m is not None:
        clicks = []
        beat_q = float(first_m.beat_unit)
        for b in range(int(round(count_in * float(first_m.nominal) / beat_q))):
            q = b * beat_q - shift_q
            pitch = 76 if b % first_m.n_beats == 0 else 77
            clicks.append((tick(q), 2, mido.Message("note_on", channel=9, note=pitch, velocity=100)))
            clicks.append((tick(q + beat_q * 0.25), 0, mido.Message("note_off", channel=9, note=pitch, velocity=0)))
        tracks_events.append(("Count-in", clicks))

    spans: List[Tuple[int, int, int, int, int, int]] = []    # (start, end, channel, pitch, velocity, part)
    for i, n in enumerate(tl.notes):
        if n.part not in sel:
            continue
        q0 = float(n.start) + perf.offset_qn[i]
        q1 = q0 + float(n.duration) * perf.dur_factor[i]
        bpm0 = tm.bpm_at(max(0.0, q0))
        s = tick(q0) + int(round(perf.offset_s[i] * bpm0 / 60.0 * TPB))
        e = tick(q1) + int(round(perf.offset_s[i] * bpm0 / 60.0 * TPB))
        s = max(0, s)
        e = max(s + 1, e)
        spans.append((s, e, channels[n.part], n.pitch, int(max(1, min(127, perf.velocity[i]))), n.part))
    spans.sort(key=lambda x: (x[2], x[3], x[0], -x[1]))
    resolved: List[Tuple[int, int, int, int, int, int]] = []
    for sp in spans:
        if resolved and resolved[-1][2:4] == sp[2:4] and resolved[-1][1] > sp[0]:
            prev = resolved[-1]
            if prev[0] == sp[0]:
                resolved[-1] = (prev[0], max(prev[1], sp[1]), prev[2], prev[3], max(prev[4], sp[4]), prev[5])
                continue
            resolved[-1] = (prev[0], sp[0], *prev[2:])
        resolved.append(sp)
    by_part: Dict[int, List[Tuple[int, int, object]]] = {p: [] for p in sel}
    for s, e, ch, pitch, vel, pi in resolved:
        by_part[pi].append((s, 3, mido.Message("note_on", channel=ch, note=pitch, velocity=vel)))
        by_part[pi].append((e, 0, mido.Message("note_off", channel=ch, note=pitch, velocity=0)))

    for pi in sel:
        p = tl.parts[pi]
        ch = channels[pi]
        evs = by_part[pi]
        evs.append((0, -2, mido.MetaMessage("track_name", name=p.name)))
        mx = perf.mix.get(pi, {})
        if not p.is_percussion:
            evs.append((0, -1, mido.Message("program_change", channel=ch, program=int(p.program) % 128)))
        evs.append((0, -1, mido.Message("control_change", channel=ch, control=7, value=int(max(0, min(127, mx.get("volume", 100)))))))
        evs.append((0, -1, mido.Message("control_change", channel=ch, control=10, value=int(max(0, min(127, 64 + mx.get("pan", 0)))))))
        evs.append((0, -1, mido.Message("control_change", channel=ch, control=91, value=int(max(0, min(127, mx.get("reverb", 40)))))))
        evs.append((0, -1, mido.Message("control_change", channel=ch, control=11, value=127)))
        for q, ctl, val in perf.cc.get(pi, []):
            evs.append((tick(q), 1, mido.Message("control_change", channel=ch, control=int(ctl), value=int(max(0, min(127, val))))))
        tracks_events.append((p.name, evs))

    for name, evs in tracks_events:
        track = mido.MidiTrack()
        evs.sort(key=lambda x: (x[0], x[1]))
        now = 0
        for t, _, msg in evs:
            msg.time = t - now
            now = t
            track.append(msg)
        end = max([t for t, _, _ in evs], default=0)
        track.append(mido.MetaMessage("end_of_track", time=max(0, end - now)))
        mid.tracks.append(track)
    mid.save(path)
    return path


def stem_groups(tl: Timeline) -> List[Tuple[str, List[int]]]:
    """(instrument name, part indices): the staves of a grand staff form one stem."""
    out: List[Tuple[str, List[int]]] = []
    seen = set()
    for i, p in enumerate(tl.parts):
        if i in seen:
            continue
        members = [j for j, q in enumerate(tl.parts) if p.group and q.group == p.group] if p.group else [i]
        seen.update(members)
        out.append((p.instrument, members))
    return out


def timeline_summary(tl: Timeline, perf: Optional[Performance] = None) -> Dict:
    perf = perf or literal_performance(tl)
    secs = perf.tempo_map.seconds(float(tl.length))
    return {"parts": [p.name for p in tl.parts], "n_notes": len(tl.notes), "n_measures": len(tl.measures),
            "length_quarters": float(tl.length), "duration_seconds": round(secs, 2),
            "tempo_marks": [(float(t), b) for t, b in tl.tempo_marks], "fermatas": [(float(t), float(d)) for t, d in tl.fermatas],
            "channels": allocate_channels(tl.parts), "profile": perf.profile_name,
            "fermata_report": dict(tl.fermata_report), "tempo_words": list(tl.tempo_words),
            "tempo_range": [round(min(perf.tempo_map.bpm), 1), round(max(perf.tempo_map.bpm), 1)] if perf.tempo_map.bpm else None}


def bpm_round(x: float) -> float:
    return float(round(x, 2)) if math.isfinite(x) else 100.0
