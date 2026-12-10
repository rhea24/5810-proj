"""Synthetic score generation with Verovio (exact ground truth)."""
from __future__ import annotations

import random
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

STEPS = "CDEFGAB"
DUR_NAME = {1: "whole", 2: "half", 4: "quarter", 8: "eighth", 16: "sixteenth", 32: "thirty_second", 64: "sixty_fourth"}
DUR_QL = {1: Fraction(4), 2: Fraction(2), 4: Fraction(1), 8: Fraction(1, 2), 16: Fraction(1, 4), 32: Fraction(1, 8), 64: Fraction(1, 16)}
SHARP_ORDER = "FCGDAEB"
FLAT_ORDER = "BEADGCF"
MAJOR_NAME = {0: "CM", 1: "GM", 2: "DM", 3: "AM", 4: "EM", 5: "BM", 6: "F#M", 7: "C#M",
              -1: "FM", -2: "BbM", -3: "EbM", -4: "AbM", -5: "DbM", -6: "GbM", -7: "CbM"}
BARLINE_TOKEN = {"single": "barline", "dbl": "barline-double", "end": "barline-final",
                 "rptstart": "barline-repeat-start", "rptend": "barline-repeat-end", "rptboth": "barline-repeat-both"}
EXTRA_TOKENS = sorted(set(BARLINE_TOKEN.values()) - {"barline"})
DYNAMICS = ["pp", "p", "mp", "mf", "f", "ff", "ppp", "fff", "sfz", "fp", "sf", "fz", "rfz"]
TEMPO_MARKS = [("Allegro", 132), ("Andante", 84), ("Adagio", 66), ("Moderato", 108), ("Allegretto", 112), ("Presto", 176),
               ("Largo", 50), ("Vivace", 160), ("Lento", 56), ("Andantino", 90), ("Allegro moderato", 116), ("Grave", 42)]
ARTICS = ["acc", "stacc", "ten", "marc", "stacciss"]
CLEF_BOTTOM = {("G", 2): 30, ("G", 1): 32, ("F", 4): 18, ("F", 3): 20, ("F", 5): 16,
               ("C", 1): 28, ("C", 2): 26, ("C", 3): 24, ("C", 4): 22, ("C", 5): 20}   # diatonic number of bottom line
INSTRUMENTS = [  # (label, abbr, clef, GM program, transposition semitones)
    ("Violin", "Vln.", ("G", 2), 40, 0), ("Violin I", "Vln. I", ("G", 2), 40, 0), ("Violin II", "Vln. II", ("G", 2), 40, 0),
    ("Viola", "Vla.", ("C", 3), 41, 0), ("Violoncello", "Vc.", ("F", 4), 42, 0), ("Cello", "Vc.", ("F", 4), 42, 0),
    ("Contrabass", "Cb.", ("F", 4), 43, 0), ("Flute", "Fl.", ("G", 2), 73, 0), ("Oboe", "Ob.", ("G", 2), 68, 0),
    ("Clarinet in Bb", "Cl.", ("G", 2), 71, -2), ("Clarinet in A", "Cl.", ("G", 2), 71, -3), ("Bassoon", "Bsn.", ("F", 4), 70, 0),
    ("Horn in F", "Hn.", ("G", 2), 60, -7), ("Trumpet in Bb", "Tpt.", ("G", 2), 56, -2), ("Trombone", "Tbn.", ("F", 4), 57, 0),
    ("Tuba", "Tba.", ("F", 4), 58, 0), ("Piano", "Pno.", ("G", 2), 0, 0), ("Harp", "Hp.", ("G", 2), 46, 0),
    ("Soprano", "S.", ("G", 2), 52, 0), ("Alto", "A.", ("G", 2), 52, 0), ("Tenor", "T.", ("G", 2), 52, 0), ("Bass", "B.", ("F", 4), 52, 0),
    ("Organ", "Org.", ("G", 2), 19, 0), ("Guitar", "Gtr.", ("G", 2), 24, -12), ("Timpani", "Timp.", ("F", 4), 47, 0),
    ("Piccolo", "Picc.", ("G", 2), 72, 12), ("English Horn", "E.H.", ("G", 2), 69, -7), ("Alto Saxophone", "A. Sax.", ("G", 2), 65, -9),
]

CHORD_CAPS = {"16th": 3, "8th": 5, "quarter": 6}
CHORD_RANGE_SP = 3.0          # spacings beyond the outer lines (crop ends at 4.0)
VOCAB_RANGE = (12, 45)        # diatonic numbers of A1 and F6
STACK_SIZE_WEIGHTS = {2: 3.0, 3: 3.0, 4: 1.5, 5: 0.8, 6: 0.6}
STACKS = {  # cumulative diatonic steps below the main note, by size
    2: [[2], [2], [5], [5], [7], [3], [4]],
    3: [[2, 4], [2, 4], [3, 5], [2, 5], [4, 7], [2, 6], [3, 7]],
    4: [[2, 4, 6], [2, 4, 7], [3, 5, 7], [2, 5, 7], [2, 4, 9], [4, 7, 9]],
    5: [[2, 4, 6, 7], [2, 4, 7, 9], [2, 5, 7, 9], [3, 5, 7, 10], [2, 4, 6, 9]],
    6: [[2, 4, 7, 9, 11], [2, 4, 6, 7, 9], [3, 5, 7, 10, 12], [2, 5, 7, 9, 12], [2, 4, 6, 9, 11]],
}
STACKS_WITH_SECOND = {
    2: [[1]],
    3: [[1, 3], [1, 4], [2, 3], [1, 5]],
    4: [[1, 3, 5], [2, 3, 5], [1, 3, 6], [2, 4, 5], [1, 4, 6]],
    5: [[1, 3, 5, 7], [2, 3, 5, 7], [2, 4, 5, 7], [1, 3, 5, 8]],
    6: [[1, 3, 5, 7, 9], [2, 3, 5, 7, 9], [2, 4, 5, 7, 9], [1, 3, 4, 6, 8]],
}


def key_alterations(fifths: int) -> Dict[str, int]:
    alt = {s: 0 for s in STEPS}
    if fifths > 0:
        for s in SHARP_ORDER[:fifths]:
            alt[s] = 1
    elif fifths < 0:
        for s in FLAT_ORDER[:-fifths]:
            alt[s] = -1
    return alt


def pitch_name(step: str, alter: int, octv: int) -> str:
    acc = "#" * alter if alter > 0 else "b" * (-alter)
    return f"{step}{acc}{octv}"


def chord_density(dur: int) -> str:
    return "16th" if dur >= 16 else ("8th" if dur == 8 else "quarter")


def tone_id(xml_id: str, k: int) -> str:
    return f"{xml_id}c{k + 1}"


@dataclass
class NoteEv:
    kind: str
    step: str = "C"
    octv: int = 4
    alter: int = 0
    accid: Optional[str] = None    # visual accidental: s | f | n
    dur: int = 4
    dots: int = 0
    fermata: bool = False
    tie: Optional[str] = None      # i | t | m
    artic: Optional[str] = None
    num: int = 1
    beam: int = 0
    xml_id: str = ""
    mql: Fraction = Fraction(0)
    chord: List[Tuple[str, int, int, Optional[str]]] = field(default_factory=list)   # top-down: (step, octv, alter, accid)

    def chord_tokens(self) -> List[str]:
        return [f"chord-{pitch_name(s, a, o)}" for s, o, a, _ in self.chord]

    def ql(self) -> Fraction:
        if self.kind == "grace":
            return Fraction(0)
        if self.kind == "mrest":
            return self.mql
        d = DUR_QL[self.dur]
        total, add = d, d
        for _ in range(self.dots):
            add /= 2
            total += add
        return total

    def token(self) -> str:
        dots = "." * self.dots
        if self.kind == "multirest":
            return f"multirest-{self.num}"
        if self.kind == "rest":
            return f"rest-{DUR_NAME[self.dur]}{dots}" + ("_fermata" if self.fermata else "")
        name = pitch_name(self.step, self.alter, self.octv)
        if self.kind == "grace":
            return f"gracenote-{name}_{DUR_NAME[self.dur]}{dots}"
        return f"note-{name}_{DUR_NAME[self.dur]}{dots}" + ("_fermata" if self.fermata else "")


@dataclass
class MeasureEv:
    events: List[NoteEv] = field(default_factory=list)
    right: str = "single"
    key_change: Optional[int] = None
    time_change: Optional[Tuple[int, int, Optional[str]]] = None
    clef_change: Optional[Tuple[int, str, int]] = None   # (event index, shape, line)
    dynam: List[Tuple[float, str, str]] = field(default_factory=list)
    hairpins: List[Tuple[float, str, str, str]] = field(default_factory=list)
    slurs: List[Tuple[str, str, str]] = field(default_factory=list)
    drawn: Optional[List[List[NoteEv]]] = None       # engraved layers, when they differ from ``events``

    def tokens(self, include_changes: bool = True) -> List[str]:
        out: List[str] = []
        if include_changes:
            if self.key_change is not None:
                out.append(f"keySignature-{MAJOR_NAME[self.key_change]}")
            if self.time_change is not None:
                out.append(time_token(*self.time_change))
        for i, ev in enumerate(self.events):
            if self.clef_change is not None and self.clef_change[0] == i:
                out.append(f"clef-{self.clef_change[1]}{self.clef_change[2]}")
            if ev.kind == "mrest":
                from omr.music.sync import rests_for
                out.extend(r.token for r in rests_for(ev.mql))
                continue
            out.append(ev.token())
            if ev.kind == "note":
                out.extend(ev.chord_tokens())
                if ev.tie in ("i", "m"):
                    out.append("tie")
        out.append(BARLINE_TOKEN[self.right])
        return out


@dataclass
class PartSpec:
    name: str
    abbr: str
    clef: Tuple[str, int]
    program: int = 0
    transpose: int = 0
    measures: List[MeasureEv] = field(default_factory=list)


@dataclass
class Piece:
    parts: List[PartSpec]
    fifths: int
    meter: Tuple[int, int, Optional[str]]      # count, unit, sym (None | common | cut)
    n_measures: int
    marks: Dict[str, str] = field(default_factory=dict)
    tempo_text: Optional[str] = None
    tempo_bpm: Optional[int] = None
    continuation: bool = False
    start_measure: int = 1
    braces: List[Tuple[int, int]] = field(default_factory=list)   # (upper, lower) part indices of a grand staff
    condensed: bool = False
    spacing_staff: Optional[int] = None   # minimum gap between staves, in half-spacings
    staff_spacing: Dict[int, int] = field(default_factory=dict)   # per part: gap above that staff, in half-spacings


def time_token(count: int, unit: int, sym: Optional[str]) -> str:
    if sym == "common":
        return "timeSignature-C"
    if sym == "cut":
        return "timeSignature-C/"
    return f"timeSignature-{count}/{unit}"


def measure_ql(count: int, unit: int) -> Fraction:
    return Fraction(4 * count, unit)


DUR_CHOICES = [  # (dur, dots, weight)
    (4, 0, 3.0), (8, 0, 3.0), (2, 0, 1.2), (16, 0, 1.3), (4, 1, 0.7), (8, 1, 0.6), (1, 0, 0.4), (2, 1, 0.4), (32, 0, 0.25),
]


def _choose_dur(rng: random.Random, remaining: Fraction, compound: bool, choices: Optional[Sequence] = None) -> Tuple[int, int]:
    cands = []
    for dur, dots, w in (choices or DUR_CHOICES):
        ql = NoteEv(kind="note", dur=dur, dots=dots).ql()
        if ql <= remaining:
            if compound and dur == 4 and dots == 1:
                w *= 3
            cands.append((dur, dots, w))
    if not cands:
        return 32, 0
    tot = sum(c[2] for c in cands)
    r = rng.random() * tot
    for dur, dots, w in cands:
        r -= w
        if r <= 0:
            return dur, dots
    return cands[-1][0], cands[-1][1]


class _IdGen:
    def __init__(self):
        self.n = 0

    def __call__(self, prefix: str) -> str:
        self.n += 1
        return f"{prefix}{self.n}"


def random_piece(rng: random.Random, n_parts: int = 1, n_measures: int = 8,
                 p_rest: float = 0.12, p_accidental: float = 0.12, p_tie: float = 0.07, p_grace: float = 0.04,
                 p_fermata: float = 0.03, p_multirest: float = 0.04, p_dynamics: float = 0.35, p_artic: float = 0.12,
                 p_hairpin: float = 0.12, p_slur: float = 0.08, p_repeat: float = 0.08, p_key_change: float = 0.15,
                 p_time_change: float = 0.1, p_clef_change: float = 0.08, instruments: Optional[Sequence] = None,
                 allow_extra_barlines: bool = True, p_tempo: float = 0.4, grand_staff: bool = False,
                 p_chord: float = 0.0, chord_caps: Optional[Dict[str, int]] = None, range_sp: float = 1.5,
                 p_layer2: float = 0.0, p_chord_accidental: float = 0.3, p_second: float = 0.25, p_hollow: float = 0.7,
                 range_above_sp: Optional[float] = None, vocab_hi: Optional[int] = None, p_high: float = 0.0,
                 keep_clef: bool = False, dur_choices: Optional[Sequence] = None) -> Piece:
    fifths = rng.choice([0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 1, 2, -1, -2])
    meter = rng.choice([(4, 4, None), (3, 4, None), (2, 4, None), (6, 8, None), (4, 4, "common"), (2, 2, "cut"),
                        (3, 8, None), (2, 2, None), (9, 8, None), (12, 8, None), (5, 4, None), (3, 2, None)])
    ids = _IdGen()
    insts = list(instruments) if instruments else rng.sample(INSTRUMENTS, k=min(n_parts, len(INSTRUMENTS)))
    if grand_staff:
        n_parts = max(2, n_parts)
        others = [i for i in INSTRUMENTS if i[0] != "Piano"]
        insts = [("Piano", "Pno.", ("G", 2), 0, 0), ("Piano", "Pno.", ("F", 4), 0, 0)] + rng.sample(others, k=min(n_parts - 2, len(others)))
    parts: List[PartSpec] = []
    for pi in range(n_parts):
        label, abbr, clef, program, transpose = insts[pi % len(insts)]
        if n_parts == 1 and not keep_clef and rng.random() < 0.5:
            clef = rng.choice([("G", 2), ("G", 2), ("G", 2), ("F", 4), ("F", 4), ("C", 3), ("C", 4), ("C", 1), ("F", 3), ("G", 1), ("C", 2)])
        parts.append(PartSpec(name=label, abbr=abbr, clef=clef, program=program, transpose=transpose))

    key_changes: Dict[int, int] = {}
    time_changes: Dict[int, Tuple[int, int, Optional[str]]] = {}
    if n_measures > 2 and rng.random() < p_key_change:
        m = rng.randint(1, n_measures - 1)
        newk = rng.choice([k for k in range(-5, 6) if k != fifths])
        key_changes[m] = newk
    if n_measures > 2 and rng.random() < p_time_change:
        m = rng.randint(1, n_measures - 1)
        time_changes[m] = rng.choice([(3, 4, None), (2, 4, None), (4, 4, None), (6, 8, None), (2, 2, None)])
    barlines = ["single"] * n_measures
    if allow_extra_barlines:
        for m in range(n_measures):
            r = rng.random()
            if r < p_repeat * 0.4:
                barlines[m] = "rptstart"
            elif r < p_repeat * 0.8:
                barlines[m] = "rptend"
            elif r < p_repeat * 0.9:
                barlines[m] = "rptboth"
            elif r < p_repeat * 1.3:
                barlines[m] = "dbl"
        if rng.random() < 0.5:
            barlines[-1] = "end"
    piece = Piece(parts=parts, fifths=fifths, meter=meter, n_measures=n_measures)
    if grand_staff:
        piece.braces = [(0, 1)]
    if rng.random() < p_tempo:
        if rng.random() < 0.55:
            word, bpm = rng.choice(TEMPO_MARKS)
            piece.tempo_text, piece.tempo_bpm = word, bpm
        else:
            bpm = rng.choice([60, 66, 72, 80, 88, 96, 100, 108, 112, 120, 126, 132, 144, 160])
            piece.tempo_text, piece.tempo_bpm = f"q = {bpm}", bpm

    caps = dict(CHORD_CAPS if chord_caps is None else chord_caps)
    reach = int(round(2 * range_sp))      # diatonic steps (one step = half a spacing)
    reach_hi = int(round(2 * range_above_sp)) if range_above_sp is not None else reach
    top_limit = vocab_hi if vocab_hi is not None else VOCAB_RANGE[1]
    for part_index, part in enumerate(parts):
        bottom = CLEF_BOTTOM[part.clef]
        lo, hi = max(bottom - reach, VOCAB_RANGE[0]), min(bottom + 8 + reach_hi, top_limit)
        deg = bottom + 4 + rng.randint(-2, 2)
        cur_fifths = fifths
        cur_meter = meter
        clef_change_m = rng.randint(1, n_measures - 1) if (n_measures > 2 and rng.random() < p_clef_change) else -1
        prev_note: Optional[NoteEv] = None
        for m in range(n_measures):
            meas = MeasureEv(right=barlines[m])
            if m in key_changes:
                cur_fifths = key_changes[m]
                meas.key_change = cur_fifths
            if m in time_changes:
                cur_meter = time_changes[m]
                meas.time_change = cur_meter
            key_alt = key_alterations(cur_fifths)
            count, unit, _ = cur_meter
            compound = unit == 8 and count % 3 == 0
            total = measure_ql(count, unit)
            measure_alt: Dict[Tuple[str, int], int] = {}
            if p_high and hi > bottom + 8 and rng.random() < p_high:
                deg = rng.randint(bottom + 8, hi)
            if m == clef_change_m:
                new_clef = rng.choice([c for c in CLEF_BOTTOM if c != part.clef and c[0] != "C"]) if part.clef[0] != "C" else ("G", 2)
                meas.clef_change = (0, new_clef[0], new_clef[1])
                bottom = CLEF_BOTTOM[new_clef]
                lo, hi = max(bottom - reach, VOCAB_RANGE[0]), min(bottom + 8 + reach_hi, top_limit)
                deg = bottom + 4
            # multirests only in single-staff pieces: the generator writes one measure slot per part
            if n_parts == 1 and rng.random() < p_multirest:
                meas.events.append(NoteEv(kind="multirest", num=rng.choice([1, 2, 2, 3, 4, 5, 6, 8, 12, rng.randint(2, 40)]), xml_id=ids("r")))
                prev_note = None
                part.measures.append(meas)
                continue
            remaining = total
            if (p_layer2 and grand_staff and part_index == 1 and m != clef_change_m and total in (Fraction(4), Fraction(2))
                    and not (prev_note is not None and prev_note.tie == "i") and rng.random() < p_layer2):
                prev_note = layer2_bar(rng, meas, ids, lo, hi, key_alt, total, caps)
                deg = prev_note.octv * 7 + STEPS.index(prev_note.step)
                remaining = Fraction(0)
            while remaining > 0:
                dur, dots = _choose_dur(rng, remaining, compound, dur_choices)
                ev = NoteEv(kind="note", dur=dur, dots=dots, xml_id=ids("n"))
                if rng.random() < p_rest and not (prev_note is not None and prev_note.tie == "i"):
                    ev.kind = "rest"
                    ev.fermata = rng.random() < p_fermata
                    meas.events.append(ev)
                    remaining -= ev.ql()
                    prev_note = None
                    continue
                if rng.random() < p_grace and prev_note is not None and prev_note.tie != "i":
                    g = NoteEv(kind="grace", dur=rng.choice([8, 16, 16, 32]), xml_id=ids("g"))
                    gdeg = min(hi, max(lo, deg + rng.choice([-1, 1, 2, -2])))
                    g.step, g.octv = STEPS[gdeg % 7], gdeg // 7
                    g.alter = measure_alt.get((g.step, g.octv), key_alt[g.step])
                    meas.events.append(g)
                if (prev_note is not None and prev_note.kind == "note" and rng.random() < p_tie and prev_note.tie is None
                        and 1 + len(prev_note.chord) <= max(1, caps.get(chord_density(ev.dur), 0) if prev_note.chord else 1)
                        and not (m == clef_change_m and not any(e.kind == "note" for e in meas.events))):
                    prev_note.tie = "i"
                    ev.step, ev.octv, ev.alter, ev.tie = prev_note.step, prev_note.octv, prev_note.alter, "t"
                    ev.chord = list(prev_note.chord)
                else:
                    step_jump = rng.choice([-4, -3, -2, -2, -1, -1, -1, 0, 1, 1, 1, 2, 2, 3, 4, 5, -5, 7, -7])
                    deg = min(hi, max(lo, deg + step_jump))
                    stack = _plan_stack(rng, ev.dur, caps, p_second) if (p_chord and rng.random() < p_chord) else None
                    if stack:
                        deg = min(hi, max(deg, lo + stack[-1]))
                    ev.step, ev.octv = STEPS[deg % 7], deg // 7
                    cur = measure_alt.get((ev.step, ev.octv), key_alt[ev.step])
                    if rng.random() < p_accidental:
                        allowed = [a for a in (-1, 0, 1) if a != cur
                                   and not (a == 1 and ev.step in "EB") and not (a == -1 and ev.step in "FC")]
                        if allowed:
                            new = rng.choice(allowed)
                            ev.accid = {1: "s", -1: "f", 0: "n"}[new]
                            measure_alt[(ev.step, ev.octv)] = new
                            cur = new
                    ev.alter = cur
                    if stack:
                        if rng.random() < p_hollow:
                            long = [(2, 0)] + ([(1, 0)] if remaining >= 4 else []) + ([(2, 1)] if remaining >= 3 else [])
                            if remaining >= 2:
                                ev.dur, ev.dots = rng.choice(long)
                        ev.chord = _stack_tones(rng, deg, stack, lo, key_alt, measure_alt, p_chord_accidental)
                ev.fermata = rng.random() < p_fermata
                if rng.random() < p_artic:
                    ev.artic = rng.choice(ARTICS)
                    piece.marks[ev.xml_id + "_artic"] = ev.artic
                meas.events.append(ev)
                remaining -= ev.ql()
                prev_note = ev
            if prev_note is not None and prev_note.tie == "i" and m == n_measures - 1:
                prev_note.tie = None
            _assign_beams(meas, compound)
            n_beats = count if not compound else count // 3
            if rng.random() < p_dynamics:
                txt = rng.choice(DYNAMICS)
                did = ids("d")
                meas.dynam.append((1 + rng.randint(0, max(0, n_beats - 1)), txt, did))
                piece.marks[did] = "dyn_" + txt
            if n_beats >= 2 and rng.random() < p_hairpin:
                hid = ids("h")
                form = rng.choice(["cres", "dim"])
                meas.hairpins.append((1, f"0m+{n_beats}", form, hid))
                piece.marks[hid] = "crescendoHairpin" if form == "cres" else "diminuendoHairpin"
            notes_in = [e for e in meas.events if e.kind == "note"] if meas.drawn is None else []
            if len(notes_in) >= 2 and rng.random() < p_slur:
                a = rng.randint(0, len(notes_in) - 2)
                b = rng.randint(a + 1, min(len(notes_in) - 1, a + 4))
                sid = ids("s")
                meas.slurs.append((notes_in[a].xml_id, notes_in[b].xml_id, sid))
                piece.marks[sid] = "slur"
            part.measures.append(meas)
        for meas in part.measures:
            for ev in meas.events:
                pass
    for part in parts:
        flat = [(mi, ei, ev) for mi, meas in enumerate(part.measures) for ei, ev in enumerate(meas.events)]
        for k, (mi, ei, ev) in enumerate(flat):
            if ev.kind == "note" and ev.tie == "i":
                nxt = flat[k + 1][2] if k + 1 < len(flat) else None
                if nxt is None or nxt.kind != "note" or (nxt.step, nxt.octv, nxt.alter) != (ev.step, ev.octv, ev.alter):
                    ev.tie = None
                    if nxt is not None and nxt.tie == "t":
                        nxt.tie = None
    for part in parts:
        for meas in part.measures:
            for ev in meas.events:
                if ev.kind == "note" and ev.fermata:
                    piece.marks[ev.xml_id + "_fermata"] = "fermata"
    return piece


def _plan_stack(rng: random.Random, dur: int, caps: Dict[str, int], p_second: float) -> Optional[List[int]]:
    kmax = min(6, caps.get(chord_density(dur), 0))
    sizes = [k for k in STACK_SIZE_WEIGHTS if k <= kmax]
    if not sizes:
        return None
    size = rng.choices(sizes, weights=[STACK_SIZE_WEIGHTS[k] for k in sizes])[0]
    table = STACKS_WITH_SECOND if rng.random() < p_second else STACKS
    return list(rng.choice(table[size]))


def _stack_tones(rng: random.Random, deg: int, stack: Sequence[int], lo: int, key_alt: Dict[str, int],
                 measure_alt: Dict[Tuple[str, int], int], p_accidental: float) -> List[Tuple[str, int, int, Optional[str]]]:
    tones: List[Tuple[str, int, int, Optional[str]]] = []
    for s in stack:
        d = deg - s
        if d < lo:
            break
        step, octv = STEPS[d % 7], d // 7
        tones.append((step, octv, measure_alt.get((step, octv), key_alt[step]), None))
    if tones and rng.random() < p_accidental:
        k = rng.randrange(len(tones))
        step, octv, cur, _ = tones[k]
        allowed = [a for a in (-1, 0, 1) if a != cur and not (a == 1 and step in "EB") and not (a == -1 and step in "FC")]
        if allowed:
            new = rng.choice(allowed)
            tones[k] = (step, octv, new, {1: "s", -1: "f", 0: "n"}[new])
            measure_alt[(step, octv)] = new
    return tones


def layer2_bar(rng: random.Random, meas: MeasureEv, ids: _IdGen, lo: int, hi: int, key_alt: Dict[str, int],
               total: Fraction, caps: Dict[str, int]) -> NoteEv:
    """Two-layer bar: a whole-bar chord in layer 1, a half-bar rest and a bass note in layer 2."""
    half, whole = {Fraction(4): ((2, 0), (1, 0)), Fraction(2): ((4, 0), (2, 0))}[total]
    size = rng.choice([3, 3, 4, 4, 5])
    stack = _plan_stack(rng, whole[0], caps, 0.35) or [2, 4]
    stack = stack[: size - 1]
    top = rng.randint(min(hi, lo + stack[-1] + 2), hi)
    bass = max(lo, top - stack[-1] - rng.choice([5, 7, 7, 9]))
    tones = [(STEPS[d % 7], d // 7, key_alt[STEPS[d % 7]], None) for d in (top - s for s in stack)]
    bell = (STEPS[bass % 7], bass // 7, key_alt[STEPS[bass % 7]], None)

    def stack_ev(dur: Tuple[int, int], tie: Optional[str], extra) -> NoteEv:
        ev = NoteEv(kind="note", step=STEPS[top % 7], octv=top // 7, alter=key_alt[STEPS[top % 7]], dur=dur[0], dots=dur[1],
                    tie=tie, xml_id=ids("n"))
        ev.chord = tones + list(extra)
        return ev

    first, second = stack_ev(half, "i", []), stack_ev(half, "t", [bell])
    meas.events = [first, second]
    held = stack_ev(whole, None, [])
    rest = NoteEv(kind="rest", dur=half[0], dots=half[1], xml_id=ids("r"))
    bass_note = NoteEv(kind="note", step=bell[0], octv=bell[1], alter=bell[2], dur=half[0], dots=half[1], xml_id=ids("n"))
    meas.drawn = [[held], [rest, bass_note]]
    return second


def chord_page_piece(rng: random.Random, grand_staff_frac: float = 0.6, p_chord: float = 0.35, range_sp: float = CHORD_RANGE_SP,
                     chord_caps: Optional[Dict[str, int]] = None, p_layer2: float = 0.2, max_parts: int = 4, **kw) -> Piece:
    """A chord-page piece; staves 8-10 spacings apart so the crop's midpoint rule never cuts a head."""
    grand = rng.random() < grand_staff_frac
    n_parts = min(max_parts, rng.choice([2, 2, 2, 2, 3, 4]) if grand else rng.choice([1, 1, 1, 2, 2, 3, 4]))
    kw.setdefault("p_dynamics", rng.choice([0.2, 0.4, 0.6]))
    kw.setdefault("p_artic", rng.choice([0.05, 0.15, 0.3]))
    kw.setdefault("p_hairpin", rng.choice([0.05, 0.15, 0.3]))
    kw.setdefault("p_slur", rng.choice([0.0, 0.1, 0.2]))
    piece = random_piece(rng, n_parts=n_parts, n_measures=rng.randint(8, 36), grand_staff=grand, p_chord=p_chord,
                         chord_caps=chord_caps, range_sp=range_sp, p_layer2=p_layer2 if grand else 0.0, **kw)
    piece.spacing_staff = rng.choice([16, 18, 20])
    if grand:
        piece.staff_spacing = {1: rng.choice([16, 18, 20])}
    return piece


ORCHESTRA = ["Flute", "Oboe", "Clarinet in Bb", "Bassoon", "Horn in F", "Trumpet in Bb", "Timpani",
             "Violin I", "Violin II", "Viola", "Violoncello", "Contrabass"]


def random_symphony_piece(rng: random.Random, n_measures: int = 32, roster: Optional[Sequence[str]] = None,
                          p_tacet_part: float = 0.65, **kw) -> Piece:
    names = list(roster or ORCHESTRA)
    table = {i[0]: i for i in INSTRUMENTS}
    insts = [table[n] for n in names]
    kw.setdefault("p_clef_change", 0.0)
    kw.setdefault("p_repeat", 0.03)
    kw.setdefault("p_tempo", 0.6)
    piece = random_piece(rng, n_parts=len(insts), n_measures=n_measures, instruments=insts, **kw)
    piece.condensed = True
    ids = _IdGen()
    protected = {k for k, n in enumerate(names) if n in ("Violin I", "Violin")}
    for pi, part in enumerate(piece.parts):
        if pi in protected or rng.random() > p_tacet_part:
            continue
        n_spans = rng.choice([1, 1, 2, 2, 3])
        for _ in range(n_spans):
            L = rng.randint(3, max(4, n_measures // 3))
            start = rng.randint(1, max(1, n_measures - 2))
            for m in range(start, min(n_measures, start + L)):
                meas = part.measures[m]
                count, unit, _ = piece.meter
                for mm in range(m + 1):
                    tc = part.measures[mm].time_change
                    if tc is not None:
                        count, unit = tc[0], tc[1]
                for ev in meas.events:
                    for suffix in ("_artic", "_fermata"):
                        piece.marks.pop(ev.xml_id + suffix, None)
                for _, _, did in meas.dynam:
                    piece.marks.pop(did, None)
                for _, _, _, hid in meas.hairpins:
                    piece.marks.pop(hid, None)
                for _, _, sid in meas.slurs:
                    piece.marks.pop(sid, None)
                meas.events = [NoteEv(kind="mrest", mql=measure_ql(count, unit), xml_id=ids("mr"))]
                meas.dynam, meas.hairpins, meas.slurs = [], [], []
    for part in piece.parts:
        flat = [ev for meas in part.measures for ev in meas.events]
        for k, ev in enumerate(flat):
            nxt = flat[k + 1] if k + 1 < len(flat) else None
            if ev.kind == "note" and ev.tie in ("i", "m") and (nxt is None or nxt.kind != "note"):
                ev.tie = None if ev.tie == "i" else "t"
            if ev.kind == "note" and ev.tie in ("t", "m"):
                prv = flat[k - 1] if k > 0 else None
                if prv is None or prv.kind != "note":
                    ev.tie = None if ev.tie == "t" else "i"
    return piece


def _assign_beams(meas: MeasureEv, compound: bool) -> None:
    beat = Fraction(3, 2) if compound else Fraction(1)
    pos = Fraction(0)
    group: List[NoteEv] = []
    group_start_beat = None
    bid = 0

    def flush():
        nonlocal group, bid
        if len(group) >= 2:
            bid += 1
            for e in group:
                e.beam = bid
        group = []

    for ev in meas.events:
        if ev.kind == "grace":
            continue
        beat_idx = pos // beat
        if ev.kind == "note" and ev.dur >= 8:
            if group and beat_idx != group_start_beat:
                flush()
            if not group:
                group_start_beat = beat_idx
            group.append(ev)
        else:
            flush()
        pos += ev.ql()
    flush()


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def piece_to_mei(piece: Piece, labels: bool = True, bracket: bool = True, header: Optional[str] = None) -> str:
    count, unit, sym = piece.meter
    ks = f'{abs(piece.fifths)}{"s" if piece.fifths > 0 else "f"}' if piece.fifths else "0"
    meter_attr = f'meter.count="{count}" meter.unit="{unit}"' + (f' meter.sym="{sym}"' if sym else "")
    if piece.continuation:
        meter_attr += ' meter.form="invis"'
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<mei xmlns="http://www.music-encoding.org/ns/mei" meiversion="4.0.0">',
           '<meiHead><fileDesc><titleStmt><title/></titleStmt><pubStmt/></fileDesc></meiHead>',
           '<music><body><mdiv><score>',
           f'<scoreDef {meter_attr} key.sig="{ks}"' + (' optimize="true"' if piece.condensed else "") + '>']
    if header:
        out.append(f'<pgHead><rend halign="left" valign="top" fontsize="large">{_esc(header)}</rend></pgHead>')
    braced = {a for a, _ in piece.braces} | {b for _, b in piece.braces}
    outer_bracket = bracket and len(piece.parts) > 1 and len(braced) < len(piece.parts)
    grp = '<staffGrp' + (' symbol="bracket" bar.thru="true"' if outer_bracket else "") + '>'
    out.append(grp)
    brace_start = {a: b for a, b in piece.braces}
    brace_end = {b for _, b in piece.braces}
    for i, part in enumerate(piece.parts):
        if i in brace_start:
            lab = f"<label>{_esc(part.name)}</label><labelAbbr>{_esc(part.abbr)}</labelAbbr>" if labels else ""
            out.append(f'<staffGrp symbol="brace" bar.thru="true">{lab}')
        lab = f"<label>{_esc(part.name)}</label><labelAbbr>{_esc(part.abbr)}</labelAbbr>" if (labels and i not in braced) else ""
        gap = f' spacing="{piece.staff_spacing[i]}"' if i in piece.staff_spacing else ""
        out.append(f'<staffDef n="{i+1}" lines="5" clef.shape="{part.clef[0]}" clef.line="{part.clef[1]}"{gap}>{lab}</staffDef>')
        if i in brace_end:
            out.append('</staffGrp>')
    out.append("</staffGrp></scoreDef><section>")
    for m in range(piece.n_measures):
        m0 = piece.parts[0].measures[m]
        sd = []
        if m0.key_change is not None:
            k = m0.key_change
            sd.append(f'key.sig="{abs(k)}{"s" if k > 0 else "f"}"' if k else 'key.sig="0"')
        if m0.time_change is not None:
            c, u, s = m0.time_change
            sd.append(f'meter.count="{c}" meter.unit="{u}"' + (f' meter.sym="{s}"' if s else ""))
        if sd:
            out.append(f'<scoreDef {" ".join(sd)}/>')
        out.append(f'<measure n="{m+piece.start_measure}" xml:id="m{m+1}" right="{m0.right}">')
        if m == 0 and piece.tempo_text:
            txt = piece.tempo_text
            if txt.startswith("q ="):
                txt = txt.replace("q =", "<rend fontname=\"VerovioText\">&#xE1D5;</rend> =")
            out.append(f'<tempo xml:id="tempo1" staff="1" tstamp="1" place="above">{txt}</tempo>')
        for pi, part in enumerate(piece.parts):
            meas = part.measures[m]
            out.append(f'<staff n="{pi+1}">')
            for li, layer in enumerate(meas.drawn if meas.drawn is not None else [meas.events]):
                out.append(f'<layer n="{li+1}">')
                open_beam = 0
                for ei, ev in enumerate(layer):
                    if li == 0 and meas.clef_change is not None and meas.clef_change[0] == ei:
                        out.append(f'<clef shape="{meas.clef_change[1]}" line="{meas.clef_change[2]}"/>')
                    if open_beam and ev.beam != open_beam:
                        out.append("</beam>")
                        open_beam = 0
                    if ev.beam and ev.beam != open_beam:
                        out.append("<beam>")
                        open_beam = ev.beam
                    out.append(_event_xml(ev))
                if open_beam:
                    out.append("</beam>")
                out.append("</layer>")
            out.append("</staff>")
            for ts, txt, did in meas.dynam:
                out.append(f'<dynam xml:id="{did}" staff="{pi+1}" tstamp="{ts}" place="below">{txt}</dynam>')
            for ts, ts2, form, hid in meas.hairpins:
                out.append(f'<hairpin xml:id="{hid}" staff="{pi+1}" tstamp="{ts}" tstamp2="{ts2}" form="{form}" place="below"/>')
            for a, b, sid in meas.slurs:
                out.append(f'<slur xml:id="{sid}" staff="{pi+1}" startid="#{a}" endid="#{b}"/>')
        out.append("</measure>")
    out.append("</section></score></mdiv></body></music></mei>")
    return "\n".join(out)


def _event_xml(ev: NoteEv) -> str:
    if ev.kind == "mrest":
        return f'<mRest xml:id="{ev.xml_id}"/>'
    if ev.kind == "multirest":
        return f'<multiRest xml:id="{ev.xml_id}" num="{ev.num}"/>'
    dots = f' dots="{ev.dots}"' if ev.dots else ""
    ferm = ' fermata="above"' if ev.fermata else ""
    if ev.kind == "rest":
        return f'<rest xml:id="{ev.xml_id}" dur="{ev.dur}"{dots}{ferm}/>'
    accid = f' accid="{ev.accid}"' if ev.accid else ""
    tie = f' tie="{ev.tie}"' if ev.tie else ""
    grace = ' grace="acc"' if ev.kind == "grace" else ""
    artic = f' artic="{ev.artic}"' if ev.artic else ""
    if ev.kind == "note" and ev.chord:
        tones = "".join(f'<note xml:id="{tone_id(ev.xml_id, k)}" pname="{s.lower()}" oct="{o}"' + (f' accid="{ac}"' if ac else "") + "/>"
                        for k, (s, o, _, ac) in enumerate(ev.chord))
        return (f'<chord xml:id="{ev.xml_id}ch" dur="{ev.dur}"{dots}{tie}{artic}{ferm}>'
                f'<note xml:id="{ev.xml_id}" pname="{ev.step.lower()}" oct="{ev.octv}"{accid}/>{tones}</chord>')
    return (f'<note xml:id="{ev.xml_id}" pname="{ev.step.lower()}" oct="{ev.octv}" dur="{ev.dur}"'
            f'{dots}{accid}{tie}{grace}{artic}{ferm}/>')


_TK = None


def _toolkit():
    global _TK
    if _TK is None:
        import verovio
        _TK = verovio.toolkit()
    return _TK


_TEXT_RE = re.compile(r"<text[^>]*>.*?</text>", re.S)
_TSPAN_FS_RE = re.compile(r'<tspan[^>]*font-size="(\d+)px"')


def _fix_text(svg: str) -> str:
    """resvg mis-places Verovio's <text font-size="0px"> + sized <tspan>; hoist the size."""
    def repl(m):
        block = m.group(0)
        fs = _TSPAN_FS_RE.search(block)
        if fs:
            block = block.replace('font-size="0px"', f'font-size="{fs.group(1)}px"', 1)
        return block
    return _TEXT_RE.sub(repl, svg)


def _rasterize(svg: str, zoom: float) -> np.ndarray:
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_string=_fix_text(svg), zoom=zoom, background="#ffffff")
    arr = cv2.imdecode(np.frombuffer(bytes(png), np.uint8), cv2.IMREAD_GRAYSCALE)
    return arr


_NS = {"svg": "http://www.w3.org/2000/svg"}
_TRANSLATE_RE = re.compile(r"translate\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)")


def _cls(el) -> List[str]:
    return (el.get("class") or "").split()


def _parse_svg(svg: str, px_per_unit: float) -> Dict:
    root = ET.fromstring(svg)
    out = {"systems": [], "boxes": [], "labels": []}

    def walk(el, tx, ty, ctx):
        m = _TRANSLATE_RE.search(el.get("transform", "") or "")
        if m and el.tag.endswith("}g"):
            tx, ty = tx + float(m.group(1)), ty + float(m.group(2))
        cls = _cls(el)
        tag = el.tag.split("}")[-1]
        if tag == "g" and "system" in cls and "systemMilestone" not in cls:
            ctx = dict(ctx); ctx["system"] = {"measures": [], "staves": {}}
            out["systems"].append(ctx["system"])
        if tag == "g" and "measure" in cls and "bounding-box" not in cls and ctx.get("system") is not None:
            ctx = dict(ctx); ctx["measure"] = el.get("data-n")
            ctx["system"]["measures"].append(el.get("data-n"))
        if tag == "g" and "staff" in cls and "bounding-box" not in cls and ctx.get("system") is not None:
            n = int(el.get("data-n") or 0)
            ys, xs = [], []
            for p in el.findall("svg:path", _NS):
                d = p.get("d", "")
                mm = re.match(r"M\s*([-\d.]+)\s+([-\d.]+)\s+L\s*([-\d.]+)\s+([-\d.]+)", d)
                if mm:
                    x1, y1, x2, y2 = map(float, mm.groups())
                    if abs(y1 - y2) < 1:
                        ys.append((y1 + ty) * px_per_unit)
                        xs += [(x1 + tx) * px_per_unit, (x2 + tx) * px_per_unit]
            if len(ys) >= 5:
                st = ctx["system"]["staves"].setdefault(n, {"lines": [], "x0": 1e9, "x1": -1e9, "measures": []})
                st["lines"].append(sorted(ys)[:5])
                st["x0"] = min(st["x0"], min(xs)); st["x1"] = max(st["x1"], max(xs))
                st["measures"].append(ctx.get("measure"))
        if tag == "g" and "bounding-box" in cls:
            rect = el.find("svg:rect", _NS)
            if rect is not None and len(cls) >= 2:
                kind = cls[0]
                x, y = float(rect.get("x")) + tx, float(rect.get("y")) + ty
                w, h = float(rect.get("width")), float(rect.get("height"))
                el_id = (el.get("id") or "")[5:]  # strip "bbox-"
                out["boxes"].append({"kind": kind, "id": el_id, "box": [x * px_per_unit, y * px_per_unit,
                                                                        (x + w) * px_per_unit, (y + h) * px_per_unit],
                                     "staff": ctx.get("staff_n")})
            return
        if tag == "g" and "label" in cls or "labelAbbr" in cls:
            txt = "".join(el.itertext()).strip()
            rect = None
            for bb in el.iter():
                if bb.tag.endswith("}rect"):
                    rect = bb
                    break
            if txt and rect is not None:
                x, y = float(rect.get("x")) + tx, float(rect.get("y")) + ty
                w, h = float(rect.get("width")), float(rect.get("height"))
                out["labels"].append({"text": txt, "box": [x * px_per_unit, y * px_per_unit, (x + w) * px_per_unit, (y + h) * px_per_unit]})
        if tag == "g" and "staff" in cls and "bounding-box" not in cls:
            ctx = dict(ctx); ctx["staff_n"] = int(el.get("data-n") or 0)
        for ch in el:
            walk(ch, tx, ty, ctx)

    walk(root, 0.0, 0.0, {})
    out["systems"] = [sd for sd in out["systems"] if sd["measures"] and sd["staves"]]
    for sysd in out["systems"]:
        for n, st in sysd["staves"].items():
            arr = np.array(st["lines"])
            st["lines"] = [float(v) for v in np.median(arr, axis=0)]
            st["spacing"] = float(np.mean(np.diff(st["lines"])))
    return out


def _base_options(scale: int, page_w: int, page_h: int, incipit: bool) -> Dict:
    opts = {
        "pageWidth": page_w, "pageHeight": page_h, "scale": scale, "footer": "none", "header": "none",
        "svgBoundingBoxes": True, "svgAdditionalAttribute": ["staff@n", "measure@n"], "svgViewBox": False,
        "pageMarginLeft": 50, "pageMarginRight": 50, "pageMarginTop": 50, "pageMarginBottom": 50,
        "adjustPageHeight": incipit, "breaks": "none" if incipit else "auto", "justifyVertically": False,
        "spacingStaff": 8, "spacingSystem": 6,
    }
    return opts


def part_piece(piece: Piece, part_index: int) -> Piece:
    return Piece(parts=[piece.parts[part_index]], fifths=piece.fifths, meter=piece.meter, n_measures=piece.n_measures,
                 marks=piece.marks, tempo_text=piece.tempo_text, tempo_bpm=piece.tempo_bpm)


def render_part_sheets(piece: Piece, px_per_unit: float = 0.11, header: bool = True, **kw) -> List[List[Dict]]:
    """Render every part as its own sheet(s): per part, the page dicts of ``render_pages``."""
    sheets = []
    for i, part in enumerate(piece.parts):
        sheets.append(render_pages(part_piece(piece, i), px_per_unit=px_per_unit, labels=False,
                                   header=part.name if header else None, **kw))
    return sheets


def glyph_table(piece: Piece) -> Dict[str, Dict]:
    table: Dict[str, Dict] = {}
    for part in piece.parts:
        for mi, meas in enumerate(part.measures):
            for li, layer in enumerate(meas.drawn if meas.drawn is not None else [meas.events]):
                for ev in layer:
                    if ev.kind not in ("note", "grace", "rest"):
                        continue
                    base = {"dur": DUR_NAME[ev.dur] + "." * ev.dots, "layer": li + 1, "measure": mi + 1}
                    if ev.kind == "rest":
                        table[ev.xml_id] = dict(base, rest=True)
                        continue
                    table[ev.xml_id] = dict(base, pitch=pitch_name(ev.step, ev.alter, ev.octv), main=True, grace=ev.kind == "grace")
                    for k, (s, o, a, _) in enumerate(ev.chord):
                        table[tone_id(ev.xml_id, k)] = dict(base, pitch=pitch_name(s, a, o), main=False, grace=False)
    return table


def attach_heads(staves: List[Dict], boxes: List[Dict], glyphs: Dict[str, Dict]) -> None:
    by_part: Dict[int, List[Dict]] = {}
    for s in staves:
        by_part.setdefault(s["part"], []).append(s)
    for b in boxes:
        info = glyphs.get(b["id"]) if b["kind"] in ("note", "rest") else None
        if info is None or b.get("staff") is None or (b["staff"] - 1) not in by_part:
            continue
        x0, y0, x1, y1 = b["box"]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        staff = min(by_part[b["staff"] - 1], key=lambda s: abs((s["lines"][0] + s["lines"][-1]) / 2.0 - cy))
        rec = {"id": b["id"], "dur": info["dur"], "layer": info["layer"], "measure": info["measure"],
               "x": round(cx, 1), "y": round(cy, 1)}
        if info.get("rest"):
            staff["rests"].append(rec)
        else:
            rec.update(pitch=info["pitch"], main=info["main"], grace=info["grace"], box=[round(v, 1) for v in b["box"]])
            staff["heads"].append(rec)
    for s in staves:
        s["heads"].sort(key=lambda h: (h["x"], h["y"]))
        s["rests"].sort(key=lambda r: (r["x"], r["y"]))


def render_pages(piece: Piece, px_per_unit: float = 0.11, scale: int = 40, page_w: int = 2100, page_h: int = 2970,
                 labels: bool = True, font: Optional[str] = None, header: Optional[str] = None) -> List[Dict]:
    """Render all pages; each is a dict with image, staves, boxes (markings), labels and page."""
    tk = _toolkit()
    opts = _base_options(scale, page_w, page_h, incipit=False)
    if font:
        opts["font"] = font
    if header:
        opts["header"] = "encoded"
    if piece.spacing_staff is not None:
        opts["spacingStaff"] = int(piece.spacing_staff)
    opts["condense"] = "encoded" if piece.condensed else "auto"
    opts["condenseFirstPage"] = bool(piece.condensed)
    tk.setOptions(opts)
    glyphs = glyph_table(piece)
    mei = piece_to_mei(piece, labels=labels, header=header)
    if not tk.loadData(mei):
        raise RuntimeError("verovio could not load MEI")
    zoom = px_per_unit / (scale / 1000.0)
    pages = []
    state = [{"clef": p.clef, "fifths": piece.fifths, "meter": piece.meter} for p in piece.parts]
    first_system = True
    for pg in range(1, tk.getPageCount() + 1):
        svg = tk.renderToSVG(pg)
        img = _rasterize(svg, zoom)
        parsed = _parse_svg(svg, px_per_unit)
        staves = []
        for si, sysd in enumerate(parsed["systems"]):
            measures = [int(m) for m in sysd["measures"] if m]
            if not measures:
                continue
            for n, st in sorted(sysd["staves"].items()):
                pi = n - 1
                part = piece.parts[pi]
                toks: List[str] = []
                first_meas = part.measures[measures[0] - 1]
                cur = state[pi]
                if first_meas.key_change is not None:
                    cur["fifths"] = first_meas.key_change
                if first_meas.time_change is not None:
                    cur["meter"] = first_meas.time_change
                toks.append(f"clef-{cur['clef'][0]}{cur['clef'][1]}")
                if cur["fifths"] != 0:
                    toks.append(f"keySignature-{MAJOR_NAME[cur['fifths']]}")
                if first_system or first_meas.time_change is not None:
                    toks.append(time_token(*cur["meter"]))
                for k, mnum in enumerate(measures):
                    meas = part.measures[mnum - 1]
                    toks += meas.tokens(include_changes=(k > 0))
                    if meas.clef_change is not None:
                        cur["clef"] = (meas.clef_change[1], meas.clef_change[2])
                    if k > 0:
                        if meas.key_change is not None:
                            cur["fifths"] = meas.key_change
                        if meas.time_change is not None:
                            cur["meter"] = meas.time_change
                staves.append({"part": pi, "system": si, "lines": st["lines"], "spacing": st["spacing"],
                               "x0": st["x0"], "x1": st["x1"], "tokens": toks, "measures": measures, "heads": [], "rests": []})
            visible = {n - 1 for n in sysd["staves"]}
            for pi, part in enumerate(piece.parts):
                if pi in visible:
                    continue
                cur = state[pi]
                for mnum in measures:
                    meas = part.measures[mnum - 1]
                    if meas.key_change is not None:
                        cur["fifths"] = meas.key_change
                    if meas.time_change is not None:
                        cur["meter"] = meas.time_change
                    if meas.clef_change is not None:
                        cur["clef"] = (meas.clef_change[1], meas.clef_change[2])
            first_system = False
        attach_heads(staves, parsed["boxes"], glyphs)
        boxes = []
        for b in parsed["boxes"]:
            cls = None
            if b["kind"] == "dynam":
                cls = piece.marks.get(b["id"])
            elif b["kind"] == "hairpin":
                cls = piece.marks.get(b["id"])
            elif b["kind"] == "slur":
                cls = "slur"
            elif b["kind"] == "tie":
                cls = "tie"
            elif b["kind"] == "fermata":
                cls = "fermata"
            elif b["kind"] == "artic":
                cls = None
            if cls:
                boxes.append({"cls": cls, "box": b["box"], "id": b["id"]})
        # the artic gets its own id from Verovio, so each box is matched to the nearest note that has one
        artic_boxes = [b for b in parsed["boxes"] if b["kind"] == "artic"]
        if artic_boxes:
            note_boxes = {b["id"]: b["box"] for b in parsed["boxes"] if b["kind"] == "note"}
            artic_notes = [(nid[:-6], cls) for nid, cls in piece.marks.items() if nid.endswith("_artic")]
            for ab in artic_boxes:
                ax, ay = (ab["box"][0] + ab["box"][2]) / 2, (ab["box"][1] + ab["box"][3]) / 2
                best, best_d = None, 1e18
                for nid, cls in artic_notes:
                    nb = note_boxes.get(nid)
                    if nb is None:
                        continue
                    nx = (nb[0] + nb[2]) / 2
                    ny = (nb[1] + nb[3]) / 2
                    d = (nx - ax) ** 2 + 0.1 * (ny - ay) ** 2
                    if d < best_d:
                        best, best_d = cls, d
                if best is not None:
                    boxes.append({"cls": {"acc": "accent", "stacc": "staccato", "ten": "tenuto", "marc": "marcato",
                                          "stacciss": "staccatissimo"}[best], "box": ab["box"], "id": ab["id"]})
        pages.append({"image": img, "staves": staves, "boxes": boxes, "labels": parsed["labels"], "page": pg})
    return pages


def render_incipit(piece: Piece, px_per_unit: float = 0.11, scale: int = 40, page_w: int = 6000) -> Tuple[np.ndarray, List[str], Dict]:
    """Single part, single system (PRIMUS style). Returns (image, tokens, extras)."""
    assert len(piece.parts) == 1
    tk = _toolkit()
    tk.setOptions(_base_options(scale, page_w, 2970, incipit=True))
    mei = piece_to_mei(piece, labels=False)
    if not tk.loadData(mei):
        raise RuntimeError("verovio could not load MEI")
    zoom = px_per_unit / (scale / 1000.0)
    svg = tk.renderToSVG(1)
    img = _rasterize(svg, zoom)
    parsed = _parse_svg(svg, px_per_unit)
    part = piece.parts[0]
    toks = [f"clef-{part.clef[0]}{part.clef[1]}"]
    if piece.fifths != 0:
        toks.append(f"keySignature-{MAJOR_NAME[piece.fifths]}")
    if not piece.continuation:
        toks.append(time_token(*piece.meter))
    for k, meas in enumerate(part.measures):
        toks += meas.tokens(include_changes=True)
    staff = None
    if parsed["systems"] and parsed["systems"][0]["staves"]:
        staff = list(parsed["systems"][0]["staves"].values())[0]
    return img, toks, {"staff": staff, "boxes": parsed["boxes"], "n_systems": len(parsed["systems"])}


def crop_incipit(img: np.ndarray, staff: Optional[Dict], rng: random.Random, margin_mult=(1.0, 2.0)) -> np.ndarray:
    h, w = img.shape
    ink_rows = np.nonzero((img < 128).sum(axis=1) > 0)[0]
    ink_cols = np.nonzero((img < 128).sum(axis=0) > 0)[0]
    if len(ink_rows) == 0:
        return img
    top, bot = ink_rows.min(), ink_rows.max()
    left, right = ink_cols.min(), ink_cols.max()
    if staff:
        sp = staff["spacing"]
        m = rng.uniform(*margin_mult) * sp
        top = min(top, staff["lines"][0] - m)
        bot = max(bot, staff["lines"][-1] + m)
    pad = int(0.3 * (staff["spacing"] if staff else 10))
    y0, y1 = int(max(0, top - pad)), int(min(h, bot + pad + 1))
    x0, x1 = int(max(0, left - pad)), int(min(w, right + pad + 1))
    if staff:
        # start past Verovio's system start line, which PRIMUS images do not have
        x0 = int(max(x0, staff["x0"] + 0.6 * staff["spacing"]))
        x1 = int(min(w, max(x1, staff["x1"] + 0.15 * staff["spacing"])))
    return img[y0:y1, x0:x1]


def main(argv=None):
    import argparse
    import json
    import os
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-pages", type=int, default=5)
    ap.add_argument("--n-incipits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-parts", type=int, default=4)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    meta = []
    for i in range(args.n_incipits):
        piece = random_piece(rng, n_parts=1, n_measures=rng.randint(3, 10))
        img, toks, extra = render_incipit(piece, px_per_unit=rng.uniform(0.09, 0.13))
        img = crop_incipit(img, extra["staff"], rng)
        cv2.imwrite(os.path.join(args.out, f"incipit_{i:04d}.png"), img)
        meta.append({"file": f"incipit_{i:04d}.png", "tokens": toks})
    for i in range(args.n_pages):
        n_parts = rng.randint(1, args.max_parts)
        piece = random_piece(rng, n_parts=n_parts, n_measures=rng.randint(12, 40))
        pages = render_pages(piece, px_per_unit=rng.uniform(0.09, 0.13))
        for pg in pages:
            fn = f"page_{i:04d}_{pg['page']}.png"
            cv2.imwrite(os.path.join(args.out, fn), pg["image"])
            meta.append({"file": fn, "staves": pg["staves"], "boxes": pg["boxes"], "labels": pg["labels"],
                         "parts": [{"name": p.name, "program": p.program, "transpose": p.transpose} for p in piece.parts]})
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"wrote {len(meta)} items to {args.out}")


if __name__ == "__main__":
    main()
