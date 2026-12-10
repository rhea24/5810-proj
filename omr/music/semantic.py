"""Parsing of PRIMUS-style *semantic* token sequences into music events."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

DURATIONS: Dict[str, Fraction] = {
    "quadruple_whole": Fraction(16), "double_whole": Fraction(8), "whole": Fraction(4), "half": Fraction(2),
    "quarter": Fraction(1), "eighth": Fraction(1, 2), "sixteenth": Fraction(1, 4),
    "thirty_second": Fraction(1, 8), "sixty_fourth": Fraction(1, 16),
    "hundred_twenty_eighth": Fraction(1, 32), "two_hundred_fifty_sixth": Fraction(1, 64),
}
STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
PITCH_RE = re.compile(r"^([A-Ga-g])(#{1,3}|b{1,3}|n)?(-?\d+)$")

KEY_FIFTHS = {  # number of sharps (negative = flats)
    "CM": 0, "GM": 1, "DM": 2, "AM": 3, "EM": 4, "BM": 5, "F#M": 6, "C#M": 7,
    "FM": -1, "BbM": -2, "EbM": -3, "AbM": -4, "DbM": -5, "GbM": -6, "CbM": -7,
    "Am": 0, "Em": 1, "Bm": 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
    "Dm": -1, "Gm": -2, "Cm": -3, "Fm": -4, "Bbm": -5, "Ebm": -6, "Abm": -7,
}

DYNAMIC_VELOCITY = {
    "ppppp": 10, "pppp": 16, "ppp": 24, "pp": 36, "p": 50, "mp": 62, "mf": 74,
    "f": 88, "ff": 102, "fff": 114, "ffff": 122, "fffff": 127,
    "sfz": 105, "sf": 100, "fz": 100, "sffz": 112, "fp": 90, "rf": 95, "rfz": 100, "sfp": 95,
}


@dataclass
class Event:
    kind: str
    token: str
    pitch: Optional[str] = None
    midi: Optional[int] = None
    duration: Optional[Fraction] = None   # in quarter notes
    dots: int = 0
    fermata: bool = False
    clef: Optional[str] = None
    key: Optional[str] = None
    fifths: Optional[int] = None
    time_num: Optional[int] = None
    time_den: Optional[int] = None
    value: Optional[str] = None
    count: Optional[int] = None
    extra: dict = field(default_factory=dict)


def pitch_to_midi(pitch: str) -> Optional[int]:
    m = PITCH_RE.match(pitch)
    if not m:
        return None
    step, acc, octv = m.group(1).upper(), m.group(2) or "", int(m.group(3))
    alter = acc.count("#") - acc.count("b")
    return (octv + 1) * 12 + STEP_TO_SEMITONE[step] + alter


def midi_to_pitch(midi: int, prefer_flats: bool = False) -> str:
    names_sharp = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    names_flat = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
    names = names_flat if prefer_flats else names_sharp
    return f"{names[midi % 12]}{midi // 12 - 1}"


def parse_duration(dur: str):
    dots = len(dur) - len(dur.rstrip("."))
    base = dur.rstrip(".")
    if base not in DURATIONS:
        return None, dots
    d = DURATIONS[base]
    total = d
    add = d
    for _ in range(dots):
        add /= 2
        total += add
    return total, dots


def parse_token(tok: str) -> Event:
    tok = tok.strip().rstrip("~")      # "~" marks a note split by the bar synchroniser
    if tok.startswith("note-") or tok.startswith("gracenote-"):
        kind = "gracenote" if tok.startswith("gracenote-") else "note"
        body = tok.split("-", 1)[1]
        fermata = body.endswith("_fermata")
        if fermata:
            body = body[: -len("_fermata")]
        if "_" in body:
            pitch, dur = body.split("_", 1)
        else:
            pitch, dur = body, "quarter"
        d, dots = parse_duration(dur)
        return Event(kind=kind, token=tok, pitch=pitch, midi=pitch_to_midi(pitch), duration=d, dots=dots, fermata=fermata)
    if tok.startswith("chord-"):
        pitch = tok[len("chord-"):].split("_", 1)[0]
        return Event(kind="chord", token=tok, pitch=pitch, midi=pitch_to_midi(pitch))
    if tok.startswith("rest-"):
        body = tok[5:]
        fermata = body.endswith("_fermata")
        if fermata:
            body = body[: -len("_fermata")]
        d, dots = parse_duration(body)
        return Event(kind="rest", token=tok, duration=d, dots=dots, fermata=fermata)
    if tok.startswith("multirest-"):
        try:
            n = int(tok.split("-", 1)[1])
        except ValueError:
            n = 1
        return Event(kind="multirest", token=tok, count=n)
    if tok.startswith("clef-"):
        return Event(kind="clef", token=tok, clef=tok[5:])
    if tok.startswith("keySignature-"):
        k = tok.split("-", 1)[1]
        return Event(kind="key", token=tok, key=k, fifths=KEY_FIFTHS.get(k))
    if tok.startswith("timeSignature-"):
        v = tok.split("-", 1)[1]
        ev = Event(kind="time", token=tok, value=v)
        if v == "C":
            ev.time_num, ev.time_den = 4, 4
        elif v in ("C/", "C|"):
            ev.time_num, ev.time_den = 2, 2
        elif "/" in v:
            a, b = v.split("/", 1)
            try:
                ev.time_num, ev.time_den = int(a), int(b)
            except ValueError:
                pass
        else:
            try:
                ev.time_num, ev.time_den = int(v), 4
            except ValueError:
                pass
        return ev
    if tok == "barline":
        return Event(kind="barline", token=tok, value="single")
    if tok.startswith("barline-"):
        return Event(kind="barline", token=tok, value=tok.split("-", 1)[1])
    if tok == "tie":
        return Event(kind="tie", token=tok)
    if tok.startswith("dynamic-"):
        return Event(kind="dynamic", token=tok, value=tok.split("-", 1)[1])
    if tok in ("cresc-start", "cresc-end", "dim-start", "dim-end"):
        return Event(kind="hairpin", token=tok, value=tok)
    if tok.startswith("artic-"):
        return Event(kind="artic", token=tok, value=tok.split("-", 1)[1])
    if tok.startswith("tempo-"):
        try:
            return Event(kind="tempo", token=tok, count=int(tok.split("-", 1)[1]))
        except ValueError:
            pass
    if tok.startswith("tuplet-start-"):
        try:
            return Event(kind="tuplet", token=tok, value="start", count=int(tok.rsplit("-", 1)[1]))
        except ValueError:
            return Event(kind="tuplet", token=tok, value="start", count=3)
    if tok == "tuplet-end":
        return Event(kind="tuplet", token=tok, value="end")
    if tok.startswith("ottava-start-"):
        try:
            n = int(tok[len("ottava-start-"):])
        except ValueError:
            n = 8
        semis = {8: 12, 15: 24, -8: -12, -15: -24}.get(n, 12)
        return Event(kind="ottava", token=tok, value="start", count=semis)
    if tok == "ottava-end":
        return Event(kind="ottava", token=tok, value="end")
    if tok.startswith("ornament-") or tok == "tremolo":
        return Event(kind="ornament", token=tok, value=tok.split("-", 1)[1] if "-" in tok else tok)
    if tok.startswith("volta-start-"):
        try:
            return Event(kind="volta", token=tok, value="start", count=int(tok.rsplit("-", 1)[1]))
        except ValueError:
            return Event(kind="volta", token=tok, value="start", count=1)
    if tok in ("pedal-down", "pedal-up"):
        return Event(kind="pedal", token=tok, value=tok.split("-", 1)[1])
    if tok in ("slur-start", "slur-end"):
        return Event(kind="slur", token=tok, value=tok.split("-", 1)[1])
    return Event(kind="unknown", token=tok)


CHORD_BARRIERS = ("rest", "multirest", "gracenote", "barline")


def fold_chords(events: Sequence[Event]) -> int:
    """Fold chord tones into their note's ``extra["chord"]``; returns the orphan count."""
    orphans = 0
    anchor: Optional[Event] = None
    for ev in events:
        if ev.kind == "note":
            anchor = ev
        elif ev.kind in CHORD_BARRIERS:
            anchor = None
        elif ev.kind == "chord":
            if ev.extra.get("folded") or ev.extra.get("orphan"):
                continue
            if anchor is None or ev.midi is None:
                ev.extra["orphan"] = True
                orphans += 1
                continue
            tones = list(anchor.extra.get("chord") or [])
            if ev.midi != anchor.midi and ev.midi not in tones:
                tones.append(ev.midi)
            anchor.extra["chord"] = tones
            ev.extra["folded"] = True
    return orphans


def drop_midbar_key_changes(events: Sequence[Event]) -> Tuple[List[Event], int]:
    """Drop key signatures read mid-bar (misread accidentals): (remaining events, number dropped)."""
    out: List[Event] = []
    dropped = 0
    sounded = False
    for ev in events:
        if ev.kind in ("barline", "multirest"):
            sounded = False
        elif ev.kind in ("note", "rest", "gracenote", "chord"):
            sounded = True
        elif ev.kind == "key" and sounded:
            dropped += 1
            continue
        out.append(ev)
    return out, dropped


def parse_sequence(tokens: Sequence[str], origins: Optional[Sequence] = None, guard_keys: bool = False) -> List[Event]:
    """One Event per token; ``origins`` gives each token's ``(page, staff, token index)`` or None."""
    events = [parse_token(t) for t in tokens]
    if origins is not None:
        for e, o in zip(events, origins):
            if o is not None:
                e.extra["origin"] = tuple(o)
    fold_chords(events)
    if guard_keys:
        events, _ = drop_midbar_key_changes(events)
    return events


MAJOR_SCALE = [0, 2, 4, 5, 7, 9, 11]


def key_scale_pitch_classes(fifths: int) -> set:
    tonic = (fifths * 7) % 12
    return {(tonic + d) % 12 for d in MAJOR_SCALE}


def diatonic_neighbor(midi: int, fifths: int, up: bool = True) -> int:
    pcs = key_scale_pitch_classes(fifths)
    step = 1 if up else -1
    for k in (1, 2):
        if (midi + step * k) % 12 in pcs:
            return midi + step * k
    return midi + step * 2


def measure_length(time_num: Optional[int], time_den: Optional[int]) -> Fraction:
    if not time_num or not time_den:
        return Fraction(4)
    return Fraction(4 * time_num, time_den)


def summarize(events: Sequence[Event]) -> Dict[str, object]:
    clefs = [e.clef for e in events if e.kind == "clef"]
    keys = [e.key for e in events if e.kind == "key"]
    times = [e.value for e in events if e.kind == "time"]
    notes = [e for e in events if e.kind in ("note", "gracenote")]
    chords = [e for e in events if e.kind == "chord"]
    return {
        "clefs": clefs, "keys": keys, "times": times,
        "n_notes": len(notes), "n_rests": sum(e.kind == "rest" for e in events),
        "n_measures": sum(e.kind == "barline" for e in events),
        "key_changes": max(0, len(keys) - 1),
        "n_chord_tones": len(chords), "n_chord_orphans": sum(bool(e.extra.get("orphan")) for e in chords),
    }
