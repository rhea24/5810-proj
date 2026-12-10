"""Music events to MIDI."""
from __future__ import annotations

import os

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .semantic import DYNAMIC_VELOCITY, Event, diatonic_neighbor, fold_chords, measure_length, parse_sequence

GRACE_LEN = Fraction(1, 8)       # quarter notes stolen by each grace note
FERMATA_MULT = Fraction(9, 5)
TUPLET_RATIOS = {2: Fraction(3, 2), 3: Fraction(2, 3), 4: Fraction(3, 4), 5: Fraction(4, 5), 6: Fraction(2, 3),
                 7: Fraction(4, 7), 9: Fraction(8, 9)}
ORNAMENT_SUBDIV = Fraction(1, 8)


class NoteList(list):
    """list of NoteOut with score metadata collected while rendering (all times in quarter notes)."""
    pedal: List[Tuple[Fraction, int]] = []
    barlines: List[Fraction] = []
    meters: List[Tuple[Fraction, int, int]] = []
    keys: List[Tuple[Fraction, int]] = []
    fermatas: List[Tuple[Fraction, Fraction]] = []
    hairpins: List[Tuple[Fraction, Fraction, str]] = []
    markers: List[Tuple[Fraction, str]] = []
    dynamics: List[Tuple[Fraction, str]] = []
    rests: List[Tuple[Fraction, Fraction, bool]] = []


@dataclass
class NoteOut:
    midi: int
    start: Fraction                # quarter notes
    duration: Fraction
    velocity: int = 80
    staccato: bool = False
    tenuto: bool = False
    accent: bool = False
    legato: bool = False
    source_idx: Optional[int] = None
    fermata: bool = False
    grace: bool = False
    ornament: bool = False
    chord: bool = False            # an extra chord tone, sounding with the main note
    added: bool = False


@dataclass
class Part:
    name: str = "Part"
    events: List[Event] = field(default_factory=list)
    program: int = 0
    transpose: int = 0             # semitones to add (e.g. Bb clarinet = -2)
    channel: Optional[int] = None
    is_percussion: bool = False
    group: Optional[str] = None
    staff_role: str = ""           # 'upper' / 'lower' for the two staves of a grand staff


@dataclass
class Score:
    parts: List[Part] = field(default_factory=list)
    tempo: int = 100
    title: str = "OMR output"
    composer: str = ""
    tempo_words: List[Dict] = field(default_factory=list)


def expand_repeats(events: Sequence[Event]) -> List[Event]:
    if os.environ.get("OMR_REPEATS", "1") == "0":
        # for a score known to have no repeats: its misread repeat signs play as plain barlines
        return [Event(kind="barline", token="barline", value="single") if ev.kind == "barline" and ev.value in
                ("repeat-start", "repeat-end", "repeat-both") else ev for ev in events]
    out: List[Event] = []
    start_idx = 0
    ending1_idx = None
    for ev in events:
        if ev.kind == "barline" and ev.value == "repeat-start":
            out.append(Event(kind="barline", token="barline", value="single"))
            start_idx = len(out)
            ending1_idx = None
        elif ev.kind == "volta" and ev.count == 1:
            ending1_idx = len(out)
        elif ev.kind == "barline" and ev.value in ("repeat-end", "repeat-both"):
            out.append(Event(kind="barline", token="barline", value="single"))
            # the second pass stops before the first ending; the second ending follows in the stream
            stop = ending1_idx if ending1_idx is not None and ending1_idx > start_idx else len(out)
            section = [e for e in out[start_idx:stop] if e.kind not in ("clef", "key", "time")]
            out.extend(section)
            ending1_idx = None
            if ev.value == "repeat-both":
                start_idx = len(out)
        elif ev.kind == "volta":
            continue
        else:
            out.append(ev)
    return out


def _expand_ornament(n: NoteOut, kind: str, fifths: int) -> List[NoteOut]:
    sub = ORNAMENT_SUBDIV
    upper = diatonic_neighbor(n.midi, fifths, up=True)
    lower = diatonic_neighbor(n.midi, fifths, up=False)
    if kind == "trill":
        pitches = []
        k = 0
        while k * sub < n.duration:
            pitches.append(n.midi if k % 2 == 0 else upper)
            k += 1
    elif kind == "mordent":
        pitches = [n.midi, lower, n.midi]
    elif kind == "turn":
        pitches = [upper, n.midi, lower, n.midi]
    elif kind == "turnInverted":
        pitches = [lower, n.midi, upper, n.midi]
    elif kind == "tremolo":
        pitches = [n.midi] * max(1, int(n.duration / sub))
    else:
        return [n]
    out: List[NoteOut] = []
    if kind in ("trill", "tremolo"):
        t = n.start
        remaining = n.duration
        for p in pitches:
            d = min(sub, remaining)
            if d <= 0:
                break
            out.append(NoteOut(midi=p, start=t, duration=d, velocity=n.velocity, source_idx=n.source_idx))
            t += d
            remaining -= d
    else:
        orn = min(n.duration / 2, sub * len(pitches))
        each = orn / len(pitches)
        t = n.start
        for p in pitches[:-1]:
            out.append(NoteOut(midi=p, start=t, duration=each, velocity=n.velocity, source_idx=n.source_idx))
            t += each
        out.append(NoteOut(midi=n.midi, start=t, duration=n.start + n.duration - t, velocity=n.velocity,
                           accent=n.accent, staccato=n.staccato, tenuto=n.tenuto, legato=n.legato, source_idx=n.source_idx))
    return out


def render_part(events: Sequence[Event], base_velocity: int = 80, expand: bool = True,
                fermata_mult: Fraction = FERMATA_MULT) -> Tuple[List[NoteOut], List[Tuple[Fraction, int]], Fraction]:
    """Returns (notes, tempo_changes[(time, bpm)], total_length); ``notes`` is a :class:`NoteList`."""
    evs = expand_repeats(events) if expand else list(events)
    fold_chords(evs)  # for events built by hand; a no-op after parse_sequence
    t = Fraction(0)
    notes: List[NoteOut] = []
    tempos: List[Tuple[Fraction, int]] = []
    pedal: List[Tuple[Fraction, int]] = []
    barlines: List[Fraction] = []
    meters: List[Tuple[Fraction, int, int]] = []
    keys: List[Tuple[Fraction, int]] = []
    fermatas: List[Tuple[Fraction, Fraction]] = []
    hairpins: List[Tuple[Fraction, Fraction, str]] = []
    markers: List[Tuple[Fraction, str]] = []
    dynamics: List[Tuple[Fraction, str]] = []
    rests: List[Tuple[Fraction, Fraction, bool]] = []
    time_num, time_den = 4, 4
    velocity = base_velocity
    fifths = 0
    tuplet_ratio = Fraction(1)
    tuplet_left = 0
    ottava = 0
    in_slur = False
    pending_ornament: Optional[str] = None
    pending_tie = False
    pending_grace: List[Tuple[int, Event]] = []
    pending_artic: List[str] = []
    hairpin: Optional[Tuple[str, int, int, Fraction]] = None
    held_from = 0  # first entry in ``notes`` of the onset a tie would extend

    def close_hairpin(end_velocity: Optional[int]):
        nonlocal hairpin
        if hairpin is None:
            return
        kind, i0, v0, t0 = hairpin
        i1 = len(notes)
        if end_velocity is None:
            end_velocity = min(127, v0 + 20) if kind == "cresc" else max(1, v0 - 20)
        n = max(1, i1 - i0)
        for k, idx in enumerate(range(i0, i1)):
            notes[idx].velocity = int(round(v0 + (end_velocity - v0) * (k + 1) / n))
        hairpins.append((t0, t, kind))
        hairpin = None

    def step_duration(ev: Event) -> Fraction:
        nonlocal tuplet_ratio, tuplet_left
        d = ev.duration if ev.duration is not None else Fraction(1)
        d *= tuplet_ratio
        if tuplet_left:
            tuplet_left -= 1
            if tuplet_left == 0:
                tuplet_ratio = Fraction(1)
        return d

    for idx, ev in enumerate(evs):
        if ev.kind == "time":
            if ev.time_num and ev.time_den:
                time_num, time_den = ev.time_num, ev.time_den
                meters.append((t, time_num, time_den))
        elif ev.kind == "key":
            if ev.fifths is not None:
                fifths = ev.fifths
                keys.append((t, fifths))
        elif ev.kind == "barline":
            barlines.append(t)
        elif ev.kind == "marker":
            markers.append((t, ev.value or ""))
        elif ev.kind == "tuplet":
            if ev.value == "start":
                tuplet_ratio = TUPLET_RATIOS.get(ev.count or 3, Fraction(2, 3))
                tuplet_left = ev.count or 3
            else:
                tuplet_ratio, tuplet_left = Fraction(1), 0
        elif ev.kind == "ottava":
            ottava = ev.count if ev.value == "start" else 0
        elif ev.kind == "ornament":
            pending_ornament = ev.value
        elif ev.kind == "pedal":
            pedal.append((t, 127 if ev.value == "down" else 0))
        elif ev.kind == "slur":
            in_slur = ev.value == "start"
        elif ev.kind == "tempo" and ev.count:
            tempos.append((t, int(ev.count)))
        elif ev.kind == "dynamic":
            v = DYNAMIC_VELOCITY.get(ev.value)
            if v is not None:
                if hairpin is not None:
                    close_hairpin(v)
                velocity = v
                dynamics.append((t, ev.value))
        elif ev.kind == "hairpin":
            if ev.value.endswith("-start"):
                hairpin = (ev.value.split("-")[0], len(notes), velocity, t)
            else:
                close_hairpin(None)
                velocity = notes[-1].velocity if notes else velocity
        elif ev.kind == "artic":
            pending_artic.append(ev.value)
        elif ev.kind == "tie":
            pending_tie = True
        elif ev.kind == "gracenote":
            pending_grace.append((idx, ev))
        elif ev.kind == "multirest":
            t += measure_length(time_num, time_den) * max(1, ev.count or 1)
            pending_tie = False
        elif ev.kind == "rest":
            d = step_duration(ev)
            if ev.fermata:
                fermatas.append((t, d))
                d *= fermata_mult
            rests.append((t, d, bool(ev.extra) and ev.extra.get("origin") is not None))
            t += d
            pending_tie = False
        elif ev.kind == "note":
            d = step_duration(ev)
            if ev.fermata:
                fermatas.append((t, d))
                d *= fermata_mult
            midi = (ev.midi if ev.midi is not None else 60) + ottava
            chord = [m + ottava for m in (ev.extra.get("chord") or [])] if ev.extra else []
            if pending_tie:
                ending = {}
                for nk in notes[held_from:]:
                    if nk.start + nk.duration == t:
                        ending[nk.midi] = nk
                if midi in ending:
                    ending[midi].duration += d
                    for m2 in chord:
                        if m2 in ending:
                            ending[m2].duration += d
                        else:
                            notes.append(NoteOut(midi=m2, start=t, duration=d, velocity=velocity, chord=True, source_idx=idx))
                    t += d
                    pending_tie = False
                    pending_grace.clear()
                    pending_artic.clear()
                    continue
            pending_tie = False
            held_from = len(notes)
            if pending_grace:
                steal = min(GRACE_LEN * len(pending_grace), d / 2)
                each = steal / len(pending_grace)
                for gi, g in pending_grace:
                    notes.append(NoteOut(midi=g.midi if g.midi is not None else midi, start=t, duration=each,
                                         velocity=max(1, velocity - 10), source_idx=gi, grace=True,
                                         added=bool(g.extra.get("added")) if g.extra else False))
                    t += each
                d -= steal
                pending_grace.clear()
            n = NoteOut(midi=midi, start=t, duration=d, velocity=velocity, source_idx=idx, legato=in_slur,
                        fermata=ev.fermata, added=bool(ev.extra.get("added")) if ev.extra else False)
            for a in pending_artic:
                if a in ("accent", "marcato", "strong-accent"):
                    n.accent = True
                elif a in ("staccato", "staccatissimo"):
                    n.staccato = True
                elif a == "tenuto":
                    n.tenuto = True
            pending_artic.clear()
            if pending_ornament is not None:
                orn = _expand_ornament(n, pending_ornament, fifths)
                for o in orn[:-1] if len(orn) > 1 else []:
                    o.ornament = True
                if len(orn) > 1 and pending_ornament in ("trill", "tremolo"):
                    orn[-1].ornament = True
                notes.extend(orn)
                pending_ornament = None
            else:
                notes.append(n)
            for m2 in chord:
                notes.append(NoteOut(midi=m2, start=n.start, duration=n.duration, velocity=velocity, staccato=n.staccato,
                                     tenuto=n.tenuto, accent=n.accent, legato=n.legato, source_idx=idx, chord=True,
                                     fermata=n.fermata, added=n.added))
            t += d
    close_hairpin(None)
    for n in notes:
        if n.accent:
            n.velocity = min(127, n.velocity + 20)
    notes_out = NoteList(notes)
    notes_out.pedal = pedal
    notes_out.barlines = barlines
    notes_out.meters = meters
    notes_out.keys = keys
    notes_out.fermatas = fermatas
    notes_out.hairpins = hairpins
    notes_out.markers = markers
    notes_out.dynamics = dynamics
    notes_out.rests = rests
    return notes_out, tempos, t


def write_midi(score: Score, path: str, humanize: float = 0.0, profile=None, analysis=None) -> str:
    """Ensemble MIDI on one shared clock; ``profile`` is a performance style, else ``humanize`` in 0..1."""
    from .performance import humanize_profile, perform
    from .timeline import build_timeline, literal_performance, write_performance_midi
    tl = build_timeline(score)
    if profile is None and humanize <= 0:
        perf = literal_performance(tl)
    else:
        perf = perform(tl, profile if profile is not None else humanize_profile(humanize), analysis=analysis)
    return write_performance_midi(tl, perf, path, title=score.title)


def write_part_midis(score: Score, prefix: str, humanize: float = 0.0, profile=None, timeline=None, performance=None,
                     analysis=None) -> List[str]:
    """One MIDI file per instrument, cut from the ensemble performance so the stems line up with the full mix."""
    import re as _re
    from .performance import humanize_profile, perform
    from .timeline import build_timeline, literal_performance, stem_groups, write_performance_midi
    tl = timeline or build_timeline(score)
    perf = performance
    if perf is None:
        if profile is None and humanize <= 0:
            perf = literal_performance(tl)
        else:
            perf = perform(tl, profile if profile is not None else humanize_profile(humanize), analysis=analysis)
    files = []
    for name, members in stem_groups(tl):
        safe = _re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_") or f"part{members[0] + 1}"
        fn = f"{prefix}_part{members[0] + 1}_{safe}.mid"
        write_performance_midi(tl, perf, fn, parts=members, title=f"{score.title} - {name}")
        files.append(fn)
    return files


def tokens_to_midi(tokens: Sequence[str], path: str, tempo: int = 100, program: int = 0,
                   name: str = "Part", transpose: int = 0) -> str:
    part = Part(name=name, events=parse_sequence(tokens), program=program, transpose=transpose)
    return write_midi(Score(parts=[part], tempo=tempo), path)


def notes_summary(tokens: Sequence[str]) -> List[Dict]:
    notes, _, _ = render_part(parse_sequence(tokens))
    from .semantic import midi_to_pitch
    return [{"pitch": midi_to_pitch(n.midi), "midi": n.midi, "start": float(n.start),
             "beats": float(n.duration), "velocity": n.velocity} for n in notes]
