"""Digital scores (MusicXML, MIDI, kern, ABC, the music21 corpus) to our :class:`~omr.music.midi.Score`."""
from __future__ import annotations

from fractions import Fraction
from typing import List, Optional

from .midi import Part, Score
from .semantic import DURATIONS, Event, KEY_FIFTHS

_DUR_NAMES = {v: k for k, v in DURATIONS.items()}


def _dur_token(ql: Fraction) -> str:
    if ql in _DUR_NAMES:
        return _DUR_NAMES[ql]
    for base, name in _DUR_NAMES.items():
        if base * Fraction(3, 2) == ql:
            return name + "."
        if base * Fraction(7, 4) == ql:
            return name + ".."
    return "quarter"


def _dots(ql: Fraction) -> int:
    if ql in _DUR_NAMES:
        return 0
    for base in _DUR_NAMES:
        if base * Fraction(3, 2) == ql:
            return 1
        if base * Fraction(7, 4) == ql:
            return 2
    return 0


def pitch_str(p) -> str:
    name = p.step + (p.accidental.modifier.replace("-", "b") if p.accidental is not None and p.accidental.alter != 0 else "")
    if p.accidental is not None and p.accidental.name == "natural":
        name = p.step
    return f"{name}{p.octave if p.octave is not None else 4}"


def _note_event(n, kind: str = "note") -> Event:
    from .semantic import pitch_to_midi
    ql = Fraction(n.duration.quarterLength).limit_denominator(64)
    ps = pitch_str(n.pitch)
    fermata = any(type(e).__name__ == "Fermata" for e in getattr(n, "expressions", []))
    tok = f"{'gracenote' if kind == 'gracenote' else 'note'}-{ps}_{_dur_token(ql)}" + ("_fermata" if fermata else "")
    midi = int(round(n.pitch.ps))
    ev = Event(kind=kind, token=tok, pitch=ps, midi=midi if midi is not None else pitch_to_midi(ps),
               duration=ql if kind != "gracenote" else Fraction(1, 2), dots=_dots(ql), fermata=fermata)
    return ev


def _clef_event(c) -> Optional[Event]:
    sign = getattr(c, "sign", None)
    line = getattr(c, "line", None)
    if sign not in ("G", "F", "C") or line is None:
        return None
    return Event(kind="clef", token=f"clef-{sign}{line}", clef=f"{sign}{line}")


def _key_event(k) -> Optional[Event]:
    from omr.data.synth import MAJOR_NAME
    sharps = getattr(k, "sharps", None)
    if sharps is None or sharps not in MAJOR_NAME:
        return None
    name = MAJOR_NAME[sharps]
    return Event(kind="key", token=f"keySignature-{name}", key=name, fifths=KEY_FIFTHS.get(name, sharps))


def _time_event(ts) -> Event:
    v = f"{ts.numerator}/{ts.denominator}"
    return Event(kind="time", token=f"timeSignature-{v}", value=v, time_num=ts.numerator, time_den=ts.denominator)


def part_events(part, max_measures: Optional[int] = None) -> List[Event]:
    from music21 import chord as m21chord, note as m21note, dynamics, tempo, bar, expressions

    out: List[Event] = []
    measures = list(part.getElementsByClass("Measure"))
    if max_measures:
        measures = measures[:max_measures]
    for mi, m in enumerate(measures):
        if m.leftBarline is not None and isinstance(m.leftBarline, bar.Repeat) and m.leftBarline.direction == "start":
            if out and out[-1].kind == "barline":
                out[-1] = Event(kind="barline", token="barline-repeat-start", value="repeat-start")
            else:
                out.append(Event(kind="barline", token="barline-repeat-start", value="repeat-start"))
        src = m.chordify() if m.hasVoices() else m
        items = sorted(src.recurse().getElementsByOffset(0, m.duration.quarterLength + 1e-6, includeEndBoundary=False,
                                                         mustBeginInSpan=True, includeElementsThatEndAtStart=True),
                       key=lambda e: (float(e.offset), 0 if not isinstance(e, (m21note.GeneralNote,)) else 1))
        seen_ids = set()
        for el in items:
            if id(el) in seen_ids:
                continue
            seen_ids.add(id(el))
            cls = type(el).__name__
            if el.activeSite is not None and type(el.activeSite).__name__ == "Voice" and src is m:
                pass
            if "Clef" in cls:
                ev = _clef_event(el)
                if ev:
                    out.append(ev)
            elif cls == "KeySignature" or cls == "Key":
                ev = _key_event(el)
                if ev:
                    out.append(ev)
            elif cls == "TimeSignature":
                out.append(_time_event(el))
            elif isinstance(el, tempo.MetronomeMark) and el.number:
                out.append(Event(kind="tempo", token=f"tempo-{int(el.number)}", count=int(round(el.number))))
            elif isinstance(el, dynamics.Dynamic):
                out.append(Event(kind="dynamic", token=f"dynamic-{el.value}", value=el.value))
            elif isinstance(el, m21chord.Chord) and not isinstance(el, m21note.Note):
                ns = sorted(el.notes, key=lambda x: x.pitch.ps, reverse=True)
                if not ns:
                    continue
                if el.duration.isGrace:
                    continue
                _artics(el, out)
                top = ns[0]
                top_copy = m21note.Note(top.pitch)
                top_copy.duration = el.duration
                top_copy.expressions = list(el.expressions)
                ev = _note_event(top_copy)
                ev.extra["chord"] = [int(round(x.pitch.ps)) for x in ns[1:]]
                out.append(ev)
                if el.tie is not None and el.tie.type in ("start", "continue"):
                    out.append(Event(kind="tie", token="tie"))
            elif isinstance(el, m21note.Note):
                if el.duration.isGrace:
                    out.append(_note_event(el, "gracenote"))
                    continue
                _artics(el, out)
                out.append(_note_event(el))
                if el.tie is not None and el.tie.type in ("start", "continue"):
                    out.append(Event(kind="tie", token="tie"))
            elif isinstance(el, m21note.Rest):
                ql = Fraction(el.duration.quarterLength).limit_denominator(64)
                if ql <= 0:
                    continue
                fermata = any(isinstance(e, expressions.Fermata) for e in el.expressions)
                out.append(Event(kind="rest", token=f"rest-{_dur_token(ql)}" + ("_fermata" if fermata else ""),
                                 duration=ql, dots=_dots(ql), fermata=fermata))
        rb = m.rightBarline
        if rb is not None and isinstance(rb, bar.Repeat) and rb.direction == "end":
            out.append(Event(kind="barline", token="barline-repeat-end", value="repeat-end"))
        elif rb is not None and getattr(rb, "type", "") in ("final", "light-heavy"):
            out.append(Event(kind="barline", token="barline-final", value="final"))
        elif rb is not None and getattr(rb, "type", "") in ("double", "light-light"):
            out.append(Event(kind="barline", token="barline-double", value="double"))
        else:
            out.append(Event(kind="barline", token="barline", value="single"))
    return out


def _artics(el, out: List[Event]) -> None:
    for a in getattr(el, "articulations", []):
        n = type(a).__name__
        val = {"Staccato": "staccato", "Accent": "accent", "Tenuto": "tenuto", "StrongAccent": "marcato",
               "Staccatissimo": "staccatissimo"}.get(n)
        if val:
            out.append(Event(kind="artic", token=f"artic-{val}", value=val))


def _guess_instrument(part, index: int, n_parts: int):
    from omr.inference.instruments import match_instrument
    name = (part.partName or "").strip()
    g = match_instrument(name) if name else None
    if g is not None:
        return g.name if g.name.lower() in name.lower() else name, g.program, 0
    try:
        inst = part.getInstrument(returnDefault=False)
        if inst is not None and inst.midiProgram is not None:
            return name or inst.instrumentName or f"Part {index + 1}", int(inst.midiProgram), 0
    except Exception:
        pass
    return name or f"Part {index + 1}", 0, 0


def score_from_music21(s, max_measures: Optional[int] = None, title: Optional[str] = None,
                       program: Optional[int] = None) -> Score:
    parts = list(s.parts)
    out = Score(title=title or (s.metadata.title if s.metadata and s.metadata.title else "Score"),
                composer=(s.metadata.composer if s.metadata and s.metadata.composer else ""))
    tempos = s.flatten().getElementsByClass("MetronomeMark")
    if tempos:
        try:
            out.tempo = int(round(tempos[0].number))
        except Exception:
            pass
    for i, p in enumerate(parts):
        name, prog, tr = _guess_instrument(p, i, len(parts))
        out.parts.append(Part(name=name, events=part_events(p, max_measures), program=program if program is not None else prog,
                              transpose=tr))
    # music21 imports a grand staff as PartStaff objects of one instrument
    staff_parts = [i for i, p in enumerate(parts) if type(p).__name__ == "PartStaff"]
    if len(staff_parts) == 2:
        a, b = staff_parts
        grp = out.parts[a].name or "Piano"
        for k, role in ((a, "upper"), (b, "lower")):
            out.parts[k].group = grp
            out.parts[k].staff_role = role
    return out


def score_from_file(path: str, max_measures: Optional[int] = None) -> Score:
    from music21 import converter
    s = converter.parse(path)
    if not hasattr(s, "parts") or not s.parts:
        from music21 import stream
        sc = stream.Score()
        sc.insert(0, s)
        s = sc
    return score_from_music21(s, max_measures=max_measures)


def score_from_corpus(name: str, max_measures: Optional[int] = None) -> Score:
    from music21 import corpus
    return score_from_music21(corpus.parse(name), max_measures=max_measures)
