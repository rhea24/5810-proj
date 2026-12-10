"""Score to MusicXML via music21 (opens in MuseScore / Finale / Sibelius)."""
from __future__ import annotations

from fractions import Fraction
from typing import List, Optional

from .midi import Score, Part, expand_repeats
from .semantic import Event, measure_length


def _m21_duration(ql: Fraction, dots: int):
    from music21 import duration
    d = duration.Duration()
    try:
        d.quarterLength = float(ql)
    except Exception:
        d.quarterLength = 1.0
    return d


def _append_simple(measure, el):
    try:
        if el.duration.type == "complex":
            parts = el.splitAtDurations()
            for p_ in parts:
                measure.append(p_)
            return parts[-1]
    except Exception:
        pass
    measure.append(el)
    return el


def _m21_pitch(name: Optional[str], midi: Optional[int]):
    """music21 Pitch from our spelling, or from the MIDI number when they disagree (e.g. under an ottava)."""
    from music21 import pitch as m21pitch
    from .semantic import PITCH_RE
    if name:
        m = PITCH_RE.match(name)
        if m:
            acc = (m.group(2) or "").replace("b", "-").replace("n", "")
            try:
                p = m21pitch.Pitch(f"{m.group(1).upper()}{acc}{m.group(3)}")
                if midi is None or int(round(p.ps)) == int(midi):
                    if (m.group(2) or "") == "n":
                        p.accidental = "natural"
                    return p
            except Exception:
                pass
    p = m21pitch.Pitch()
    p.midi = int(midi if midi is not None else 60)
    if p.accidental is not None and p.accidental.name == "natural":
        p.accidental = None
    return p


def _abbr(name: str) -> str:
    words = [w for w in name.replace("(", " ").replace(")", " ").split() if w]
    if not words:
        return ""
    head = words[0][:3] + "." if len(words[0]) > 4 else words[0]
    tail = [w for w in words[1:] if w.upper() in ("I", "II", "III", "IV", "1", "2", "3", "4")]
    return " ".join([head] + tail)


def part_to_m21(part: Part, expand: bool = False, staff: bool = False):
    from music21 import stream, note, clef as m21clef, key as m21key, meter, bar, dynamics, spanner, articulations, expressions, instrument, tie as m21tie

    from music21 import chord as m21chord
    p = stream.PartStaff() if staff else stream.Part()
    p.partName = part.name
    p.partAbbreviation = _abbr(part.name)
    try:
        inst = instrument.instrumentFromMidiProgram(part.program)
        inst.partName = part.name
        inst.partAbbreviation = _abbr(part.name)
        p.insert(0, inst)
    except Exception:
        pass
    evs = expand_repeats(part.events) if expand else list(part.events)
    measure = stream.Measure(number=1)
    measures: List[stream.Measure] = []
    time_num, time_den = 4, 4
    pending_tie = False
    pending_artic: List[str] = []
    pending_grace: List[Event] = []
    open_hairpin = None
    last_note = None
    cur_fifths = 0

    def _pad_measure(m):
        """Fill an under-full bar with standard rests so music21 never has to invent odd-length ones."""
        from omr.music.sync import rests_for
        nominal = measure_length(time_num, time_den)
        filled = Fraction(0)
        for el in m.notesAndRests:
            if not el.duration.isGrace:
                filled += Fraction(el.duration.quarterLength).limit_denominator(64)
        gap = nominal - filled
        if 0 < gap:
            for r_ev in rests_for(gap):
                r = note.Rest()
                r.duration = _m21_duration(r_ev.duration, 0)
                _append_simple(m, r)

    def _filled(m) -> Fraction:
        return sum((Fraction(el.duration.quarterLength).limit_denominator(64) for el in m.notesAndRests
                    if not el.duration.isGrace), Fraction(0))

    def new_measure():
        nonlocal measure
        if len(measure.notesAndRests) > 0:
            gap = measure_length(time_num, time_den) - _filled(measure)
            if not measures and 0 < gap:
                measure.paddingLeft = float(gap)  # pick-up bar: incomplete by design
                measure.number = 0
            else:
                _pad_measure(measure)
        measures.append(measure)
        measure = stream.Measure(number=len(measures) + (0 if measures and measures[0].number == 0 else 1))

    for ev in evs:
        if ev.kind == "clef":
            shape, line = ev.clef[0], int(ev.clef[1:]) if ev.clef[1:].isdigit() else 2
            c = {"G": m21clef.TrebleClef, "F": m21clef.BassClef, "C": m21clef.AltoClef}.get(shape, m21clef.TrebleClef)()
            if shape == "C" and line == 4:
                c = m21clef.TenorClef()
            elif shape == "C" and line == 1:
                c = m21clef.SopranoClef()
            elif shape == "C" and line == 2:
                c = m21clef.MezzoSopranoClef()
            elif shape == "G" and line == 1:
                c = m21clef.FrenchViolinClef()
            measure.append(c)
        elif ev.kind == "key":
            if ev.fifths is not None:
                cur_fifths = ev.fifths
                measure.append(m21key.KeySignature(ev.fifths))
        elif ev.kind == "time":
            if ev.time_num and ev.time_den:
                time_num, time_den = ev.time_num, ev.time_den
                ts = meter.TimeSignature(f"{time_num}/{time_den}")
                if ev.value == "C":
                    ts.symbol = "common"
                elif ev.value in ("C/", "C|"):
                    ts.symbol = "cut"
                measure.append(ts)
        elif ev.kind == "tempo" and ev.count:
            from music21 import tempo
            measure.append(tempo.MetronomeMark(number=ev.count))
        elif ev.kind == "barline":
            if ev.value == "repeat-start":
                new_measure()
                measure.leftBarline = bar.Repeat(direction="start")
            elif ev.value in ("repeat-end", "repeat-both"):
                measure.rightBarline = bar.Repeat(direction="end")
                new_measure()
                if ev.value == "repeat-both":
                    measure.leftBarline = bar.Repeat(direction="start")
            elif ev.value == "double":
                measure.rightBarline = bar.Barline("double")
                new_measure()
            elif ev.value == "final":
                measure.rightBarline = bar.Barline("final")
                new_measure()
            else:
                new_measure()
        elif ev.kind == "tie":
            pending_tie = True
        elif ev.kind == "dynamic":
            measure.append(dynamics.Dynamic(ev.value))
        elif ev.kind == "hairpin":
            if ev.value.endswith("-start"):
                hp_mod = dynamics if hasattr(dynamics, "Crescendo") else spanner   # music21 >= 9 keeps hairpins in dynamics
                open_hairpin = (hp_mod.Crescendo() if ev.value.startswith("cresc") else hp_mod.Diminuendo())
                p.insert(0, open_hairpin)
            elif open_hairpin is not None and last_note is not None:
                open_hairpin.addSpannedElements(last_note)
                open_hairpin = None
        elif ev.kind == "artic":
            pending_artic.append(ev.value)
        elif ev.kind == "gracenote":
            pending_grace.append(ev)
        elif ev.kind == "multirest":
            n = max(1, ev.count or 1)
            ml = measure_length(time_num, time_den)
            for i in range(n):
                r = note.Rest()
                r.duration = _m21_duration(ml, 0)
                measure.append(r)
                if i < n - 1:
                    new_measure()
        elif ev.kind == "rest":
            r = note.Rest()
            r.duration = _m21_duration(ev.duration or Fraction(1), ev.dots)
            if ev.fermata:
                r.expressions.append(expressions.Fermata())
            _append_simple(measure, r)
        elif ev.kind == "note":
            for g in pending_grace:
                gn = note.Note(_m21_pitch(g.pitch, g.midi))
                gn.duration = _m21_duration(g.duration or Fraction(1, 2), g.dots)
                gn = gn.getGrace()
                measure.append(gn)
            pending_grace.clear()
            extra = list(ev.extra.get("chord") or []) if ev.extra else []
            if extra:
                from .arrange import spell
                f = cur_fifths
                n = m21chord.Chord([_m21_pitch(ev.pitch, ev.midi)] + [_m21_pitch(spell(x, f), x) for x in extra])
            else:
                n = note.Note(_m21_pitch(ev.pitch, ev.midi))
            n.duration = _m21_duration(ev.duration or Fraction(1), ev.dots)
            if ev.fermata:
                n.expressions.append(expressions.Fermata())
            if pending_tie and last_note is not None:
                last_note.tie = m21tie.Tie("start") if last_note.tie is None else m21tie.Tie("continue")
                n.tie = m21tie.Tie("stop")
            pending_tie = False
            for a in pending_artic:
                cls = {"accent": articulations.Accent, "staccato": articulations.Staccato, "tenuto": articulations.Tenuto,
                       "marcato": articulations.StrongAccent, "staccatissimo": articulations.Staccatissimo}.get(a)
                if cls:
                    n.articulations.append(cls())
            pending_artic.clear()
            if open_hairpin is not None and not open_hairpin.getSpannedElements():
                open_hairpin.addSpannedElements(n)
            last_note = _append_simple(measure, n)
    if len(measure.elements) > 0:
        if len(measure.notesAndRests) > 0 and not (measures and measures[0].number == 0):
            _pad_measure(measure)
        measures.append(measure)
    for m in measures:
        if len(m.elements) > 0:
            p.append(m)
    return p


def write_musicxml(score: Score, path: str, title: Optional[str] = None) -> str:
    from music21 import stream, metadata
    s = stream.Score()
    s.metadata = metadata.Metadata()
    s.metadata.title = title or score.title
    s.metadata.composer = "OMR transcription"
    from music21 import layout
    groups = {}
    for part in score.parts:
        if part.group:
            ps = part_to_m21(part, staff=True)
            s.insert(0, ps)
            groups.setdefault(part.group, []).append(ps)
        else:
            s.insert(0, part_to_m21(part))
    for name, staves in groups.items():
        sg = layout.StaffGroup(staves, name=name, abbreviation=name[:4] + ".", symbol="brace")
        sg.barTogether = True
        s.insert(0, sg)
    s.write("musicxml", fp=path)
    return path
