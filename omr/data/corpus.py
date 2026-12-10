"""Real music for realistic tests: music21 corpus scores as synthetic ``Piece`` objects."""
from __future__ import annotations

import os
import random
import re
from fractions import Fraction
from typing import List, Optional, Tuple

from .synth import INSTRUMENTS, STEPS, VOCAB_RANGE, MeasureEv, NoteEv, PartSpec, Piece, _IdGen, _assign_beams

QL_TO_DUR = {Fraction(4): (1, 0), Fraction(2): (2, 0), Fraction(1): (4, 0), Fraction(1, 2): (8, 0), Fraction(1, 4): (16, 0),
             Fraction(1, 8): (32, 0), Fraction(1, 16): (64, 0),
             Fraction(6): (1, 1), Fraction(3): (2, 1), Fraction(3, 2): (4, 1), Fraction(3, 4): (8, 1), Fraction(3, 8): (16, 1),
             Fraction(3, 16): (32, 1),
             Fraction(8): (1, 0) }  # breve approximated by a whole note

GM_BY_NAME = {"soprano": 52, "alto": 52, "tenor": 52, "bass": 52, "violin": 40, "viola": 41, "cello": 42, "violoncello": 42,
              "flute": 73, "oboe": 68, "clarinet": 71, "bassoon": 70, "horn": 60, "trumpet": 56, "piano": 0, "voice": 52}

EXT_RE = re.compile(r"\.(mxl|xml|krn|rntxt|abc|mid|musicxml)$")


def _dur(ql) -> Optional[Tuple[int, int]]:
    f = Fraction(ql).limit_denominator(64)
    return QL_TO_DUR.get(f)


def _clef_of(part) -> Tuple[str, int]:
    from music21 import clef as m21clef
    c = part.recurse().getElementsByClass(m21clef.Clef).first()
    if c is None:
        return ("G", 2)
    if isinstance(c, m21clef.BassClef):
        return ("F", 4)
    if isinstance(c, m21clef.AltoClef):
        return ("C", 3)
    if isinstance(c, m21clef.TenorClef):
        return ("C", 4)
    if isinstance(c, m21clef.Treble8vbClef):
        return ("G", 2)
    if isinstance(c, m21clef.TrebleClef):
        return ("G", 2)
    sign, line = getattr(c, "sign", "G"), getattr(c, "line", 2)
    return (sign if sign in ("G", "F", "C") else "G", int(line or 2))


def qualified_key(path) -> str:
    """A corpus file's path under the corpus, lower-cased, no extension (basenames collide)."""
    s = str(path).replace("\\", "/").lower()
    i = s.find("/corpus/")
    rel = s[i + len("/corpus/"):] if i >= 0 else s
    return EXT_RE.sub("", rel)


def _meter_of(ts) -> Tuple[int, int, Optional[str]]:
    return (int(ts.numerator), int(ts.denominator), "common" if ts.symbol == "common" else ("cut" if ts.symbol == "cut" else None))


def _fermata(el) -> bool:
    return any(type(x).__name__ == "Fermata" for x in el.expressions)


def _tone(p, allow_rare_spellings: bool, chords: bool):
    alter = int(p.alter) if p.alter is not None else 0
    if abs(alter) > 1 or (not allow_rare_spellings and ((alter == 1 and p.step in "EB") or (alter == -1 and p.step in "FC"))):
        return None, f"unsupported spelling {p.nameWithOctave}"
    if chords and not (VOCAB_RANGE[0] <= int(p.octave) * 7 + STEPS.index(p.step) <= VOCAB_RANGE[1]):
        return None, f"pitch {p.nameWithOctave} outside the vocabulary's register"
    acc = p.accidental
    accid = {1: "s", -1: "f", 0: "n"}.get(alter) if (acc is not None and acc.displayStatus is not False) else None
    return (p.step, int(p.octave), alter, accid), ""


def homorhythmic_groups(m) -> Optional[List[Tuple[Fraction, list]]]:
    from music21 import stream
    evs = []
    layers = list(m.voices) + [m]
    for v in layers:
        for el in (v.notesAndRests if isinstance(v, stream.Voice) else [e for e in m.notesAndRests]):
            if el.duration.isGrace:
                continue
            off = Fraction(el.offset).limit_denominator(64)
            evs.append((off, off + Fraction(el.quarterLength).limit_denominator(64), el))
    if not evs:
        return None
    onsets = sorted({e[0] for e in evs})
    groups = []
    for k, on in enumerate(onsets):
        here = [e for e in evs if e[0] == on]
        ends = {e[1] for e in here}
        end = next(iter(ends))
        nxt = onsets[k + 1] if k + 1 < len(onsets) else None
        if len(ends) != 1 or (nxt is not None and end != nxt):
            return None
        groups.append((end - on, [e[2] for e in here]))
    return groups


def convert_measure(m, mi: int, ids: _IdGen, prev_note: Optional[NoteEv], compound: bool, allow_rare_spellings: bool = True,
                    chords: bool = False) -> Tuple[Optional[MeasureEv], Optional[NoteEv], str]:
    from music21 import note as m21note, chord as m21chord
    meas = MeasureEv()
    if chords and m.hasVoices():
        groups = homorhythmic_groups(m)
        if groups is None:
            return None, prev_note, f"voices not homorhythmic in measure {mi+1}"
    else:
        groups = [(None, [el]) for el in m.flatten().notesAndRests]
    if not groups:
        meas.events.append(NoteEv(kind="multirest", num=1, xml_id=ids("r")))
        return meas, None, ""
    for ql, els in groups:
        els = [el for el in els if not el.duration.isGrace]
        if not els:
            continue
        d = _dur(els[0].quarterLength if ql is None else ql)
        if d is None:
            return None, prev_note, f"unsupported duration {els[0].quarterLength if ql is None else ql} in measure {mi+1}"
        dur, dots = d
        sounding = [el for el in els if not isinstance(el, m21note.Rest)]
        if not sounding:
            ev = NoteEv(kind="rest", dur=dur, dots=dots, xml_id=ids("n"))
            ev.fermata = any(_fermata(el) for el in els)
            meas.events.append(ev)
            prev_note = None
            continue
        if chords:
            pairs = []
            for el in sounding:
                pairs += [(n.pitch, n) for n in el.notes] if isinstance(el, m21chord.Chord) else [(el.pitch, el)]
            pairs.sort(key=lambda pn: -pn[0].ps)
        else:
            el = sounding[0]
            n0 = el.notes[-1] if isinstance(el, m21chord.Chord) else el   # top note of chords
            pairs = [(n0.pitch, n0)]
        tones, seen = [], set()
        for p, n in pairs:
            tone, reason = _tone(p, allow_rare_spellings, chords)
            if tone is None:
                return None, prev_note, f"{reason} in measure {mi+1}"
            if tone[:3] in seen:
                continue
            seen.add(tone[:3])
            tones.append((tone, n))
        (step, octv, alter, accid), n = tones[0]
        ev = NoteEv(kind="note", step=step, octv=octv, alter=alter, accid=accid, dur=dur, dots=dots, xml_id=ids("n"))
        ev.chord = [t for t, _ in tones[1:]]
        ev.fermata = _fermata(n) or (chords and any(_fermata(el) for el in sounding))
        if n.tie is not None and n.tie.type in ("start", "continue"):
            ev.tie = "i"
        if n.tie is not None and n.tie.type in ("stop", "continue") and prev_note is not None and prev_note.tie == "i" \
                and (prev_note.step, prev_note.octv, prev_note.alter) == (ev.step, ev.octv, ev.alter):
            if ev.tie is None:
                ev.tie = "t"
        elif prev_note is not None and prev_note.tie == "i":
            prev_note.tie = None
        meas.events.append(ev)
        prev_note = ev
    _assign_beams(meas, compound)
    return meas, prev_note, ""


def _part_measures(measures, first: int, n: int, ids: _IdGen, fifths: int, meter, allow_rare_spellings: bool,
                   chords: bool) -> Tuple[Optional[List[MeasureEv]], str]:
    cur_fifths, cur_meter = fifths, meter
    prev_note: Optional[NoteEv] = None
    out: List[MeasureEv] = []
    for k in range(n):
        m = measures[first + k]
        key_change = time_change = None
        if k > 0 and m.keySignature is not None and int(m.keySignature.sharps) != cur_fifths:
            cur_fifths = int(m.keySignature.sharps)
            key_change = cur_fifths
        if k > 0 and m.timeSignature is not None:
            new_meter = (int(m.timeSignature.numerator), int(m.timeSignature.denominator), None)
            if new_meter[:2] != cur_meter[:2]:
                cur_meter = new_meter
                time_change = cur_meter
        count, unit, _ = cur_meter
        meas, prev_note, reason = convert_measure(m, first + k, ids, prev_note, unit == 8 and count % 3 == 0,
                                                  allow_rare_spellings, chords)
        if meas is None:
            return None, reason
        meas.key_change, meas.time_change = key_change, time_change
        out.append(meas)
    if out and out[-1].events:
        last = out[-1].events[-1]
        if last.kind == "note" and last.tie == "i":
            last.tie = None
    if out and out[-1].events:
        out[-1].right = "end"
    return out, ""


def _part_spec(p, rng: random.Random, program: Optional[int] = None) -> PartSpec:
    name = (p.partName or "").strip() or rng.choice(INSTRUMENTS)[0]
    abbr = (p.partAbbreviation or "").strip() or name[:3] + "."
    return PartSpec(name=name, abbr=abbr, clef=_clef_of(p),
                    program=GM_BY_NAME.get(name.lower().split()[0], 0) if program is None else program)


def _braces(parts_in, piece: Piece) -> None:
    from music21 import stream
    i = 0
    while i + 1 < len(parts_in):
        if isinstance(parts_in[i], stream.PartStaff) and isinstance(parts_in[i + 1], stream.PartStaff):
            piece.braces.append((i, i + 1))
            piece.parts[i].program = piece.parts[i + 1].program = 0
            i += 2
        else:
            i += 1


def _finish(piece: Piece) -> Piece:
    for part in piece.parts:
        for meas in part.measures:
            for ev in meas.events:
                if ev.kind == "note" and ev.fermata:
                    piece.marks[ev.xml_id + "_fermata"] = "fermata"
    return piece


LAST_REASON = ""


def piece_from_music21(score, max_measures: int = 40, rng: Optional[random.Random] = None,
                       labels: bool = True, allow_rare_spellings: bool = True, chords: bool = False) -> Optional[Piece]:
    """Convert a music21 Score into a renderable Piece (first ``max_measures`` bars), or None."""
    global LAST_REASON
    from music21 import key as m21key, meter as m21meter, stream
    rng = rng or random.Random(0)
    LAST_REASON = ""
    parts_in = list(score.parts)
    if not parts_in:
        LAST_REASON = "no parts"
        return None
    ids = _IdGen()
    first_measures = parts_in[0].getElementsByClass(stream.Measure)
    if not first_measures:
        LAST_REASON = "no measures"
        return None
    ks = first_measures[0].keySignature or parts_in[0].recurse().getElementsByClass(m21key.KeySignature).first()
    ts = first_measures[0].timeSignature or parts_in[0].recurse().getElementsByClass(m21meter.TimeSignature).first()
    fifths = int(ks.sharps) if ks is not None else 0
    if ts is None:
        LAST_REASON = "no time signature"
        return None
    meter = _meter_of(ts)
    n_measures = min(max_measures, min(len(p.getElementsByClass(stream.Measure)) for p in parts_in))
    if n_measures < 2:
        LAST_REASON = "too few measures"
        return None
    piece = Piece(parts=[], fifths=fifths, meter=meter, n_measures=n_measures)
    for p in parts_in:
        spec = _part_spec(p, rng)
        measures, reason = _part_measures(p.getElementsByClass(stream.Measure), 0, n_measures, ids, fifths, meter,
                                          allow_rare_spellings, chords)
        if measures is None:
            LAST_REASON = reason
            return None
        spec.measures = measures
        piece.parts.append(spec)
    if chords:
        _braces(parts_in, piece)
    return _finish(piece)


def pieces_from_music21_windows(score, max_measures: int = 40, min_measures: int = 4, rng: Optional[random.Random] = None,
                                allow_rare_spellings: bool = True, chords: bool = True,
                                max_windows: Optional[int] = None) -> List[Tuple[Piece, Tuple[int, int]]]:
    """Windows of consecutive supported bars of a score: [(piece, (first_bar, last_bar))], 1-based."""
    from music21 import key as m21key, meter as m21meter, stream
    rng = rng or random.Random(0)
    parts_in = list(score.parts)
    if not parts_in:
        return []
    per_part = [list(p.getElementsByClass(stream.Measure)) for p in parts_in]
    n_total = min(len(ms) for ms in per_part)
    if n_total < min_measures:
        return []
    ks = per_part[0][0].keySignature or parts_in[0].recurse().getElementsByClass(m21key.KeySignature).first()
    ts = per_part[0][0].timeSignature or parts_in[0].recurse().getElementsByClass(m21meter.TimeSignature).first()
    if ts is None:
        return []
    fifths_at, meter_at = [], []
    cur_f, cur_m = (int(ks.sharps) if ks is not None else 0), _meter_of(ts)
    for mi in range(n_total):
        m = per_part[0][mi]
        if m.keySignature is not None:
            cur_f = int(m.keySignature.sharps)
        if mi > 0 and m.timeSignature is not None:
            cur_m = (int(m.timeSignature.numerator), int(m.timeSignature.denominator), None)
        fifths_at.append(cur_f)
        meter_at.append(cur_m)
    ok = []
    probe = _IdGen()
    for mi in range(n_total):
        count, unit, _ = meter_at[mi]
        good = True
        for ms in per_part:
            meas, _, _ = convert_measure(ms[mi], mi, probe, None, unit == 8 and count % 3 == 0, allow_rare_spellings, chords)
            if meas is None:
                good = False
                break
        ok.append(good)
    windows: List[Tuple[int, int]] = []
    start = None
    for mi, good in enumerate(ok + [False]):
        if good and start is None:
            start = mi
        elif not good and start is not None:
            run = mi - start
            n_chunks = max(1, -(-run // max_measures))
            size = -(-run // n_chunks)
            for c in range(start, mi, size):
                if min(mi, c + size) - c >= min_measures:
                    windows.append((c, min(mi, c + size)))
            start = None
    out = []
    for first, end in windows[: max_windows] if max_windows else windows:
        ids = _IdGen()
        piece = Piece(parts=[], fifths=fifths_at[first], meter=meter_at[first], n_measures=end - first)
        for p, ms in zip(parts_in, per_part):
            spec = _part_spec(p, rng)
            measures, _ = _part_measures(ms, first, end - first, ids, fifths_at[first], meter_at[first], allow_rare_spellings, chords)
            if measures is None:
                break
            if measures[0].events and measures[0].events[0].kind == "note" and measures[0].events[0].tie == "t":
                measures[0].events[0].tie = None
            spec.measures = measures
            piece.parts.append(spec)
        if len(piece.parts) != len(parts_in):
            continue
        if chords:
            _braces(parts_in, piece)
        out.append((_finish(piece), (first + 1, end)))
    return out


def corpus_pieces(composer: str = "bach", limit: int = 50, max_measures: int = 40, seed: int = 0, exclude=None, exclude_keys=None):
    """Yield (name, Piece) for corpus works that convert cleanly."""
    from music21 import corpus
    rng = random.Random(seed)
    paths = list(corpus.getComposer(composer))
    rng.shuffle(paths)
    skip = set(exclude or ())
    skip_q = set(exclude_keys or ())
    n = 0
    for p in paths:
        if n >= limit:
            break
        if p.name in skip or EXT_RE.sub("", p.name.lower()) in skip or qualified_key(p) in skip_q:
            continue
        try:
            s = corpus.parse(p)
            piece = piece_from_music21(s, max_measures=max_measures, rng=rng)
        except Exception:
            piece = None
        if piece is None:
            continue
        n += 1
        yield p.name, piece


def corpus_windows(composer: str, limit: int = 50, max_measures: int = 40, min_measures: int = 4, seed: int = 0, exclude=None,
                   exclude_keys=None, max_windows: int = 4, min_chords: int = 0, chords: bool = True, only_keys=None):
    """Yield (qualified source, Piece, (first_bar, last_bar)) for windows of a composer's works."""
    from music21 import corpus
    rng = random.Random(seed)
    paths = list(corpus.getComposer(composer))
    if only_keys is not None:
        paths = [p for p in paths if qualified_key(p) in set(only_keys)]
    else:
        rng.shuffle(paths)
    skip = set(exclude or ())
    skip_q = set(exclude_keys or ())
    n = 0
    for p in paths:
        if n >= limit:
            break
        if p.name in skip or EXT_RE.sub("", p.name.lower()) in skip or qualified_key(p) in skip_q:
            continue
        try:
            s = corpus.parse(p)
            wins = pieces_from_music21_windows(s, max_measures=max_measures, min_measures=min_measures, rng=rng, chords=chords)
        except Exception:
            wins = []
        kept = 0
        for piece, span in wins:
            n_tones = sum(len(ev.chord) for part in piece.parts for meas in part.measures for ev in meas.events)
            if n_tones < min_chords:
                continue
            yield qualified_key(p) + os.path.splitext(p.name)[1].lower(), piece, span
            kept += 1
            if kept >= max_windows:
                break
        if kept:
            n += 1
