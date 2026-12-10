"""The AI arranger: music theory applied to the notes themselves."""
from __future__ import annotations

import itertools

import random
from dataclasses import replace
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from .analysis import RANGES, Analysis, Key, analyze, instrument_base
from .convert import _dots, _dur_token
from .midi import Part, Score
from .semantic import Event, midi_to_pitch
from .sync import Measure, rests_for, split_measures
from .timeline import build_timeline

LETTERS = "CDEFGAB"
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
STANDARD = sorted({Fraction(4), Fraction(3), Fraction(2), Fraction(3, 2), Fraction(1), Fraction(3, 4), Fraction(1, 2),
                   Fraction(3, 8), Fraction(1, 4), Fraction(1, 8)}, reverse=True)
SPLITS = {Fraction(4): (Fraction(2), Fraction(2)), Fraction(3): (Fraction(2), Fraction(1)),
          Fraction(2): (Fraction(1), Fraction(1)), Fraction(3, 2): (Fraction(1), Fraction(1, 2)),
          Fraction(1): (Fraction(1, 2), Fraction(1, 2)), Fraction(3, 4): (Fraction(1, 2), Fraction(1, 4)),
          Fraction(1, 2): (Fraction(1, 4), Fraction(1, 4))}
MAJOR_TONIC_LETTER = {0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "B", 6: "F", 7: "C", -1: "F", -2: "B", -3: "E", -4: "A",
                      -5: "D", -6: "G", -7: "C"}
FIFTHS_TO_KEYNAME = {0: "CM", 1: "GM", 2: "DM", 3: "AM", 4: "EM", 5: "BM", 6: "F#M", 7: "C#M",
                     -1: "FM", -2: "BbM", -3: "EbM", -4: "AbM", -5: "DbM", -6: "GbM", -7: "CbM"}


def _key_alter(fifths: int) -> Dict[str, int]:
    alt = {L: 0 for L in LETTERS}
    order = "FCGDAEB" if fifths >= 0 else "BEADGCF"
    for L in order[:abs(fifths)]:
        alt[L] = 1 if fifths > 0 else -1
    return alt


def spell(midi: int, fifths: int = 0, letter: Optional[str] = None) -> str:
    """Pitch name for a MIDI number in a key, with ``letter`` forced when given."""
    if letter is None:
        pc = midi % 12
        alt = _key_alter(fifths)
        # the relative minor's leading tone: the major key's 5th degree raised
        lt_letter = LETTERS[(LETTERS.index(MAJOR_TONIC_LETTER.get(fifths, "C")) + 4) % 7]

        def ok(L: str, delta: int) -> bool:
            return (LETTER_PC[L] + alt[L] + delta) % 12 == pc and abs(alt[L] + delta) <= 1

        # chromatic notes: raised degrees #4, #1, #5 (secondary leading tones), lowered b7, b3, b6, b2 (borrowed)
        t = LETTERS.index(MAJOR_TONIC_LETTER.get(fifths, "C"))
        raised = [LETTERS[(t + k) % 7] for k in (3, 0, 4)]
        lowered = [LETTERS[(t + k) % 7] for k in (6, 2, 5, 1)]
        order = [(L, 0) for L in LETTERS] + [(lt_letter, 1)] + [(L, 1) for L in raised] + [(L, -1) for L in lowered]
        order += [(L, 1) for L in LETTERS] + [(L, -1) for L in LETTERS]
        for L, delta in order:
            if ok(L, delta):
                return spell(midi, fifths, letter=L)
    if letter is not None:
        octv = midi // 12 - 1
        base = (octv + 1) * 12 + LETTER_PC[letter]
        # the letter's natural may sit in the octave above/below (B#3 = C4, Cb4 = B3)
        cands = [base - 12, base, base + 12]
        nat = min(cands, key=lambda b: abs(midi - b))
        alter = midi - nat
        if abs(alter) <= 2:
            o = (nat // 12) - 1
            return f"{letter}{'#' * alter if alter > 0 else 'b' * (-alter)}{o}"
    return midi_to_pitch(midi, prefer_flats=fifths < 0)


def _letter_of(pitch: str) -> Tuple[str, int]:
    return pitch[0].upper(), int("".join(ch for ch in pitch if ch.isdigit() or ch == "-") or 4)


def note_event(midi: int, dur: Fraction, fifths: int = 0, letter: Optional[str] = None, added: bool = False,
               chord: Optional[Sequence[int]] = None, fermata: bool = False) -> Event:
    ps = spell(midi, fifths, letter)
    ev = Event(kind="note", token=f"note-{ps}_{_dur_token(dur)}" + ("_fermata" if fermata else ""), pitch=ps, midi=midi,
               duration=Fraction(dur), dots=_dots(Fraction(dur)), fermata=fermata)
    if added:
        ev.extra["added"] = True
    if chord:
        ev.extra["chord"] = [int(c) for c in chord if c != midi]
    return ev


def rest_events(d: Fraction) -> List[Event]:
    return rests_for(Fraction(d)) if d > 0 else []


def fill(d: Fraction, make) -> List[Event]:
    out: List[Event] = []
    remaining = Fraction(d)
    first = True
    while remaining > 0:
        v = next((s for s in STANDARD if s <= remaining), remaining)
        evs = make(v, first)
        if out and evs and evs[0].kind == "note" and out[-1].kind == "note":
            out.append(Event(kind="tie", token="tie"))
        out.extend(evs)
        remaining -= v
        first = False
    return out


def _measures_of(events: Sequence[Event]) -> List[Measure]:
    return split_measures(events)


def _state(m: Measure, kinds=("key", "time")) -> List[Event]:
    return [e for e in m.events if e.kind in kinds]


def _key_at(an: Analysis, measure_index: int, default: Key) -> Key:
    if an.keys and measure_index < len(an.keys):
        return an.keys[measure_index]
    return default


def melody_part_index(score: Score, an: Optional[Analysis] = None) -> int:
    if len(score.parts) <= 1:
        return 0
    an = an or analyze(build_timeline(score))
    from collections import Counter
    c = Counter(p for p in an.melody_part if p is not None)
    return c.most_common(1)[0][0] if c else 0


STYLE_ORNAMENTS = {
    "baroque": {"passing": 1.0, "neighbor": 0.6, "trill": 1.4, "mordent": 0.5, "appoggiatura": 0.6, "anticipation": 0.4,
                "turn": 0.2, "slide": 0.0, "approach": 0.0},
    "classical": {"passing": 1.0, "neighbor": 0.7, "trill": 0.6, "mordent": 0.2, "appoggiatura": 1.2, "anticipation": 0.8,
                  "turn": 0.9, "slide": 0.2, "approach": 0.0},
    "romantic": {"passing": 0.8, "neighbor": 0.6, "trill": 0.3, "mordent": 0.1, "appoggiatura": 1.3, "anticipation": 0.6,
                 "turn": 1.1, "slide": 1.0, "approach": 0.2},
    "folk": {"passing": 0.9, "neighbor": 0.8, "trill": 0.0, "mordent": 0.6, "appoggiatura": 0.3, "anticipation": 0.3,
             "turn": 0.3, "slide": 1.0, "approach": 0.0},
    "jazz": {"passing": 0.7, "neighbor": 0.4, "trill": 0.0, "mordent": 0.0, "appoggiatura": 0.3, "anticipation": 1.0,
             "turn": 0.2, "slide": 0.3, "approach": 1.4},
}


def _scale_step(midi: int, key: Key, up: bool) -> Tuple[int, int]:
    pcs = key.pcs() if key.mode == "minor" else set(key.scale())
    for k in (1, 2, 3):
        cand = midi + (k if up else -k)
        if cand % 12 in pcs:
            return cand, 1
    return midi + (2 if up else -2), 1


def _shift_letter(letter: str, steps: int) -> str:
    return LETTERS[(LETTERS.index(letter) + steps) % 7]


def embellish(score: Score, part: Optional[int] = None, style: str = "classical", amount: float = 0.5, seed: int = 0,
              analysis: Optional[Analysis] = None) -> Tuple[Score, List[Dict]]:
    """Returns (new score, the embellishments applied with their bar numbers)."""
    tl = build_timeline(score, expand=False)
    an = analysis or analyze(tl)
    pi = melody_part_index(score, an) if part is None else part
    weights = STYLE_ORNAMENTS.get(style, STYLE_ORNAMENTS["classical"])
    rng = random.Random(seed)
    evs = list(score.parts[pi].events)
    t = Fraction(0)
    pos: List[Optional[Fraction]] = []

    fifths = 0
    fifths_at: List[int] = []
    for e in evs:
        pos.append(t if e.kind in ("note", "rest") else None)
        if e.kind == "key" and e.fifths is not None:
            fifths = e.fifths
        fifths_at.append(fifths)
        if e.kind in ("note", "rest") and e.duration is not None:
            t += e.duration
        elif e.kind == "multirest":
            t += Fraction(4) * (e.count or 1)
    note_idx = [i for i, e in enumerate(evs) if e.kind == "note"]
    tied = set()
    for i, e in enumerate(evs):
        if e.kind == "tie":
            j = max((k for k in note_idx if k < i), default=None)
            nxt = min((k for k in note_idx if k > i), default=None)
            if j is not None:
                tied.add(j)
            if nxt is not None:
                tied.add(nxt)
    tuplet_notes = set()
    inside = False
    for i, e in enumerate(evs):
        if e.kind == "tuplet":
            inside = e.value == "start"
        elif e.kind == "note" and inside:
            tuplet_notes.add(i)
    phrase_ends = [p.end for p in an.phrases]
    opps: List[Tuple[float, str, int, Dict]] = []  # (priority, kind, event index, data)

    def key_at(time: Fraction) -> Key:
        m = tl.measure_at(time)
        return _key_at(an, m, an.key)

    def is_last_in_phrase(k: int) -> bool:
        i = note_idx[k]
        if k + 1 >= len(note_idx):
            return True
        t0, t1 = float(pos[i]), float(pos[note_idx[k + 1]])
        return any(t0 < pe <= t1 + 1e-9 for pe in phrase_ends)

    for k, i in enumerate(note_idx):
        a = evs[i]
        if i in tied or i in tuplet_notes or a.midi is None or a.duration is None:
            continue
        nxt = note_idx[k + 1] if k + 1 < len(note_idx) else None
        b = evs[nxt] if nxt is not None else None
        contiguous = b is not None and all(evs[x].kind not in ("rest", "multirest") for x in range(i + 1, nxt)) and \
            pos[nxt] == pos[i] + a.duration and nxt not in tied
        key = key_at(pos[i])
        m = tl.measures[tl.measure_at(pos[i])] if tl.measures else None
        beat_pos = float(pos[i] - m.start) if m else 0.0
        strong = m is not None and (abs(beat_pos) < 1e-6 or abs(beat_pos - float(m.nominal) / 2) < 1e-6)
        last = is_last_in_phrase(k)
        d = a.duration
        splittable = d in SPLITS
        if contiguous and splittable and not a.fermata:
            iv = b.midi - a.midi
            if abs(iv) in (3, 4):
                mid, _ = _scale_step(a.midi, key, up=iv > 0)
                if min(a.midi, b.midi) < mid < max(a.midi, b.midi):
                    opps.append((weights["passing"] * (1.0 + 0.2 * (not strong)), "passing", i, {"pitch": mid, "up": iv > 0}))
            elif iv == 0 and not last:
                up = rng.random() < 0.6
                nb, _ = _scale_step(a.midi, key, up=up)
                opps.append((weights["neighbor"] * 0.9, "neighbor", i, {"pitch": nb, "up": up}))
            elif 1 <= abs(iv) <= 2 and d >= 2 and iv > 0 and not last:
                opps.append((weights["turn"] * 1.0, "turn", i, {}))
            if b is not None and abs(iv) <= 2 and iv != 0 and nxt is not None and is_last_in_phrase(k + 1) and d >= 1:
                opps.append((weights["anticipation"] * 1.2, "anticipation", i, {"pitch": b.midi, "letter": _letter_of(b.pitch)[0]}))
        if last and splittable and d >= 1 and strong and not a.fermata:
            up_n, _ = _scale_step(a.midi, key, up=True)
            opps.append((weights["appoggiatura"] * 1.3, "appoggiatura", i, {"pitch": up_n}))
        if b is not None and nxt is not None and is_last_in_phrase(k + 1) and d >= 1:
            rel = (a.midi - key.tonic) % 12
            if rel in (2, 11, 7):
                opps.append((weights["trill"] * 1.5, "trill", i, {}))
        if b is not None and contiguous and b.midi - a.midi >= 7 and nxt not in tied:
            opps.append((weights["slide"] * 1.0, "slide", nxt, {"from": a.midi}))
            opps.append((weights["approach"] * 1.0, "approach", nxt, {}))
        if d <= Fraction(1, 2) and strong and not last and contiguous and b is not None and b.midi < a.midi:
            opps.append((weights["mordent"] * 0.6, "mordent", i, {}))
    opps = [o for o in opps if o[0] > 0]
    rng.shuffle(opps)
    opps.sort(key=lambda o: -o[0] * (0.7 + 0.6 * rng.random()))
    n_take = int(round(amount * len(opps) * 0.6)) if amount < 1 else len(opps)
    taken: Dict[int, Tuple[str, Dict]] = {}
    busy_beats = set()
    for prio, kind, i, data in opps:
        if len(taken) >= n_take:
            break
        if i in taken:
            continue
        beat_key = int(float(pos[i]) * 2)
        if beat_key in busy_beats:
            continue
        taken[i] = (kind, data)
        busy_beats.add(beat_key)
    out: List[Event] = []
    applied: List[Dict] = []
    for i, e in enumerate(evs):
        if i not in taken:
            out.append(e)
            continue
        kind, data = taken[i]
        f = fifths_at[i]
        letter, octv = _letter_of(e.pitch)
        bar = tl.measures[tl.measure_at(pos[i])].number if tl.measures else 0
        if kind in ("passing", "neighbor"):
            d1, d2 = SPLITS[e.duration]
            out.append(note_event(e.midi, d1, f, letter=letter))
            new_letter = _shift_letter(letter, 1 if data["up"] else -1)
            out.append(note_event(data["pitch"], d2, f, letter=new_letter, added=True))
            applied.append({"bar": bar, "kind": kind, "note": e.pitch, "added": spell(data["pitch"], f, new_letter)})
        elif kind == "anticipation":
            d1, d2 = SPLITS[e.duration]
            out.append(note_event(e.midi, d1, f, letter=letter))
            out.append(note_event(data["pitch"], d2, f, letter=data["letter"], added=True))
            applied.append({"bar": bar, "kind": kind, "note": e.pitch, "added": spell(data["pitch"], f, data["letter"])})
        elif kind == "appoggiatura":
            d1, d2 = SPLITS[e.duration]
            new_letter = _shift_letter(letter, 1)
            out.append(note_event(data["pitch"], d1, f, letter=new_letter, added=True))
            out.append(note_event(e.midi, d2, f, letter=letter, fermata=e.fermata))
            applied.append({"bar": bar, "kind": kind, "note": e.pitch, "added": spell(data["pitch"], f, new_letter)})
        elif kind in ("trill", "turn", "mordent"):
            orn = {"trill": "ornament-trill", "turn": "ornament-turn", "mordent": "ornament-mordent"}[kind]
            out.append(Event(kind="ornament", token=orn, value=orn.split("-", 1)[1], extra={"added": True}))
            out.append(e)
            applied.append({"bar": bar, "kind": kind, "note": e.pitch})
        elif kind == "slide":
            key = key_at(pos[i])
            below, _ = _scale_step(e.midi, key, up=False)
            below2, _ = _scale_step(below, key, up=False)
            for g, st in ((below2, -2), (below, -1)):
                ge = note_event(g, Fraction(1, 4), f, letter=_shift_letter(letter, st), added=True)
                ge.kind = "gracenote"
                ge.token = ge.token.replace("note-", "gracenote-", 1)
                out.append(ge)
            out.append(e)
            applied.append({"bar": bar, "kind": kind, "note": e.pitch})
        elif kind == "approach":
            ge = note_event(e.midi - 1, Fraction(1, 4), f, added=True)
            ge.kind = "gracenote"
            ge.token = ge.token.replace("note-", "gracenote-", 1)
            out.append(ge)
            out.append(e)
            applied.append({"bar": bar, "kind": "chromatic approach", "note": e.pitch})
    new = Score(parts=[replace(p) for p in score.parts], tempo=score.tempo, title=score.title, composer=score.composer)
    new.parts[pi] = replace(score.parts[pi], events=out)
    return new, applied


MAJOR_CHORDS = [(0, "maj", "I"), (2, "min", "ii"), (4, "min", "iii"), (5, "maj", "IV"), (7, "maj", "V"), (9, "min", "vi"),
                (7, "dom7", "V7"), (11, "dim", "vii°"), (2, "maj", "V/V"), (4, "maj", "V/vi"), (0, "dom7", "V7/IV")]
MINOR_CHORDS = [(0, "min", "i"), (2, "dim", "ii°"), (3, "maj", "III"), (5, "min", "iv"), (7, "maj", "V"), (8, "maj", "VI"),
                (7, "dom7", "V7"), (10, "maj", "VII"), (11, "dim", "vii°"), (5, "maj", "IV")]
FUNC = {"I": "T", "i": "T", "vi": "T", "VI": "T", "iii": "T", "III": "T", "ii": "S", "ii°": "S", "IV": "S", "iv": "S",
        "V": "D", "V7": "D", "vii°": "D", "VII": "D", "V/V": "DD", "V/vi": "Dvi", "V7/IV": "DIV"}
PRIOR = {"I": 0.25, "i": 0.25, "V": 0.2, "V7": 0.12, "IV": 0.18, "iv": 0.15, "vi": 0.06, "VI": 0.06, "ii": 0.06,
         "ii°": 0.0, "iii": -0.08, "III": 0.02, "vii°": -0.1, "VII": -0.02, "V/V": -0.05, "V/vi": -0.12, "V7/IV": -0.12}
QUAL_IV = {"maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
           "min7": (0, 3, 7, 10)}


def _transition(a: str, b: str) -> float:
    fa, fb = FUNC.get(a, "T"), FUNC.get(b, "T")
    if a == b:
        return -0.15
    good = {("T", "S"), ("T", "D"), ("S", "D"), ("D", "T"), ("DD", "D"), ("Dvi", "T"), ("DIV", "S"), ("T", "DD"),
            ("S", "DD"), ("T", "DIV"), ("T", "Dvi")}
    if (a, b) in (("V", "V7"),):
        return 0.25
    if (a, b) in (("V", "vi"), ("V7", "vi"), ("V", "VI"), ("V7", "VI")):
        return 0.15
    if (a, b) in (("vi", "ii"), ("vi", "IV"), ("VI", "iv"), ("VI", "ii°"), ("iii", "vi"), ("I", "vi"), ("IV", "I"), ("iv", "i")):
        return 0.2
    if fa in ("DD",) and b not in ("V", "V7"):
        return -0.5
    if fa == "Dvi" and b not in ("vi", "VI"):
        return -0.5
    if fa == "DIV" and b not in ("IV", "iv", "ii"):
        return -0.5
    if fa == "D" and fb == "S":
        return -0.35
    if (fa, fb) in good:
        return 0.25
    return 0.0


def _segments(measures: Sequence[Measure], meas_starts: Sequence[Fraction], per_bar: Optional[int] = None,
              per_beat: bool = False):
    segs = []
    for mi, m in enumerate(measures):
        s = meas_starts[mi]
        d = m.duration() or m.nominal()
        n = per_bar or (2 if (m.time_num in (4, 12) or (m.time_num == 2 and m.time_den == 2)) and d >= m.nominal() else 1)
        if per_beat:
            beat = Fraction(3, 2) if (m.time_den == 8 and m.time_num % 3 == 0) else Fraction(4, m.time_den)
            n = max(1, int(round(float(d / beat))))
        elif d < m.nominal():
            n = 1
        for k in range(n):
            segs.append((mi, s + d * k / n, s + d * (k + 1) / n))
    return segs


def choose_chords(melody_notes: Sequence[Tuple[Fraction, Fraction, int]], segs, keys_by_measure: Sequence[Key],
                  phrase_ends: Sequence[float], strong_times: set) -> List[Tuple[int, str, str, Key]]:
    S = len(segs)
    out = []
    if S == 0:
        return out
    states_per = []
    emis = []
    for si, (mi, s, e) in enumerate(segs):
        key = keys_by_measure[mi] if mi < len(keys_by_measure) else keys_by_measure[-1]
        vocab = MAJOR_CHORDS if key.mode == "major" else MINOR_CHORDS
        states = [((key.tonic + r) % 12, q, rn, key) for r, q, rn in vocab]
        states_per.append(states)
        ns = [(t0, d, p) for t0, d, p in melody_notes if t0 < e and t0 + d > s]
        row = []
        for root, q, rn, _ in states:
            tones = {(root + iv) % 12 for iv in QUAL_IV[q]}
            sc, tot = 0.0, 0.0
            for k, (t0, d, p) in enumerate(ns):
                ov = float(min(e, t0 + d) - max(s, t0))
                w = ov * (1.6 if t0 in strong_times or t0 <= s else 1.0) * (1.4 if t0 <= s < t0 + d else 1.0)
                tot += w
                if p % 12 in tones:
                    sc += w
                else:
                    prev = ns[k - 1][2] if k > 0 else None
                    nxt = ns[k + 1][2] if k + 1 < len(ns) else None
                    stepwise = (prev is not None and abs(p - prev) <= 2) and (nxt is not None and abs(nxt - p) <= 2)
                    sc -= w * (0.35 if stepwise and not (t0 <= s) else 1.0)
            v = sc / tot if tot > 0 else 0.0
            row.append(v + PRIOR.get(rn, 0.0))
        emis.append(row)
    last = S - 1
    for si, (mi, s, e) in enumerate(segs):
        for j, (root, q, rn, key) in enumerate(states_per[si]):
            if si == last:
                emis[si][j] += 2.0 if rn in ("I", "i") else -1.0
            elif si == last - 1:
                emis[si][j] += 0.9 if rn in ("V", "V7") else 0.0
            elif any(abs(float(e) - pe) < 1e-6 for pe in phrase_ends):
                emis[si][j] += 0.5 if rn in ("I", "i", "V") else 0.0
            elif any(abs(float(segs[si + 1][2]) - pe) < 1e-6 for pe in phrase_ends) if si + 1 < S else False:
                emis[si][j] += 0.3 if rn in ("V", "V7", "IV", "iv", "ii") else 0.0
    score = list(emis[0])
    back = []
    for si in range(1, S):
        prev_states, states = states_per[si - 1], states_per[si]
        new = []
        bk = []
        for j, (_, _, rn, _) in enumerate(states):
            best, arg = -1e9, 0
            for i, (_, _, rp, _) in enumerate(prev_states):
                v = score[i] + _transition(rp, rn)
                if v > best:
                    best, arg = v, i
            new.append(best + emis[si][j])
            bk.append(arg)
        score = new
        back.append(bk)
    j = max(range(len(score)), key=lambda x: score[x])
    path = [j]
    for bk in reversed(back):
        j = bk[j]
        path.append(j)
    path.reverse()
    for si, j in enumerate(path):
        root, q, rn, key = states_per[si][j]
        out.append((root, q, rn, key))
    return out


def _voicings(root: int, q: str, sop: int, prev_bass: Optional[int]) -> List[Tuple[int, int, int]]:
    tones = [(root + iv) % 12 for iv in QUAL_IV[q]]
    third = tones[1]
    out = []
    bass_opts = [p for p in range(40, 61) if p % 12 in (root, third)]
    for b in bass_opts:
        for t in range(48, 68):
            if t % 12 not in tones or t <= b or t - b > 19:
                continue
            for a in range(55, 73):
                if a % 12 not in tones or a <= t or a >= sop or sop - a > 12 or a - t > 12:
                    continue
                pcs = [sop % 12, a % 12, t % 12, b % 12]
                if not all(x in pcs for x in tones[:2]):
                    continue
                if len(tones) == 3 and tones[2] not in pcs and pcs.count(root) < 2:
                    continue
                out.append((a, t, b))
    return out


def _vl_cost(prev: Tuple[int, int, int, int], cur: Tuple[int, int, int, int], root: int, q: str, key: Key,
             prev_root: Optional[int], cadence: bool) -> float:
    s0, a0, t0, b0 = prev
    s1, a1, t1, b1 = cur
    c = 0.0
    c += abs(a1 - a0) * 0.35 + abs(t1 - t0) * 0.35 + abs(b1 - b0) * 0.12
    if abs(a1 - a0) > 5:
        c += 2.0
    if abs(t1 - t0) > 5:
        c += 2.0
    if abs(b1 - b0) > 12:
        c += 2.0
    voices0, voices1 = (s0, a0, t0, b0), (s1, a1, t1, b1)
    for i, j in itertools.combinations(range(4), 2):
        iv0 = (voices0[i] - voices0[j]) % 12
        iv1 = (voices1[i] - voices1[j]) % 12
        moved = voices0[i] != voices1[i] and voices0[j] != voices1[j]
        if moved and iv0 == iv1 and iv1 in (0, 7):
            c += 40.0
        # hidden octaves/fifths in the outer voices by leap
        if i == 0 and j == 3 and iv1 in (0, 7) and (s1 - s0) * (b1 - b0) > 0 and abs(s1 - s0) > 2:
            c += 2.5
    lt = (key.tonic + 11) % 12
    for v0, v1 in zip(voices0[1:], voices1[1:]):
        if v0 % 12 == lt and prev_root is not None and (prev_root - key.tonic) % 12 == 7 and (root - key.tonic) % 12 == 0:
            if v1 != v0 + 1:
                c += 3.0
    if b1 % 12 != root:
        c += 1.2 if not cadence else 4.0
    pcs = [s1 % 12, a1 % 12, t1 % 12, b1 % 12]
    if pcs.count(lt) > 1:
        c += 5.0
    if pcs.count(root) >= 2:
        c -= 0.4
    return c


def voice_chorale(chords: Sequence[Tuple[int, str, str, Key]], sop_pitches: Sequence[int],
                  cadence_flags: Sequence[bool], sop_end: Optional[Sequence[int]] = None) -> List[Tuple[int, int, int]]:
    sop_end = list(sop_end) if sop_end is not None else list(sop_pitches)
    S = len(chords)
    cands = []
    for k in range(S):
        root, q, rn, key = chords[k]
        v = _voicings(root, q, sop_pitches[k], None) or [(max(55, sop_pitches[k] - 7), max(48, sop_pitches[k] - 14), 48 + root % 12)]
        cands.append(v)
    cost = [0.0 + (0.0 if cv[2] % 12 == chords[0][0] else 1.0) for cv in cands[0]]
    back: List[List[int]] = []
    for k in range(1, S):
        root, q, rn, key = chords[k]
        prev_root = chords[k - 1][0]
        new, bk = [], []
        for cv in cands[k]:
            best, arg = 1e18, 0
            cur = (sop_pitches[k],) + cv
            for i, pv in enumerate(cands[k - 1]):
                v = cost[i] + _vl_cost((sop_end[k - 1],) + pv, cur, root, q, key, prev_root, cadence_flags[k])
                if v < best:
                    best, arg = v, i
            new.append(best)
            bk.append(arg)
        cost = new
        back.append(bk)
    j = min(range(len(cost)), key=lambda x: cost[x])
    path = [j]
    for bk in reversed(back):
        j = bk[j]
        path.append(j)
    path.reverse()
    return [cands[k][j] for k, j in enumerate(path)]


def _chord_tones_in(root: int, q: str, lo: int, hi: int) -> List[int]:
    tones = {(root + iv) % 12 for iv in QUAL_IV[q]}
    return [p for p in range(lo, hi + 1) if p % 12 in tones]


def _closed_triad(root: int, q: str, around: int = 55) -> List[int]:
    ivs = QUAL_IV[q][:3]
    best = None
    for octv in range(2, 6):
        base = 12 * (octv + 1) + root
        for inv in range(3):
            notes = sorted([base + ivs[(i + inv) % 3] + (12 if (i + inv) >= 3 else 0) for i in range(3)])
            c = abs(sum(notes) / 3 - around)
            if best is None or c < best[0]:
                best = (c, notes)
    return best[1]


def _jazz_quality(rn: str, q: str) -> str:
    if rn in ("V", "V7", "V/V", "V/vi", "V7/IV"):
        return "dom7"
    if rn in ("I", "IV", "III", "VI"):
        return "maj7"
    if q == "min":
        return "min7"
    return q


def harmonize(score: Score, part: Optional[int] = None, style: str = "chorale", analysis: Optional[Analysis] = None,
              ensemble: Optional[str] = None, harmonic_rhythm: str = "auto") -> Tuple[Score, Dict]:
    """Add an accompaniment to the melody in ``part``; returns (new score, report with the chord progression)."""
    tl = build_timeline(score, expand=False)
    an = analysis or analyze(tl)
    pi = melody_part_index(score, an) if part is None else part
    mel_events = score.parts[pi].events
    measures = _measures_of(mel_events)
    starts, t = [], Fraction(0)
    for m in measures:
        starts.append(t)
        t += m.duration() or m.nominal()
    mnotes = [(n.start, n.duration, n.pitch) for n in tl.notes if n.part == pi and not n.grace and not n.chord]
    keys_by_measure = []
    for mi in range(len(measures)):
        tm = tl.measure_at(starts[mi]) if tl.measures else 0
        keys_by_measure.append(_key_at(an, tm, an.key))
    per_beat = style == "chorale" and harmonic_rhythm != "bar"
    segs = _segments(measures, starts, per_beat=per_beat)
    if per_beat:
        onsets = {s0 for (s0, d, p) in mnotes}
        merged = []
        for mi, s0, e0 in segs:
            if merged and merged[-1][0] == mi and s0 not in onsets:
                merged[-1] = (mi, merged[-1][1], e0)
            else:
                merged.append((mi, s0, e0))
        segs = merged
    strong = set()
    for mi, m in enumerate(measures):
        strong.add(starts[mi])
        if m.time_num in (4, 12) or (m.time_num == 2 and m.time_den == 2):
            strong.add(starts[mi] + m.nominal() / 2)
    phrase_ends = [p.end for p in an.phrases]
    chords = choose_chords(mnotes, segs, keys_by_measure, phrase_ends, strong)
    report = {"style": style, "melody_part": pi, "progression": []}
    for (mi, s, e), (root, q, rn, key) in zip(segs, chords):
        report["progression"].append({"bar": mi + (0 if measures and measures[0].duration() < measures[0].nominal() else 1),
                                      "roman": rn, "key": key.short, "start": float(s)})
    seg_of_measure: Dict[int, List[int]] = {}
    for k, (mi, s, e) in enumerate(segs):
        seg_of_measure.setdefault(mi, []).append(k)

    def sop_at(t0: Fraction) -> int:
        cands = [p for (s0, d, p) in mnotes if s0 <= t0 < s0 + d]
        if cands:
            return max(cands)
        later = [p for (s0, d, p) in mnotes if s0 >= t0]
        return later[0] if later else 72

    sop = [sop_at(s) for (_, s, _) in segs]

    def sop_last(s0: Fraction, e0: Fraction) -> int:
        inside = [(st, p) for (st, d, p) in mnotes if s0 <= st < e0]
        return max(inside)[1] if inside else sop_at(s0)

    sop_end = [sop_last(s, e) for (_, s, e) in segs]
    cad = [any(abs(float(e) - pe) < 1e-6 for pe in phrase_ends) or k >= len(segs) - 2 for k, (_, _, e) in enumerate(segs)]
    new_parts: List[Part] = []

    def build(name: str, program: int, clef: str, make_measure) -> Part:
        from .semantic import parse_token
        evs: List[Event] = [parse_token(f"clef-{clef}")]
        for mi, m in enumerate(measures):
            evs.extend(_state(m))
            d = m.duration() or m.nominal()
            body = make_measure(mi, m, d)
            got = sum((e.duration for e in body if e.kind in ("note", "rest") and e.duration is not None), Fraction(0))
            if got < d:
                body += rest_events(d - got)
            evs.extend(body)
            evs.append(m.barline or parse_token("barline"))
        return Part(name=name, events=evs, program=program)

    def concert_fifths(mi):
        return keys_by_measure[mi].fifths if mi < len(keys_by_measure) else an.key.fifths

    if style in ("chorale", "strings"):
        voices = voice_chorale(chords, sop, cad, sop_end)
        # the tenor is written in bass clef: the token grammar has no octave-treble clef
        names = (("Alto", 52, "G2"), ("Tenor", 52, "F4"), ("Bass", 52, "F4")) \
            if (ensemble or ("choir" if style == "chorale" else "strings")) == "choir" \
            else (("Violin II", 40, "G2"), ("Viola", 41, "C3"), ("Cello", 42, "F4"))
        for vi, (name, prog, clef) in enumerate(names):
            def mk(mi, m, d, vi=vi):
                out: List[Event] = []
                f = concert_fifths(mi)
                for k in seg_of_measure.get(mi, []):
                    _, s, e = segs[k]
                    pitch = voices[k][vi]
                    out += fill(e - s, lambda v, first, pitch=pitch: [note_event(pitch, v, f)])
                return out
            new_parts.append(build(name, prog, clef, mk))
    elif style == "jazz":
        def comp(mi, m, d):
            out: List[Event] = []
            f = concert_fifths(mi)
            for k in seg_of_measure.get(mi, []):
                _, s, e = segs[k]
                root, q, rn, key = chords[k]
                jq = _jazz_quality(rn, q)
                ivs = QUAL_IV[jq]
                voicing = sorted(((root + iv) % 12) + 48 + (12 if ((root + iv) % 12) < 5 else 0) for iv in ivs[1:]) + [((root + ivs[0]) % 12) + 60]
                beat = Fraction(1)
                tt = s
                while tt < e:
                    seg_len = min(beat, e - tt)
                    off_beat = int(round(float(tt - starts[mi]))) % 2 == 1
                    if off_beat:
                        out += [note_event(voicing[-1], seg_len, f, chord=voicing[:-1])]
                    else:
                        out += rest_events(seg_len)
                    tt += seg_len
            return out

        def walk(mi, m, d):
            out: List[Event] = []
            f = concert_fifths(mi)
            for k in seg_of_measure.get(mi, []):
                _, s, e = segs[k]
                root, q, rn, key = chords[k]
                nxt_root = chords[k + 1][0] if k + 1 < len(chords) else key.tonic
                n_beats = int(e - s)
                if n_beats <= 0:
                    out += rest_events(e - s)
                    continue
                tones = _chord_tones_in(root, _jazz_quality(rn, q), 36, 55)
                r0 = min(tones, key=lambda p: (p % 12 != root, abs(p - 43)))
                line = [r0]
                for b in range(1, n_beats):
                    if b == n_beats - 1:
                        tgt = min(_chord_tones_in(nxt_root, "maj", 36, 55), key=lambda p: (p % 12 != nxt_root, abs(p - line[-1])))
                        line.append(tgt - 1 if tgt - 1 != line[-1] else tgt + 1)
                    else:
                        cands = [p for p in tones if p != line[-1] and abs(p - line[-1]) <= 7]
                        line.append(min(cands, key=lambda p: abs(p - line[-1] - 3)) if cands else line[-1] + 2)
                rem = (e - s) - n_beats
                for p in line:
                    out.append(note_event(p, Fraction(1), f))
                if rem > 0:
                    out += rest_events(rem)
            return out
        new_parts.append(build("Piano", 0, "G2", comp))
        new_parts.append(build("Contrabass", 32, "F4", walk))
    else:
        def pattern(mi, m, d):
            out: List[Event] = []
            f = concert_fifths(mi)
            for k in seg_of_measure.get(mi, []):
                _, s, e = segs[k]
                root, q, rn, key = chords[k]
                L = e - s
                triad = _closed_triad(root, q, 55)
                bass = min(_chord_tones_in(root, q, 36, 52), key=lambda p: (p % 12 != root, abs(p - 43)))
                st = style
                if st == "piano":
                    st = "waltz" if m.time_num == 3 else ("arpeggio" if m.time_den == 8 else "alberti")
                if L < Fraction(1):
                    out += [note_event(bass, L, f, chord=triad)]
                    continue
                if st == "waltz":
                    beat = L / max(1, int(round(float(L))))
                    nb = int(round(float(L / beat)))
                    out += [note_event(bass, beat, f)]
                    for _ in range(nb - 1):
                        out += [note_event(triad[-1], beat, f, chord=triad[:-1])]
                elif st == "alberti":
                    unit = Fraction(1, 2)
                    seq = [triad[0], triad[2], triad[1], triad[2]]
                    n = int(L / unit)
                    for kk in range(n):
                        out.append(note_event(seq[kk % 4] - 12 if seq[kk % 4] > 60 else seq[kk % 4], unit, f))
                    if L - n * unit > 0:
                        out += rest_events(L - n * unit)
                elif st == "arpeggio":
                    unit = Fraction(1, 2)
                    up = sorted(set(_chord_tones_in(root, q, bass, bass + 19)))[:5]
                    seq = up + up[-2:0:-1] if len(up) > 2 else up
                    n = int(L / unit)
                    for kk in range(n):
                        out.append(note_event(seq[kk % len(seq)], unit, f))
                    if L - n * unit > 0:
                        out += rest_events(L - n * unit)
                elif st == "pop":
                    beat = Fraction(1)
                    nb = int(L / beat)
                    for kk in range(nb):
                        if kk % 2 == 0:
                            out.append(note_event(triad[-1], beat, f, chord=[bass] + triad[:-1]))
                        else:
                            out.append(note_event(triad[-1], beat, f, chord=triad[:-1]))
                    if L - nb * beat > 0:
                        out += rest_events(L - nb * beat)
                else:
                    out += fill(L, lambda v, first: [note_event(triad[-1], v, f, chord=[bass] + triad[:-1])])
            return out
        new_parts.append(build("Piano accompaniment", 0, "F4", pattern))
    new = Score(parts=list(score.parts) + new_parts, tempo=score.tempo, title=score.title + " (harmonised)", composer=score.composer)
    report["n_added_parts"] = len(new_parts)
    report["added_parts"] = [p.name for p in new_parts]
    return new, report


VEL_DYNAMIC = [(30, "pp"), (44, "p"), (56, "mp"), (68, "mf"), (82, "f"), (96, "ff"), (200, "fff")]


def piano_reduction(score: Score, split: int = 60, max_notes: int = 4, analysis: Optional[Analysis] = None) -> Score:
    from .semantic import parse_token
    tl = build_timeline(score, expand=False)
    ref = max(range(len(score.parts)), key=lambda i: sum(1 for e in score.parts[i].events if e.kind == "barline"))
    measures = _measures_of(score.parts[ref].events)
    starts, t = [], Fraction(0)
    for m in measures:
        starts.append(t)
        t += m.duration() or m.nominal()
    notes = [n for n in tl.notes if tl.parts[n.part].family not in ("percussion",) and not n.grace]
    fifths0 = next((e.fifths for e in score.parts[ref].events if e.kind == "key" and e.fifths is not None), 0)
    rh_events: List[Event] = [parse_token("clef-G2")]
    lh_events: List[Event] = [parse_token("clef-F4")]
    last_dyn = None
    for mi, m in enumerate(measures):
        s0 = starts[mi]
        d = m.duration() or m.nominal()
        e0 = s0 + d
        st = _state(m)
        rh_events += st
        lh_events += st
        f = fifths0
        for ev in st:
            if ev.kind == "key" and ev.fifths is not None:
                f = ev.fifths
                fifths0 = f
        inside = [n for n in notes if n.start < e0 and n.end > s0]
        cuts = sorted({s0, e0} | {n.start for n in inside if s0 < n.start < e0} | {n.end for n in inside if s0 < n.end < e0})
        loud = [n.velocity for n in inside if n.start >= s0]
        if loud:
            v = max(loud)
            dyn = next(w for lim, w in VEL_DYNAMIC if v <= lim)
            if dyn != last_dyn:
                rh_events.append(Event(kind="dynamic", token=f"dynamic-{dyn}", value=dyn))
                last_dyn = dyn
        rh_slices: List[Tuple[Fraction, List[int], bool]] = []
        lh_slices: List[Tuple[Fraction, List[int], bool]] = []
        for a, b in zip(cuts, cuts[1:]):
            sounding = [n for n in inside if n.start <= a < n.end]
            attacked = {n.pitch for n in sounding if n.start == a}
            pitches = sorted({n.pitch for n in sounding})
            if not pitches:
                rh_slices.append((b - a, [], False))
                lh_slices.append((b - a, [], False))
                continue
            top, bottom = pitches[-1], pitches[0]
            sp = split
            if top < split:
                sp = top - 1
            if bottom >= split:
                sp = bottom + 1
            rh = sorted([p for p in pitches if p >= sp], reverse=True)
            lh = sorted([p for p in pitches if p < sp])
            rh = _hand(rh, top_first=True, max_notes=max_notes)
            lh = _hand(lh, top_first=False, max_notes=max_notes - 1)
            rh_slices.append((b - a, sorted(rh), bool(attacked & set(rh))))
            lh_slices.append((b - a, sorted(lh), bool(attacked & set(lh))))
        rh_events += _slices_to_events(rh_slices, f)
        lh_events += _slices_to_events(lh_slices, f)
        bl = m.barline or parse_token("barline")
        rh_events.append(bl)
        lh_events.append(bl)
    title = (score.title or "Score") + " - piano reduction"
    return Score(parts=[Part(name="Piano (upper staff)", events=rh_events, program=0, group="Piano", staff_role="upper"),
                        Part(name="Piano (lower staff)", events=lh_events, program=0, group="Piano", staff_role="lower")],
                 tempo=score.tempo, title=title, composer=score.composer)


def _hand(pitches: List[int], top_first: bool, max_notes: int) -> List[int]:
    if not pitches:
        return []
    anchor = pitches[0]
    kept = [anchor]
    for p in pitches[1:]:
        if abs(p - anchor) > 12:
            continue
        if any(p % 12 == q % 12 for q in kept):
            continue
        kept.append(p)
        if len(kept) >= max_notes:
            break
    return kept


def _slices_to_events(slices: List[Tuple[Fraction, List[int], bool]], fifths: int) -> List[Event]:
    merged: List[List] = []
    for d, ps, attacked in slices:
        if merged and merged[-1][1] == ps and (not attacked or not ps):
            merged[-1][0] += d
        else:
            merged.append([d, ps, attacked])
    out: List[Event] = []
    for d, ps, _ in merged:
        if not ps:
            out += rest_events(d)
            continue
        top = ps[-1]
        out += fill(d, lambda v, first, top=top, ps=ps: [note_event(top, v, fifths, chord=ps[:-1])])
    return out


def _shift_fifths(fifths: int, transpose: int) -> int:
    f = fifths - ((transpose * 7) % 12)
    while f > 7:
        f -= 12
    while f < -7:
        f += 12
    if f > 6:
        f -= 12
    if f < -6:
        f += 12
    return f


def transpose_for_instrument(score: Score, part: int, target: str) -> Tuple[Score, Dict]:
    """Rewrite ``part`` for the instrument named ``target`` (same sounding pitches up to octaves)."""
    from omr.inference.instruments import match_instrument
    from .semantic import parse_token
    g = match_instrument(target)
    if g is None:
        raise ValueError(f"unknown instrument {target!r}")
    src = score.parts[part]
    base = instrument_base(g.name) or g.name
    lo, hi = RANGES.get(base, (36, 96))
    sounding = [e.midi + src.transpose for e in src.events if e.kind in ("note", "gracenote") and e.midi is not None]
    best_oct, best_bad = 0, None
    for o in (-24, -12, 0, 12, 24):
        bad = sum(1 for p in sounding if not (lo <= p + o <= hi))
        if best_bad is None or bad < best_bad or (bad == best_bad and abs(o) < abs(best_oct)):
            best_oct, best_bad = o, bad
    written_shift = best_oct - g.transpose  # written = sounding + octave - transposition
    out: List[Event] = []
    clef = "F4" if (lo + hi) / 2 < 52 else ("C3" if base == "Viola" else "G2")
    if base in ("Tenor",):
        clef = "G2"
    out.append(parse_token(f"clef-{clef}"))
    fifths = 0
    for e in src.events:
        if e.kind == "clef":
            continue
        if e.kind == "key" and e.fifths is not None:
            concert = _shift_fifths(e.fifths, -src.transpose)
            fifths = _shift_fifths(concert, g.transpose)
            name = FIFTHS_TO_KEYNAME[fifths]
            out.append(Event(kind="key", token=f"keySignature-{name}", key=name, fifths=fifths))
            continue
        if e.kind in ("note", "gracenote") and e.midi is not None:
            midi = e.midi + src.transpose + written_shift
            ev = replace(e, midi=midi, pitch=spell(midi, fifths), extra=dict(e.extra))
            if "chord" in ev.extra:
                ev.extra["chord"] = [c + src.transpose + written_shift for c in ev.extra["chord"]]
            dur_part = e.token.split("_", 1)[1] if "_" in e.token else "quarter"
            ev.token = f"{'gracenote' if e.kind == 'gracenote' else 'note'}-{ev.pitch}_{dur_part}"
            out.append(ev)
            continue
        out.append(e)
    new_part = Part(name=g.name if g.transpose == 0 else f"{g.name} (transposed)", events=out, program=g.program,
                    transpose=g.transpose, is_percussion=False)
    new = Score(parts=list(score.parts), tempo=score.tempo, title=score.title, composer=score.composer)
    new.parts[part] = new_part
    return new, {"target": g.name, "transposition": g.transpose, "octave_shift": best_oct, "notes_out_of_range": best_bad,
                 "range": [lo, hi], "written_key_fifths": fifths}
