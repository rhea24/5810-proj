"""Music-theory analysis of a score (the system's "musicianship")."""
from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .timeline import Timeline, TNote

PC_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PC_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
# Albrecht & Shanahan (2013) key profiles
AS_MAJOR = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
AS_MINOR = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])
MAJOR_TONIC_FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: 6, 1: -5, 5: -1, 10: -2, 3: -3, 8: -4}

QUALITIES: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "dom7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
}
QUALITY_PRIOR = {"maj": 0.0, "min": 0.0, "dom7": -0.02, "dim": -0.06, "min7": -0.06, "maj7": -0.08, "hdim7": -0.06,
                 "dim7": -0.05, "aug": -0.2}
QUALITY_DISSONANCE = {"maj": 0.0, "min": 0.1, "dom7": 0.45, "maj7": 0.3, "min7": 0.3, "dim": 0.55, "hdim7": 0.6,
                      "dim7": 0.7, "aug": 0.6}
STATES: List[Tuple[int, str]] = [(r, q) for q in QUALITIES for r in range(12)]
PARAMS: Dict[str, float] = {
    "key_window": 1, "key_change_cost": 0.04, "key_home_bonus": 0.05, "key_distance_slope": 1.0,
    "seventh_min_share": 0.6, "seventh_weak_penalty": 0.2,
    "phrase_boundary_cost": 0.4, "phrase_length_lambda": 1.0,
}

# sounding MIDI pitch: low, high
RANGES: Dict[str, Tuple[int, int]] = {
    "Piccolo": (74, 108), "Flute": (59, 98), "Oboe": (58, 93), "English Horn": (52, 84), "Clarinet": (50, 94),
    "Bass Clarinet": (34, 77), "Bassoon": (34, 76), "Contrabassoon": (22, 53), "Horn": (34, 79), "Trumpet": (52, 84),
    "Cornet": (52, 84), "Trombone": (40, 74), "Tuba": (26, 65), "Euphonium": (40, 72), "Timpani": (38, 59),
    "Violin": (55, 105), "Viola": (48, 91), "Cello": (36, 81), "Contrabass": (28, 67), "Harp": (23, 104),
    "Piano": (21, 108), "Harpsichord": (29, 89), "Organ": (24, 103), "Guitar": (40, 88), "Soprano": (59, 84),
    "Alto": (52, 77), "Tenor": (47, 72), "Bass Voice": (38, 66), "Alto Saxophone": (49, 81),
    "Tenor Saxophone": (44, 76), "Soprano Saxophone": (56, 88), "Baritone Saxophone": (36, 69),
    "Glockenspiel": (79, 108), "Xylophone": (65, 108), "Marimba": (45, 96), "Vibraphone": (53, 89), "Celesta": (60, 108),
}


def pc_name(pc: int, flats: bool = False) -> str:
    return (PC_FLAT if flats else PC_SHARP)[pc % 12]


@dataclass
class Key:
    tonic: int
    mode: str
    score: float = 0.0

    @property
    def fifths(self) -> int:
        major_tonic = self.tonic if self.mode == "major" else (self.tonic + 3) % 12
        return MAJOR_TONIC_FIFTHS[major_tonic]

    @property
    def flats(self) -> bool:
        return self.fifths < 0

    @property
    def name(self) -> str:
        return f"{pc_name(self.tonic, self.flats or (self.mode == 'minor' and self.tonic in (5, 0, 7, 10, 3)))} {self.mode}"

    @property
    def short(self) -> str:
        n = pc_name(self.tonic, self.flats or (self.mode == "minor" and self.tonic in (5, 0, 7, 10, 3)))
        return n if self.mode == "major" else n.lower()

    def scale(self) -> List[int]:
        steps = [0, 2, 4, 5, 7, 9, 11] if self.mode == "major" else [0, 2, 3, 5, 7, 8, 10]
        return [(self.tonic + s) % 12 for s in steps]

    def pcs(self) -> set:
        s = set(self.scale())
        if self.mode == "minor":
            s |= {(self.tonic + 11) % 12, (self.tonic + 9) % 12}    # harmonic / melodic minor
        return s

    def __eq__(self, other) -> bool:
        return isinstance(other, Key) and self.tonic == other.tonic and self.mode == other.mode

    def __hash__(self):
        return hash((self.tonic, self.mode))


KEYS: List[Key] = [Key(t, "major") for t in range(12)] + [Key(t, "minor") for t in range(12)]


def pc_histogram(notes: Sequence[TNote], t0: Optional[float] = None, t1: Optional[float] = None,
                 bass_boost: float = 0.5) -> np.ndarray:
    h = np.zeros(12)
    lowest: Dict[Fraction, int] = {}
    for n in notes:
        lowest[n.start] = min(lowest.get(n.start, 999), n.pitch)
    for n in notes:
        s, e = float(n.start), float(n.end)
        if t0 is not None:
            s = max(s, t0)
        if t1 is not None:
            e = min(e, t1)
        if e <= s:
            continue
        w = (e - s) * (0.3 if n.grace or n.ornament else 1.0)
        if lowest.get(n.start) == n.pitch:
            w *= 1.0 + bass_boost
        h[n.pitch % 12] += w
    return h


def key_correlations(h: np.ndarray) -> np.ndarray:
    """Pearson correlation of a histogram with the 24 rotated key profiles (order of :data:`KEYS`)."""
    out = np.zeros(24)
    if h.sum() <= 0:
        return out
    hz = h - h.mean()
    hn = np.sqrt((hz ** 2).sum()) or 1.0
    for mi, prof in enumerate((AS_MAJOR, AS_MINOR)):
        for t in range(12):
            p = np.roll(prof, t)
            pz = p - p.mean()
            out[mi * 12 + t] = float((hz * pz).sum() / (hn * np.sqrt((pz ** 2).sum())))
    return out


def _signature_prior(fifths: int) -> np.ndarray:
    prior = np.zeros(24)
    major_tonic = (fifths * 7) % 12
    prior[major_tonic] = 0.08
    prior[12 + (major_tonic + 9) % 12] = 0.08
    return prior


def _key_distance(a: Key, b: Key) -> int:
    d = abs(a.fifths - b.fifths)
    d = min(d, 12 - d)
    if a.mode != b.mode and a.fifths != b.fifths:
        d += 1
    return d


def estimate_key(tl: Timeline, notes: Optional[Sequence[TNote]] = None) -> Key:
    notes = tl.notes if notes is None else notes
    h = pc_histogram([n for n in notes if tl.parts[n.part].family not in ("percussion", "timpani")])
    corr = key_correlations(h) + _signature_prior(tl.measures[0].fifths if tl.measures else 0)
    if notes:
        last_t = max(n.start for n in notes)
        finals = [n for n in notes if n.start >= last_t - 1e-9 or n.end >= float(tl.length) - 1e-6]
        if finals:
            bass = min(finals, key=lambda n: n.pitch).pitch % 12
            corr[bass] += 0.05
            corr[12 + bass] += 0.05
    k = int(np.argmax(corr))
    return Key(k % 12, "major" if k < 12 else "minor", float(corr[k]))


def local_keys(tl: Timeline, global_key: Key, window: Optional[int] = None, change_cost: Optional[float] = None) -> List[Key]:
    window = int(PARAMS["key_window"] if window is None else window)
    change_cost = float(PARAMS["key_change_cost"] if change_cost is None else change_cost)
    n_m = len(tl.measures)
    if n_m == 0:
        return []
    notes = [n for n in tl.notes if tl.parts[n.part].family not in ("percussion", "timpani")]
    by_measure: Dict[int, List[TNote]] = {}
    for n in notes:
        by_measure.setdefault(n.measure, []).append(n)
    emis = np.zeros((n_m, 24))
    gi = KEYS.index(global_key)
    for m in range(n_m):
        win = [x for k in range(max(0, m - window), min(n_m, m + window + 1)) for x in by_measure.get(k, [])]
        corr = key_correlations(pc_histogram(win))
        corr += _signature_prior(tl.measures[m].fifths)
        corr[gi] += PARAMS["key_home_bonus"]
        emis[m] = corr
    trans = np.zeros((24, 24))
    for i, a in enumerate(KEYS):
        for j, b in enumerate(KEYS):
            trans[i, j] = 0.0 if i == j else -change_cost * (1.0 + PARAMS["key_distance_slope"] * max(0, _key_distance(a, b) - 1))
    score = emis[0].copy()
    back = np.zeros((n_m, 24), dtype=int)
    for m in range(1, n_m):
        cand = score[:, None] + trans
        back[m] = np.argmax(cand, axis=0)
        score = cand[back[m], np.arange(24)] + emis[m]
    path = [int(np.argmax(score))]
    for m in range(n_m - 1, 0, -1):
        path.append(int(back[m][path[-1]]))
    path.reverse()
    return [Key(KEYS[k].tonic, KEYS[k].mode, float(emis[m, k])) for m, k in enumerate(path)]


@dataclass
class ChordLabel:
    start: float
    end: float
    measure: int
    beat: float                # beat offset in the bar (quarter notes)
    root: int
    quality: str
    bass: int
    key: Key
    roman: str = ""
    function: str = "?"
    confidence: float = 0.0
    secondary: Optional[str] = None    # target degree of an applied chord ("V" in V7/V)

    @property
    def symbol(self) -> str:
        flats = self.key.flats
        r = pc_name(self.root, flats)
        suf = {"maj": "", "min": "m", "dim": "dim", "aug": "+", "dom7": "7", "maj7": "maj7", "min7": "m7",
               "hdim7": "m7b5", "dim7": "dim7"}[self.quality]
        s = r + suf
        if self.bass != self.root:
            s += "/" + pc_name(self.bass, flats)
        return s

    @property
    def degree(self) -> str:
        r = self.roman
        for fig in ("65", "43", "42", "64", "6", "7"):
            if r.endswith(fig) and "/" not in r:
                r = r[: -len(fig)]
                break
        if "/" in r:
            head, tail = r.split("/", 1)
            for fig in ("65", "43", "42", "64", "6", "7"):
                if head.endswith(fig):
                    head = head[: -len(fig)]
                    break
            r = head + "/" + tail
        return r.replace("M", "")


@dataclass
class BeatSlot:
    start: float
    end: float
    measure: int
    beat: float
    strength: float


def beat_slots(tl: Timeline) -> List[BeatSlot]:
    out: List[BeatSlot] = []
    for m in tl.measures:
        bu = float(m.beat_unit)
        n_beats = max(1, int(math.ceil(float(m.length) / bu - 1e-6)))
        for b in range(n_beats):
            s = float(m.start) + b * bu
            e = min(float(m.end), s + bu)
            if e - s <= 1e-6:
                continue
            # pick-up bars are aligned to the end of the bar (their first beat is not a downbeat)
            pos = b * bu + (float(m.nominal) - float(m.length) if m.length < m.nominal and m.index == 0 else 0.0)
            nb = m.n_beats
            k = int(round(pos / bu))
            if k == 0:
                st = 1.0
            elif nb % 2 == 0 and k == nb // 2:
                st = 0.6
            else:
                st = 0.3
            out.append(BeatSlot(s, e, m.index, b * bu, st))
    return out


def _slot_weights(tl: Timeline, slots: Sequence[BeatSlot]) -> Tuple[np.ndarray, List[Optional[int]], List[Optional[int]]]:
    S = len(slots)
    W = np.zeros((S, 12))
    bass: List[Optional[int]] = [None] * S
    lowest = [999] * S
    top = [-1] * S
    voices = [0] * S
    starts = [s.start for s in slots]
    for n in tl.notes:
        if tl.parts[n.part].family in ("percussion",):
            continue
        s, e = float(n.start), float(n.end)
        i = max(0, bisect.bisect_right(starts, s) - 1)
        while i < S and slots[i].start < e:
            ov = min(e, slots[i].end) - max(s, slots[i].start)
            if ov > 1e-9:
                w = ov / (slots[i].end - slots[i].start)
                if s >= slots[i].start - 1e-9:
                    w *= 1.3
                if n.grace or n.ornament:
                    w *= 0.3
                W[i, n.pitch % 12] += w
                if s <= slots[i].start + 1e-9 < e and not n.grace:
                    voices[i] += 1
                if s <= slots[i].start + 0.5 * (slots[i].end - slots[i].start) + 1e-9 and not n.grace:
                    if n.pitch < lowest[i]:
                        lowest[i] = n.pitch
                    if n.pitch > top[i]:
                        top[i] = n.pitch
            i += 1
    for i in range(S):
        if lowest[i] < 999 and voices[i] >= 2:
            bass[i] = lowest[i] % 12
            W[i, bass[i]] += 0.6
    return W, bass, [t if t >= 0 else None for t in top]


def _templates() -> np.ndarray:
    T = np.zeros((12, len(STATES)))
    for j, (r, q) in enumerate(STATES):
        for iv in QUALITIES[q]:
            T[(r + iv) % 12, j] = 1.0
    return T


_TEMPLATES = _templates()


def _diatonic_bonus(r: int, q: str, key: Key) -> float:
    tones = {(r + iv) % 12 for iv in QUALITIES[q]}
    if tones <= key.pcs():
        # in minor, prefer the harmonic-minor dominant (major V) over the natural-minor v
        if key.mode == "minor" and (r - key.tonic) % 12 == 7 and q in ("min", "min7"):
            return 0.04
        return 0.12
    if q in ("maj", "dom7") and (r + 5) % 12 in key.scale() and (r + 5) % 12 != key.tonic:
        return 0.05
    if q in ("dim", "dim7", "hdim7") and (r + 1) % 12 in key.scale():
        return 0.03
    if (r - key.tonic) % 12 in (1, 8, 10) and q == "maj":
        return 0.02
    return 0.0


_KEY_BONUS: Dict[Tuple[int, str], np.ndarray] = {}


def _key_bonus_vector(key: Key) -> np.ndarray:
    v = _KEY_BONUS.get((key.tonic, key.mode))
    if v is None:
        v = np.array([_diatonic_bonus(r, q, key) for r, q in STATES])
        _KEY_BONUS[(key.tonic, key.mode)] = v
    return v


def _bass_bonus() -> np.ndarray:
    out = np.zeros((12, len(STATES)))
    for b in range(12):
        for j, (r, q) in enumerate(STATES):
            if b == r:
                out[b, j] = 0.12
            elif b in {(r + iv) % 12 for iv in QUALITIES[q]}:
                out[b, j] = 0.03
            else:
                out[b, j] = -0.12
    return out


_BASS_BONUS = _bass_bonus()


def chord_analysis(tl: Timeline, keys: Sequence[Key], slots: Optional[Sequence[BeatSlot]] = None) -> List[ChordLabel]:
    slots = list(slots) if slots is not None else beat_slots(tl)
    if not slots:
        return []
    W, bass, _ = _slot_weights(tl, slots)
    S, J = len(slots), len(STATES)
    total = W.sum(axis=1, keepdims=True)
    match = W @ _TEMPLATES
    miss = total - match
    with np.errstate(invalid="ignore", divide="ignore"):
        emis = np.where(total > 0, (match - 0.9 * miss) / np.maximum(total, 1e-9), 0.0)
    roots = np.array([r for r, _ in STATES])

    for j, (r, q) in enumerate(STATES):
        ivs = QUALITIES[q]
        root_w = W[:, r]
        third_w = W[:, (r + ivs[1]) % 12]
        emis[:, j] -= np.where(root_w <= 0, 0.35, 0.0)
        emis[:, j] -= np.where(third_w <= 0, 0.12, 0.0)
        if len(ivs) == 4:
            w7 = W[:, (r + ivs[3]) % 12]
            core = np.maximum(np.maximum(root_w, third_w), W[:, (r + ivs[2]) % 12])
            emis[:, j] -= np.where(w7 <= 0, 0.6, np.where(w7 < PARAMS["seventh_min_share"] * core, PARAMS["seventh_weak_penalty"], 0.0))
        emis[:, j] += QUALITY_PRIOR[q]
    for i in range(S):
        if total[i, 0] <= 0:
            emis[i] = 0.0
            continue
        key = keys[slots[i].measure] if slots[i].measure < len(keys) else keys[-1]
        emis[i] += _key_bonus_vector(key)
        if bass[i] is not None:
            emis[i] += _BASS_BONUS[bass[i]]
    rd = (roots[None, :] - roots[:, None]) % 12
    base_trans = np.where(rd == 5, 0.05, 0.0) + np.where(rd == 2, 0.015, 0.0) + np.where(rd == 7, 0.01, 0.0)
    same_root = rd == 0
    stay = np.eye(J, dtype=bool)
    score = emis[0].copy()
    back = np.zeros((S, J), dtype=np.int32)
    for i in range(1, S):
        change_cost = 0.10 if slots[i].strength < 0.5 else 0.04
        trans = base_trans - change_cost
        trans = np.where(same_root, -0.02, trans)
        trans = np.where(stay, 0.06, trans)
        cand = score[:, None] + trans
        back[i] = np.argmax(cand, axis=0)
        score = cand[back[i], np.arange(J)] + emis[i]
    path = [int(np.argmax(score))]
    for i in range(S - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    path.reverse()
    labels: List[ChordLabel] = []
    for i, j in enumerate(path):
        r, q = STATES[j]
        key = keys[slots[i].measure] if slots[i].measure < len(keys) else keys[-1]
        b = bass[i] if bass[i] is not None else r
        conf = float(emis[i, j])
        if labels and (labels[-1].root, labels[-1].quality) == (r, q) and labels[-1].key == key:
            labels[-1].end = slots[i].end
            labels[-1].confidence = max(labels[-1].confidence, conf)
            continue
        labels.append(ChordLabel(start=slots[i].start, end=slots[i].end, measure=slots[i].measure, beat=slots[i].beat,
                                 root=r, quality=q, bass=b, key=key, confidence=conf))
    for k, c in enumerate(labels):
        nxt = labels[k + 1] if k + 1 < len(labels) else None
        c.roman, c.function, c.secondary = roman_numeral(c.root, c.quality, c.bass, c.key, nxt.root if nxt else None)
    return labels


_MAJOR_DEG = {0: "I", 2: "II", 4: "III", 5: "IV", 7: "V", 9: "VI", 11: "VII"}
_MINOR_DEG = {0: "I", 2: "II", 3: "III", 5: "IV", 7: "V", 8: "VI", 10: "VII", 11: "VII"}
_CHROM_MAJOR = {1: "bII", 3: "bIII", 6: "#IV", 8: "bVI", 10: "bVII"}
_CHROM_MINOR = {1: "bII", 4: "#III", 6: "#IV", 9: "#VI"}
_LOWER = {"min", "dim", "min7", "hdim7", "dim7"}


def _numeral(degree: str, quality: str) -> str:
    acc = ""
    while degree and degree[0] in "b#":
        acc += degree[0]
        degree = degree[1:]
    return acc + (degree.lower() if quality in _LOWER else degree)


def _figure(quality: str, inv: int) -> str:
    seventh = len(QUALITIES[quality]) == 4
    if seventh:
        return ["7", "65", "43", "42"][inv]
    return ["", "6", "64"][min(inv, 2)]


def _suffix(quality: str) -> str:
    return {"dim": "°", "aug": "+", "hdim7": "ø", "dim7": "°", "maj7": "M"}.get(quality, "")


def roman_numeral(root: int, quality: str, bass: int, key: Key, next_root: Optional[int] = None) -> Tuple[str, str, Optional[str]]:
    """(roman numeral, function T/S/D, secondary target) of a chord in ``key``."""
    rel = (root - key.tonic) % 12
    ivs = QUALITIES[quality]
    try:
        inv = [(root + iv) % 12 for iv in ivs].index(bass)
    except ValueError:
        inv = 0
    deg_map = _MAJOR_DEG if key.mode == "major" else _MINOR_DEG
    tones = {(root + iv) % 12 for iv in ivs}
    diatonic = tones <= key.pcs()
    if rel != 0 and (not diatonic or (next_root is not None and next_root == (root + 5) % 12 and rel != 7)):
        if quality in ("maj", "dom7"):
            target = (root + 5) % 12
            trel = (target - key.tonic) % 12
            if trel in deg_map and trel != 0 and (not diatonic or next_root == target):
                tq = _target_quality(trel, key)
                fig = _figure(quality, inv)
                head = "V" + (fig if fig else "")
                return f"{head}/{_numeral(deg_map[trel], tq)}", "D", deg_map[trel]
        if quality in ("dim", "dim7", "hdim7"):
            target = (root + 1) % 12
            trel = (target - key.tonic) % 12
            if trel in deg_map and trel != 0 and not diatonic:
                tq = _target_quality(trel, key)
                return f"vii{_suffix(quality)}{_figure(quality, inv)}/{_numeral(deg_map[trel], tq)}", "D", deg_map[trel]
    if rel in deg_map and (diatonic or rel not in (_CHROM_MAJOR if key.mode == "major" else _CHROM_MINOR)):
        deg = deg_map[rel]
    else:
        deg = (_CHROM_MAJOR if key.mode == "major" else _CHROM_MINOR).get(rel, deg_map.get(rel, "?"))
    roman = _numeral(deg, quality) + _suffix(quality) + _figure(quality, inv)
    base = deg.lstrip("b#")
    func = {"I": "T", "VI": "T", "III": "T", "IV": "S", "II": "S", "V": "D", "VII": "D"}.get(base, "?")
    if deg in ("bII", "bVI", "#IV"):
        func = "S"
    if key.mode == "minor" and deg == "VII" and rel == 10:
        func = "D" if quality == "dom7" else "S"
    return roman, func, None


def _target_quality(trel: int, key: Key) -> str:
    if key.mode == "major":
        return {2: "min", 4: "min", 5: "maj", 7: "maj", 9: "min", 11: "dim"}.get(trel, "maj")
    return {2: "dim", 3: "maj", 5: "min", 7: "maj", 8: "maj", 10: "maj", 11: "dim"}.get(trel, "maj")


def melody_parts(tl: Timeline, slots: Sequence[BeatSlot], switch_cost: float = 0.6) -> List[Optional[int]]:
    P = len(tl.parts)
    S = len(slots)
    if P == 0 or S == 0:
        return [None] * S
    if P == 1:
        return [0] * S
    top = np.full((S, P), -1.0)
    onsets = np.zeros((S, P))
    starts = [s.start for s in slots]
    for n in tl.notes:
        if tl.parts[n.part].family in ("percussion", "timpani") or n.grace:
            continue
        s, e = float(n.start), float(n.end)
        i = max(0, bisect.bisect_right(starts, s) - 1)
        while i < S and slots[i].start < e:
            if min(e, slots[i].end) - max(s, slots[i].start) > 1e-9:
                top[i, n.part] = max(top[i, n.part], n.pitch)
                if s >= slots[i].start - 1e-9:
                    onsets[i, n.part] += 1
            i += 1
    emis = np.full((S, P), -3.0)
    lowest_count = np.zeros(P)
    for i in range(S):
        active = [p for p in range(P) if top[i, p] >= 0]
        if len(active) >= 2:
            lowest_count[min(active, key=lambda p: top[i, p])] += 1
    activity = np.maximum(1, (top >= 0).sum(axis=0))
    bassish = lowest_count / activity > 0.6
    for i in range(S):
        active = [p for p in range(P) if top[i, p] >= 0]
        if not active:
            emis[i] = 0.0
            continue
        hi = max(top[i, p] for p in active)
        lo = min(top[i, p] for p in active)
        span = max(1.0, hi - lo)
        mo = max(1.0, onsets[i].max())
        for p in active:
            e = (top[i, p] - lo) / span + 0.35 * onsets[i, p] / mo
            if bassish[p] and len(active) > 1:
                e -= 0.8
            emis[i, p] = e
    path = np.zeros(S, dtype=int)
    score = emis[0].copy()
    back = np.zeros((S, P), dtype=int)
    trans = -switch_cost * (1 - np.eye(P))
    for i in range(1, S):
        cand = score[:, None] + trans
        back[i] = np.argmax(cand, axis=0)
        score = cand[back[i], np.arange(P)] + emis[i]
    path[-1] = int(np.argmax(score))
    for i in range(S - 1, 0, -1):
        path[i - 1] = back[i][path[i]]
    return [int(p) if top[i, p] >= 0 else None for i, p in enumerate(path)]


def melody_line(tl: Timeline, slots: Sequence[BeatSlot], mel: Sequence[Optional[int]]) -> List[TNote]:
    starts = [s.start for s in slots]
    best: Dict[Fraction, TNote] = {}
    for n in tl.notes:
        if n.grace or n.ornament:
            continue
        i = max(0, bisect.bisect_right(starts, float(n.start)) - 1)
        if i < len(mel) and mel[i] == n.part:
            cur = best.get(n.start)
            if cur is None or n.pitch > cur.pitch:
                best[n.start] = n
    return [best[t] for t in sorted(best)]


@dataclass
class Phrase:
    start: float
    end: float
    first_measure: int
    last_measure: int
    peak: float
    peak_pitch: int
    cadence: Optional[str] = None
    strength: float = 0.0


@dataclass
class Cadence:
    time: float
    measure: int
    kind: str
    key: Key
    chords: Tuple[str, str] = ("", "")


def _lbdm(vals: Sequence[float]) -> np.ndarray:
    """Cambouropoulos' boundary strength profile for one parameter sequence (intervals between notes)."""
    x = np.asarray(vals, dtype=float)
    n = len(x)
    if n == 0:
        return x
    r = np.zeros(n + 1)
    for i in range(n - 1):
        a, b = x[i], x[i + 1]
        r[i + 1] = abs(a - b) / (a + b) if (a + b) > 0 else 0.0
    s = np.array([x[i] * (r[i] + r[i + 1]) for i in range(n)])
    m = s.max()
    return s / m if m > 0 else s


def segment_phrases(tl: Timeline, melody: Sequence[TNote], chords: Sequence[ChordLabel],
                    use_fermatas: bool = True) -> List[Phrase]:
    if len(melody) < 3 or not tl.measures:
        if not melody:
            return []
        return [Phrase(float(melody[0].start), float(tl.length), 0, len(tl.measures) - 1,
                       float(max(melody, key=lambda n: n.pitch).start), max(n.pitch for n in melody))]
    n = len(melody)
    pitch_iv = [abs(melody[i + 1].pitch - melody[i].pitch) for i in range(n - 1)]
    ioi = [float(melody[i + 1].start - melody[i].start) for i in range(n - 1)]
    rest = [max(0.0, float(melody[i + 1].start - melody[i].end)) for i in range(n - 1)]
    lb = 0.25 * _lbdm(pitch_iv) + 0.5 * _lbdm(ioi) + 0.25 * _lbdm(rest)
    bar = float(tl.measures[min(len(tl.measures) - 1, 1)].nominal)
    beat = float(tl.measures[0].beat_unit)
    first_off = float(melody[0].beat) if melody[0].measure > 0 or tl.measures[0].length >= tl.measures[0].nominal else \
        float(tl.measures[0].nominal - tl.measures[0].length + melody[0].beat)
    arrivals = set()
    for k in range(1, len(chords)):
        c, p = chords[k], chords[k - 1]
        if c.function == "T" and c.roman.upper().startswith("I") and p.function == "D" and c.end - c.start >= beat - 1e-6:
            arrivals.add(round(c.start, 3))
        if c.function == "D" and c.roman.startswith("V") and "/" not in c.roman and c.end - c.start >= 2 * beat - 1e-6:
            arrivals.add(round(c.start, 3))
    b = np.zeros(n)  # boundary strength before note i
    for i in range(1, n):
        prev, cur = melody[i - 1], melody[i]
        v = 1.2 * lb[i - 1]
        if use_fermatas and prev.fermata:
            v += 1.5
        if rest[i - 1] >= beat - 1e-6:
            v += 0.6
        if float(prev.duration) >= 2 * beat - 1e-6:
            v += 0.3
        if round(float(prev.start), 3) in arrivals:
            v += 0.5
        m = tl.measures[cur.measure]
        pos = float(cur.beat) + (float(m.nominal - m.length) if m.index == 0 and m.length < m.nominal else 0.0)
        if abs(pos - first_off) < 1e-6 or abs(pos - first_off - float(m.nominal)) < 1e-6:
            v += 0.35
        elif abs(pos) < 1e-6:
            v += 0.2
        b[i] = v
    t = [float(x.start) for x in melody] + [float(tl.length)]
    lam = PARAMS["phrase_length_lambda"]
    targets = [2 * bar, 4 * bar, 8 * bar]

    def length_pen(L: float) -> float:
        if L <= 0:
            return 9.0
        return lam * min((math.log2(L / x)) ** 2 for x in targets) + (1.0 if L < 1.5 * beat * 2 else 0.0)

    best = np.full(n + 1, -1e9)
    prev_i = np.zeros(n + 1, dtype=int)
    best[0] = 0.0
    max_len = 16 * bar
    for j in range(1, n + 1):  # phrase covers notes [i, j)
        bj = b[j] if j < n else 1.0
        i = j - 1
        while i >= 0 and t[j] - t[i] <= max_len:
            val = best[i] + bj - length_pen(t[j] - t[i]) - (PARAMS["phrase_boundary_cost"] if j < n else 0.0)
            if val > best[j]:
                best[j], prev_i[j] = val, i
            i -= 1
        if best[j] < -1e8:
            best[j], prev_i[j] = best[j - 1] + bj - 3.0, j - 1
    cuts = [n]
    while cuts[-1] > 0:
        cuts.append(int(prev_i[cuts[-1]]))
    cuts.reverse()
    phrases: List[Phrase] = []
    for a, z in zip(cuts[:-1], cuts[1:]):
        seg = melody[a:z]
        if not seg:
            continue
        pk = max(seg, key=lambda x: (x.pitch, float(x.start)))
        start = float(seg[0].start)
        end = float(melody[z].start) if z < n else float(tl.length)
        phrases.append(Phrase(start=start, end=end, first_measure=seg[0].measure, last_measure=seg[-1].measure,
                              peak=float(pk.start), peak_pitch=pk.pitch, strength=float(b[z]) if z < n else 1.0))
    return phrases


def detect_cadences(tl: Timeline, phrases: Sequence[Phrase], chords: Sequence[ChordLabel],
                    melody: Sequence[TNote]) -> List[Cadence]:
    out: List[Cadence] = []
    if not chords:
        return out
    starts = [c.start for c in chords]
    mel_t = [float(m.start) for m in melody]
    for ph in phrases:
        t_end = ph.end - 1e-6
        k = bisect.bisect_right(starts, t_end) - 1
        if k <= 0:
            continue
        while k > 0 and chords[k].start > ph.end - 1e-6:
            k -= 1
        last, prev = chords[k], chords[k - 1]
        key = last.key
        kind = None
        last_rel = (last.root - key.tonic) % 12
        prev_rel = (prev.root - key.tonic) % 12
        if last.function == "T" and last_rel == 0 and prev.function == "D" and "/" not in prev.roman:
            mi = bisect.bisect_right(mel_t, last.start + 1e-6) - 1
            sop = melody[mi].pitch % 12 if 0 <= mi < len(melody) else None
            root_pos = last.bass == last.root and prev.bass == prev.root and prev_rel == 7
            kind = "PAC" if (root_pos and sop == key.tonic) else "IAC"
        elif last.function == "D" and last_rel == 7 and "/" not in last.roman:
            kind = "HC"
        elif prev.function == "D" and prev_rel == 7 and last_rel in ((9,) if key.mode == "major" else (8,)):
            kind = "DC"
        elif last_rel == 0 and last.function == "T" and prev.function == "S" and prev_rel == 5:
            kind = "PC"
        if kind:
            ph.cadence = kind
            out.append(Cadence(time=last.start, measure=last.measure, kind=kind, key=key, chords=(prev.roman, last.roman)))
    return out


def tension_curve(tl: Timeline, slots: Sequence[BeatSlot], chords: Sequence[ChordLabel], melody: Sequence[TNote],
                  phrases: Sequence[Phrase]) -> np.ndarray:
    S = len(slots)
    if S == 0:
        return np.zeros(0)
    harm = np.zeros(S)
    starts = [c.start for c in chords]
    for i, s in enumerate(slots):
        k = bisect.bisect_right(starts, s.start + 1e-6) - 1
        if k < 0:
            continue
        c = chords[k]
        rel = (c.root - c.key.tonic) % 12
        fifths = min((rel * 7) % 12, 12 - (rel * 7) % 12)
        harm[i] = 0.55 * fifths / 6.0 + 0.45 * QUALITY_DISSONANCE[c.quality]
        if c.secondary:
            harm[i] += 0.15
    mel = np.zeros(S)
    if melody:
        mt = [float(m.start) for m in melody]
        lo, hi = min(m.pitch for m in melody), max(m.pitch for m in melody)
        for i, s in enumerate(slots):
            k = bisect.bisect_right(mt, s.start + 1e-6) - 1
            if k >= 0:
                mel[i] = (melody[k].pitch - lo) / max(1, hi - lo)
    dens = np.zeros(S)
    dyn = np.zeros(S)
    sl_starts = [s.start for s in slots]
    cnt = np.zeros(S)
    for n in tl.notes:
        i = max(0, bisect.bisect_right(sl_starts, float(n.start)) - 1)
        if i < S:
            dens[i] += 1
            dyn[i] += n.velocity
            cnt[i] += 1
    dens = dens / max(1.0, dens.max())
    dyn = np.where(cnt > 0, dyn / np.maximum(cnt, 1), 0)
    dyn = np.maximum(0, (dyn - 36) / 90.0)
    t = 0.4 * harm + 0.3 * mel + 0.15 * dens + 0.15 * dyn
    k = np.array([0.25, 0.5, 0.25])
    if S >= 3:
        t = np.convolve(np.pad(t, 1, mode="edge"), k, mode="valid")
    return np.clip(t, 0, 1)


def find_motifs(melody: Sequence[TNote], min_len: int = 4, max_len: int = 7, min_count: int = 3) -> List[Dict]:
    if len(melody) < min_len + 1:
        return []
    toks = []
    for i in range(len(melody) - 1):
        iv = melody[i + 1].pitch - melody[i].pitch
        d0, d1 = float(melody[i].duration), float(melody[i + 1].duration)
        toks.append((iv, round(d1 / d0, 2) if d0 > 0 else 1.0))
    found: List[Dict] = []
    covered = set()
    for L in range(max_len, min_len - 1, -1):
        counts: Dict[Tuple, List[int]] = {}
        for i in range(len(toks) - L + 1):
            counts.setdefault(tuple(toks[i:i + L]), []).append(i)
        for pat, occ in sorted(counts.items(), key=lambda kv: -len(kv[1])):
            sel = []
            for o in occ:
                if not sel or o >= sel[-1] + L:
                    sel.append(o)
            if len(sel) < min_count or all(iv == 0 for iv, _ in pat):
                continue
            if any(o in covered for o in sel):
                continue
            covered.update(sel)
            found.append({"length": L + 1, "intervals": [iv for iv, _ in pat], "count": len(sel),
                          "measures": [int(melody[o].measure) for o in sel]})
        if len(found) >= 3:
            break
    return found[:3]


def instrument_base(name: str) -> str:
    low = name.lower()
    for k in sorted(RANGES, key=len, reverse=True):
        if k.lower() in low:
            return k
    if "violoncello" in low:
        return "Cello"
    return ""


def range_warnings(tl: Timeline, max_items: int = 20) -> List[Dict]:
    out = []
    for pi, p in enumerate(tl.parts):
        base = instrument_base(p.instrument)
        if not base or p.is_percussion:
            continue
        lo, hi = RANGES[base]
        bad = [n for n in tl.notes if n.part == pi and not n.grace and (n.pitch < lo - 1 or n.pitch > hi + 2)]
        if bad:
            worst = max(bad, key=lambda n: max(lo - n.pitch, n.pitch - hi))
            mnum = tl.measures[worst.measure].number if tl.measures else 0
            out.append({"part": pi, "instrument": p.name, "count": len(bad), "measure": mnum,
                        "pitch": worst.pitch, "range": [lo, hi],
                        "message": f"{p.name}: {len(bad)} note(s) outside the {base.lower()} range "
                                   f"(e.g. bar {mnum}, MIDI {worst.pitch}; range {lo}-{hi}) - check the clef/octave"})
        if len(out) >= max_items:
            break
    return out


def parallel_motion(tl: Timeline, max_parts: int = 6) -> List[Dict]:
    P = len(tl.parts)
    if P < 2 or P > max_parts:
        return []
    onsets = sorted({n.start for n in tl.notes if not n.grace})
    by_part: Dict[int, List[TNote]] = {p: sorted([n for n in tl.notes if n.part == p and not n.grace and not n.chord],
                                                 key=lambda n: n.start) for p in range(P)}

    def at(p: int, t: Fraction) -> Optional[TNote]:
        lst = by_part[p]
        k = bisect.bisect_right([n.start for n in lst], t) - 1
        if k >= 0 and lst[k].start <= t < lst[k].end:
            return lst[k]
        return None

    out = []
    for a in range(P):
        for b in range(a + 1, P):
            prev = None
            for t in onsets:
                na, nb = at(a, t), at(b, t)
                if na is None or nb is None:
                    prev = None
                    continue
                if prev is not None:
                    pa, pb = prev
                    moved = na.pitch != pa.pitch and nb.pitch != pb.pitch and (na.start == t or nb.start == t)
                    same_dir = (na.pitch - pa.pitch) * (nb.pitch - pb.pitch) > 0
                    i0 = abs(pa.pitch - pb.pitch) % 12
                    i1 = abs(na.pitch - nb.pitch) % 12
                    if moved and same_dir and i0 == i1 and i1 in (0, 7) and abs(na.pitch - nb.pitch) > 0:
                        out.append({"parts": [a, b], "measure": tl.measures[na.measure].number if tl.measures else 0,
                                    "kind": "octaves" if i1 == 0 else "fifths", "time": float(t)})
                prev = (na, nb)
    return out


@dataclass
class Analysis:
    key: Key
    keys: List[Key]                         # per bar
    slots: List[BeatSlot]
    chords: List[ChordLabel]
    melody_part: List[Optional[int]]        # per slot
    melody: List[TNote]
    phrases: List[Phrase]
    cadences: List[Cadence]
    tension: np.ndarray
    motifs: List[Dict] = field(default_factory=list)
    warnings: List[Dict] = field(default_factory=list)
    parallels: List[Dict] = field(default_factory=list)
    timeline: Optional[Timeline] = None

    def _starts(self, name: str) -> List[float]:
        cache = self.__dict__.setdefault("_cache", {})
        if name not in cache:
            src = {"slots": self.slots, "chords": self.chords}.get(name)
            if src is not None:
                cache[name] = [x.start for x in src]
            else:
                cache[name] = [p.start for p in self.phrases]
        return cache[name]

    def slot_at(self, t: float) -> int:
        return max(0, min(len(self.slots) - 1, bisect.bisect_right(self._starts("slots"), float(t) + 1e-9) - 1))

    def chord_at(self, t: float) -> Optional[ChordLabel]:
        k = bisect.bisect_right(self._starts("chords"), float(t) + 1e-9) - 1
        return self.chords[k] if k >= 0 else None

    def tension_at(self, t: float) -> float:
        return float(self.tension[self.slot_at(t)]) if len(self.tension) else 0.0

    def melody_part_at(self, t: float) -> Optional[int]:
        return self.melody_part[self.slot_at(t)] if self.melody_part else None

    def phrase_at(self, t: float) -> Optional[Phrase]:
        if not self.phrases:
            return None
        k = bisect.bisect_right(self._starts("phrases"), float(t) + 1e-9) - 1
        if k < 0:
            return None
        return self.phrases[k]

    def modulations(self) -> List[Tuple[int, Key]]:
        out: List[Tuple[int, Key]] = []
        for m, k in enumerate(self.keys):
            if not out or out[-1][1] != k:
                out.append((m, k))
        return out

    def melody_share(self) -> List[Tuple[str, float]]:
        tl = self.timeline
        c = Counter(p for p in self.melody_part if p is not None)
        tot = sum(c.values()) or 1
        names = [tl.parts[p].instrument if tl else str(p) for p in range(max(c) + 1)] if c else []
        agg: Dict[str, float] = {}
        for p, v in c.items():
            agg[names[p]] = agg.get(names[p], 0.0) + v / tot
        return sorted(agg.items(), key=lambda kv: -kv[1])

    def bar_label(self, m: int) -> int:
        tl = self.timeline
        return tl.measures[m].number if tl and m < len(tl.measures) else m + 1

    def progression_by_bar(self, max_bars: int = 400) -> List[Tuple[int, List[str]]]:
        rows: Dict[int, List[str]] = {}
        for c in self.chords:
            rows.setdefault(c.measure, []).append(c.roman)
        return [(m, rows[m]) for m in sorted(rows)[:max_bars]]

    def to_dict(self) -> Dict:
        return {
            "key": self.key.name, "key_confidence": round(self.key.score, 3),
            "modulations": [{"bar": self.bar_label(m), "key": k.name} for m, k in self.modulations()],
            "chords": [{"start": c.start, "end": c.end, "bar": self.bar_label(c.measure), "beat": c.beat, "symbol": c.symbol,
                        "roman": c.roman, "function": c.function, "key": c.key.short, "confidence": round(c.confidence, 3)}
                       for c in self.chords],
            "phrases": [{"start": p.start, "end": p.end, "bars": [self.bar_label(p.first_measure), self.bar_label(p.last_measure)],
                         "peak": p.peak, "peak_pitch": p.peak_pitch, "cadence": p.cadence} for p in self.phrases],
            "cadences": [{"bar": self.bar_label(c.measure), "time": c.time, "kind": c.kind, "key": c.key.name,
                          "chords": list(c.chords)} for c in self.cadences],
            "melody_share": [{"instrument": n, "share": round(s, 3)} for n, s in self.melody_share()],
            "tension": [round(float(x), 3) for x in self.tension],
            "tension_peak_bar": self.bar_label(self.slots[int(np.argmax(self.tension))].measure) if len(self.tension) else None,
            "motifs": self.motifs, "warnings": self.warnings, "parallels": self.parallels[:50],
        }

    def to_markdown(self, max_bars: int = 64) -> str:
        tl = self.timeline
        L = ["### Musical analysis", f"**Key:** {self.key.name} (confidence {self.key.score:.2f})"]
        mods = self.modulations()
        if len(mods) > 1:
            L.append("**Key areas:** " + " → ".join(f"bar {self.bar_label(m)}: {k.name}" for m, k in mods))
        if tl is not None:
            L.append(f"**Length:** {len(tl.measures)} bars, {len(tl.parts)} part(s)")
        if self.phrases:
            L.append(f"**Phrases ({len(self.phrases)}):** " + "; ".join(
                f"bars {self.bar_label(p.first_measure)}–{self.bar_label(p.last_measure)}" + (f" ({p.cadence})" if p.cadence else "")
                for p in self.phrases[:24]))
        if self.cadences:
            kinds = Counter(c.kind for c in self.cadences)
            L.append("**Cadences:** " + ", ".join(f"{v}× {k}" for k, v in kinds.most_common()) + " — " + "; ".join(
                f"bar {self.bar_label(c.measure)} {c.kind} ({c.chords[0]}→{c.chords[1]})" for c in self.cadences[:12]))
        share = self.melody_share()
        if share and tl is not None and len(tl.parts) > 1:
            L.append("**Melody carried by:** " + ", ".join(f"{n} {100 * s:.0f}%" for n, s in share[:6]))
        if self.melody:
            lo = min(n.pitch for n in self.melody)
            hi = max(n.pitch for n in self.melody)
            steps = sum(1 for a, b in zip(self.melody, self.melody[1:]) if abs(b.pitch - a.pitch) <= 2)
            L.append(f"**Melody:** range {pc_name(lo, self.key.flats)}{lo // 12 - 1}–{pc_name(hi, self.key.flats)}{hi // 12 - 1} "
                     f"({hi - lo} semitones), {100 * steps / max(1, len(self.melody) - 1):.0f}% stepwise motion")
        if len(self.tension):
            pk = int(np.argmax(self.tension))
            c = self.chord_at(self.slots[pk].start)
            L.append(f"**Point of highest tension:** bar {self.bar_label(self.slots[pk].measure)}"
                     + (f" ({c.roman} = {c.symbol})" if c else ""))
        for m in self.motifs[:2]:
            L.append(f"**Motif:** {m['length']} notes, intervals {m['intervals']}, heard {m['count']}× (bars {m['measures'][:8]})")
        prog = self.progression_by_bar(max_bars)
        if prog:
            L.append("**Harmony (Roman numerals per bar):**")
            line = []
            for m, chs in prog:
                line.append(f"{self.bar_label(m)}: {' '.join(chs)}")
            L.append("`" + " | ".join(line) + "`")
        for w in self.warnings[:8]:
            L.append(f"⚠️ {w['message']}")
        if self.parallels:
            kinds = Counter(p["kind"] for p in self.parallels)
            L.append("Voice leading: " + ", ".join(f"{v} parallel {k}" for k, v in kinds.items()))
        return "\n\n".join(L)


def analyze(tl: Timeline, use_fermatas: bool = True) -> Analysis:
    key = estimate_key(tl)
    keys = local_keys(tl, key)
    slots = beat_slots(tl)
    chords = chord_analysis(tl, keys, slots)
    mel_parts = melody_parts(tl, slots)
    melody = melody_line(tl, slots, mel_parts)
    phrases = segment_phrases(tl, melody, chords, use_fermatas=use_fermatas)
    cadences = detect_cadences(tl, phrases, chords, melody)
    tension = tension_curve(tl, slots, chords, melody, phrases)
    return Analysis(key=key, keys=keys, slots=slots, chords=chords, melody_part=mel_parts, melody=melody, phrases=phrases,
                    cadences=cadences, tension=tension, motifs=find_motifs(melody), warnings=range_warnings(tl),
                    parallels=parallel_motion(tl), timeline=tl)


def analyze_score(score, use_fermatas: bool = True) -> Analysis:
    from .timeline import build_timeline
    return analyze(build_timeline(score), use_fermatas=use_fermatas)
