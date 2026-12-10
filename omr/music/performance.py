"""The AI performer: expressive, personalised rendering of a score."""
from __future__ import annotations

import bisect
import json
import math
import random
import re
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .analysis import Analysis, analyze
from .timeline import Performance, Timeline, TempoMap, articulation_factor, default_mix

SUSTAINED = {"strings", "woodwind", "brass", "voice", "organ", "synth"}
VIBRATO_FAMILIES = {"strings", "voice"}
TEMPO_RULES = ["phrase_rubato", "final_ritard", "cadence_ritard", "tension_tempo"]
VELOCITY_RULES = ["phrase_dynamics", "tension_dynamics", "metric_accent", "backbeat", "melodic_charge", "high_loud",
                  "duration_contrast", "melody_lead", "bass_support"]
# melodic charge by semitones above the chord root (after Sundberg)
CHARGE = {0: 0.0, 7: 1.0, 5: 1.5, 2: 2.0, 9: 3.0, 4: 4.0, 10: 2.5, 3: 3.5, 11: 5.0, 8: 4.5, 1: 5.5, 6: 6.0}


@dataclass
class PerformanceProfile:
    name: str = "natural"
    description: str = ""
    tempo_scale: float = 1.0
    phrase_rubato: float = 0.04
    final_ritard: float = 0.3
    cadence_ritard: float = 0.08
    tension_tempo: float = 0.02
    fermata_hold: float = 1.8
    phrase_dynamics: float = 8.0
    tension_dynamics: float = 6.0
    metric_accent: float = 5.0
    backbeat: float = 0.0
    melodic_charge: float = 3.0
    high_loud: float = 2.0
    duration_contrast: float = 3.0
    melody_lead: float = 6.0
    bass_support: float = 2.0
    dynamic_range: float = 1.0
    velocity_offset: float = 0.0
    legato: float = 0.2
    staccato_len: float = 0.5
    leap_detach: float = 0.08
    phrase_end_lift: float = 0.12
    swing: float = 0.0
    inegale: float = 0.0
    melody_lead_ms: float = 12.0
    chord_spread_ms: float = 0.0
    timing_jitter_ms: float = 5.0
    velocity_jitter: float = 2.5
    pedal: str = "score"           # none | score | auto
    vibrato: float = 0.3
    expression: bool = True
    reverb: int = 50
    seed: int = 0
    base_style: str = ""

    def scaled(self, k: float) -> "PerformanceProfile":
        p = PerformanceProfile(**asdict(self))
        for f in TEMPO_RULES + VELOCITY_RULES + ["legato", "leap_detach", "phrase_end_lift", "swing", "inegale",
                                                 "melody_lead_ms", "chord_spread_ms", "timing_jitter_ms", "velocity_jitter",
                                                 "vibrato", "velocity_offset"]:
            setattr(p, f, getattr(p, f) * k)
        p.dynamic_range = 1.0 + (self.dynamic_range - 1.0) * k
        p.tempo_scale = 1.0 + (self.tempo_scale - 1.0) * k
        return p

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_dict(d: Dict) -> "PerformanceProfile":
        names = {f.name for f in fields(PerformanceProfile)}
        return PerformanceProfile(**{k: v for k, v in d.items() if k in names})

    @staticmethod
    def load(path: str) -> "PerformanceProfile":
        with open(path, "r", encoding="utf-8") as f:
            return PerformanceProfile.from_dict(json.load(f))

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path


def _p(name: str, desc: str, **kw) -> PerformanceProfile:
    return PerformanceProfile(name=name, description=desc, base_style=name, **kw)


STYLES: Dict[str, PerformanceProfile] = {
    "literal": _p("literal", "exactly as written: no rubato, notated dynamics only", phrase_rubato=0, final_ritard=0,
                  cadence_ritard=0, tension_tempo=0, phrase_dynamics=0, tension_dynamics=0, metric_accent=0, melodic_charge=0,
                  high_loud=0, duration_contrast=0, melody_lead=0, bass_support=0, legato=0, leap_detach=0, phrase_end_lift=0,
                  melody_lead_ms=0, timing_jitter_ms=0, velocity_jitter=0, vibrato=0, expression=False, reverb=30),
    "natural": _p("natural", "a musical, unmannered reading"),
    "baroque": _p("baroque", "light, articulated, notes inegales, terraced dynamics, cadential broadening",
                  phrase_rubato=0.015, final_ritard=0.25, cadence_ritard=0.07, tension_tempo=0.01, phrase_dynamics=4,
                  tension_dynamics=4, metric_accent=8, melodic_charge=3, legato=-0.35, leap_detach=0.15, phrase_end_lift=0.2,
                  inegale=0.35, melody_lead=4, melody_lead_ms=0, vibrato=0.0, pedal="none", reverb=55),
    "classical": _p("classical", "elegant and balanced: clear phrasing, moderate rubato, singing melody",
                    phrase_rubato=0.035, final_ritard=0.3, cadence_ritard=0.08, phrase_dynamics=9, tension_dynamics=6,
                    metric_accent=6, legato=0.15, melody_lead=8, vibrato=0.2, reverb=45),
    "romantic": _p("romantic", "expansive rubato, wide dynamics, rolled chords, singing legato, pedal",
                   phrase_rubato=0.11, final_ritard=0.45, cadence_ritard=0.15, tension_tempo=0.06, phrase_dynamics=16,
                   tension_dynamics=12, metric_accent=3, melodic_charge=5, dynamic_range=1.25, legato=0.6, leap_detach=0.04,
                   melody_lead=12, melody_lead_ms=20, chord_spread_ms=18, pedal="auto", vibrato=0.6, reverb=70),
    "impressionist": _p("impressionist", "veiled colours: soft, blurred pedal, floating time",
                        tempo_scale=0.92, phrase_rubato=0.09, final_ritard=0.4, cadence_ritard=0.06, phrase_dynamics=9,
                        tension_dynamics=6, metric_accent=1, dynamic_range=0.8, velocity_offset=-8, legato=0.8,
                        chord_spread_ms=25, pedal="auto", vibrato=0.4, reverb=90),
    "jazz": _p("jazz", "swing eighths, backbeat, laid-back phrasing", phrase_rubato=0.01, final_ritard=0.15,
               cadence_ritard=0.02, metric_accent=-2, backbeat=6, swing=0.65, legato=0.25, melody_lead=7,
               timing_jitter_ms=8, velocity_jitter=4, vibrato=0.1, reverb=35),
    "ragtime": _p("ragtime", "straight eighths, steady two-step pulse, crisp left hand, singing tune",
                  phrase_rubato=0.012, final_ritard=0.2, cadence_ritard=0.03, tension_tempo=0.0, phrase_dynamics=7,
                  tension_dynamics=4, metric_accent=7, melodic_charge=3, legato=0.05, leap_detach=0.1, melody_lead=8,
                  bass_support=3, timing_jitter_ms=4, velocity_jitter=3, vibrato=0.0, reverb=40),
    "march": _p("march", "strict pulse, strong downbeats, crisp articulation", phrase_rubato=0.0, final_ritard=0.1,
                cadence_ritard=0.02, tension_tempo=0.0, metric_accent=12, dynamic_range=1.1, legato=-0.4,
                staccato_len=0.4, phrase_end_lift=0.15, timing_jitter_ms=3, reverb=40),
    "lullaby": _p("lullaby", "slow, tender, soft and connected", tempo_scale=0.85, phrase_rubato=0.06, final_ritard=0.5,
                  cadence_ritard=0.12, phrase_dynamics=7, tension_dynamics=3, metric_accent=2, dynamic_range=0.7,
                  velocity_offset=-14, legato=0.7, pedal="auto", vibrato=0.3, reverb=65),
    "cinematic": _p("cinematic", "big arcs, huge dynamics, lush legato and hall reverb", tempo_scale=0.95,
                    phrase_rubato=0.08, final_ritard=0.5, cadence_ritard=0.12, tension_tempo=0.05, phrase_dynamics=20,
                    tension_dynamics=16, dynamic_range=1.4, legato=0.6, melody_lead=10, vibrato=0.7, reverb=95),
    "chamber": _p("chamber", "intimate and conversational: balanced voices, gentle rubato", phrase_rubato=0.045,
                  final_ritard=0.3, cadence_ritard=0.1, phrase_dynamics=10, melody_lead=6, bass_support=3, legato=0.3,
                  vibrato=0.35, reverb=40),
}

COMPOSER_STYLE = {
    "bach": "baroque", "handel": "baroque", "vivaldi": "baroque", "telemann": "baroque", "scarlatti": "baroque",
    "corelli": "baroque", "purcell": "baroque", "mozart": "classical", "haydn": "classical", "clementi": "classical",
    "beethoven": "classical", "schubert": "romantic", "chopin": "romantic", "liszt": "romantic", "schumann": "romantic",
    "brahms": "romantic", "tchaikovsky": "romantic", "rachmaninoff": "romantic", "rachmaninov": "romantic",
    "mahler": "romantic", "dvorak": "romantic", "grieg": "romantic", "mendelssohn": "romantic", "puccini": "romantic",
    "debussy": "impressionist", "ravel": "impressionist", "satie": "impressionist", "faure": "impressionist",
    "sousa": "march", "ellington": "jazz", "gershwin": "jazz", "joplin": "ragtime", "monk": "jazz", "zimmer": "cinematic",
    "williams": "cinematic", "shore": "cinematic", "morricone": "cinematic", "einaudi": "lullaby",
}

LEXICON: List[Tuple[Tuple[str, ...], List[Tuple[str, str, object]], str]] = [
    (("sad", "melancholy", "melancholic", "mournful", "sorrowful", "tragic", "grieving", "somber", "sombre"),
     [("tempo_scale", "*", 0.88), ("velocity_offset", "+", -8), ("legato", "+", 0.3), ("phrase_rubato", "+", 0.03),
      ("final_ritard", "+", 0.15)], "slower, softer, more connected"),
    (("happy", "joyful", "cheerful", "bright", "playful", "sunny", "merry"),
     [("tempo_scale", "*", 1.08), ("metric_accent", "+", 3), ("legato", "+", -0.2), ("velocity_offset", "+", 4)],
     "a little faster, lighter and bouncier"),
    (("dramatic", "intense", "passionate", "fiery", "stormy", "heroic", "epic"),
     [("dynamic_range", "*", 1.25), ("phrase_dynamics", "*", 1.4), ("tension_dynamics", "*", 1.5), ("phrase_rubato", "+", 0.03),
      ("tension_tempo", "+", 0.03)], "wider dynamics and more tension-driven shaping"),
    (("gentle", "tender", "soft", "delicate", "intimate", "sweet", "warm"),
     [("velocity_offset", "+", -10), ("dynamic_range", "*", 0.8), ("legato", "+", 0.3), ("metric_accent", "*", 0.5)],
     "softer, rounder, less accented"),
    (("calm", "peaceful", "serene", "relaxed", "tranquil", "meditative"),
     [("tempo_scale", "*", 0.92), ("velocity_offset", "+", -6), ("phrase_rubato", "*", 0.7), ("legato", "+", 0.3),
      ("metric_accent", "*", 0.5)], "calmer tempo, even and connected"),
    (("dreamy", "floating", "hazy", "ethereal", "atmospheric"),
     [("legato", "+", 0.4), ("pedal", "=", "auto"), ("reverb", "+", 25), ("chord_spread_ms", "+", 15),
      ("phrase_rubato", "+", 0.04), ("metric_accent", "*", 0.3)], "blurred pedal, floating time, more reverb"),
    (("energetic", "lively", "driving", "vigorous", "spirited", "exciting", "brilliant"),
     [("tempo_scale", "*", 1.1), ("metric_accent", "+", 4), ("velocity_offset", "+", 6), ("legato", "+", -0.2)],
     "faster, stronger pulse"),
    (("aggressive", "angry", "powerful", "forceful", "violent", "fierce"),
     [("velocity_offset", "+", 12), ("metric_accent", "+", 6), ("legato", "+", -0.3), ("dynamic_range", "*", 1.2)],
     "louder, harder attacks"),
    (("majestic", "grand", "noble", "stately", "solemn", "regal"),
     [("tempo_scale", "*", 0.93), ("velocity_offset", "+", 6), ("legato", "+", 0.1), ("final_ritard", "+", 0.15),
      ("reverb", "+", 15)], "broader tempo, full sound"),
    (("mysterious", "dark", "eerie", "haunting", "ominous"),
     [("velocity_offset", "+", -8), ("tempo_scale", "*", 0.94), ("pedal", "=", "auto"), ("reverb", "+", 20),
      ("tension_dynamics", "*", 1.4)], "darker and quieter, tension leads"),
    (("singing", "cantabile", "lyrical", "legato", "smooth", "flowing", "connected"),
     [("legato", "+", 0.5), ("melody_lead", "+", 4), ("leap_detach", "*", 0.3), ("vibrato", "+", 0.2)],
     "long singing lines, melody forward"),
    (("detached", "staccato", "crisp", "dry", "articulated", "clean"),
     [("legato", "+", -0.5), ("leap_detach", "+", 0.05), ("reverb", "+", -20)], "shorter, more separated notes"),
    (("rubato", "free", "flexible", "expressive", "romantic", "emotional", "heartfelt"),
     [("phrase_rubato", "+", 0.06), ("cadence_ritard", "+", 0.05), ("phrase_dynamics", "+", 5)], "more rubato and shaping"),
    (("strict", "metronomic", "steady", "robotic", "mechanical", "exact", "precise", "literal"),
     [("phrase_rubato", "=", 0.0), ("cadence_ritard", "=", 0.0), ("tension_tempo", "=", 0.0), ("final_ritard", "*", 0.3),
      ("timing_jitter_ms", "=", 0.0)], "steady tempo, no rubato"),
    (("swing", "swung", "jazzy", "groovy", "bluesy"),
     [("swing", "=", 0.65), ("backbeat", "+", 5), ("metric_accent", "+", -3)], "swung eighths and backbeat"),
    (("bouncy", "dance", "dancing", "waltz", "lilting"),
     [("metric_accent", "+", 5), ("legato", "+", -0.15), ("tempo_scale", "*", 1.03)], "danced: lifted downbeats"),
    (("hall", "cathedral", "church", "spacious", "reverberant", "concert"), [("reverb", "+", 35)], "more room reverb"),
    (("close", "studio", "anechoic"), [("reverb", "+", -30)], "drier, closer sound"),
    (("loud", "forte", "bold", "fortissimo"), [("velocity_offset", "+", 10)], "louder overall"),
    (("quiet", "piano", "pianissimo", "hushed", "whisper"), [("velocity_offset", "+", -12)], "quieter overall"),
    (("fast", "faster", "quick", "quicker", "allegro", "presto", "hurried", "brisk"),
     [("tempo_scale", "*", 1.15)], "faster"),
    (("slow", "slower", "adagio", "largo", "lento", "unhurried", "leisurely"), [("tempo_scale", "*", 0.85)], "slower"),
    (("human", "humanized", "humanised", "natural", "organic", "live"),
     [("timing_jitter_ms", "+", 4), ("velocity_jitter", "+", 2)], "more human micro-variation"),
    (("vibrato",), [("vibrato", "+", 0.4)], "more vibrato"),
    (("pedal", "sustain", "resonant"), [("pedal", "=", "auto")], "automatic sustain pedal"),
    (("ending", "ritardando", "ritard", "rit", "broaden"), [("final_ritard", "+", 0.2)], "a bigger final ritardando"),
]
INTENSIFIERS = {"very": 1.6, "extremely": 2.0, "really": 1.4, "super": 1.6, "so": 1.3, "much": 1.4, "lots": 1.5,
                "lot": 1.5, "more": 1.3, "quite": 1.2, "slightly": 0.5, "somewhat": 0.6, "little": 0.5, "bit": 0.5,
                "touch": 0.4, "less": -0.6, "not": -0.6, "no": -0.6, "without": -0.6}


def profile_from_text(text: str, base: Optional[PerformanceProfile] = None) -> Tuple[PerformanceProfile, List[str]]:
    """A plain-language performance direction as (profile, explanations)."""
    low = text.lower()
    words = re.findall(r"[a-z]+|\d+", low)
    notes: List[str] = []
    prof = None
    for w in words:
        if w in STYLES and w not in ("natural",):
            prof = PerformanceProfile(**asdict(STYLES[w]))
            notes.append(f"style '{w}': {STYLES[w].description}")
            break
        if w in COMPOSER_STYLE:
            st = COMPOSER_STYLE[w]
            prof = PerformanceProfile(**asdict(STYLES[st]))
            notes.append(f"'{w}' -> {st} style: {STYLES[st].description}")
            break
    if prof is None:
        prof = PerformanceProfile(**asdict(base or STYLES["natural"]))
    prof.base_style = prof.base_style or "natural"
    prof.name = "custom"
    prof.description = text.strip()
    for i, w in enumerate(words):
        for keys, ops, expl in LEXICON:
            if w not in keys:
                continue
            k = 1.0
            for j in range(max(0, i - 3), i):
                if words[j] in INTENSIFIERS:
                    k *= INTENSIFIERS[words[j]] if INTENSIFIERS[words[j]] > 0 else 1.0
                    if INTENSIFIERS[words[j]] < 0:
                        k = INTENSIFIERS[words[j]]
            for fname, op, val in ops:
                cur = getattr(prof, fname)
                if op == "=":
                    if k > 0:
                        setattr(prof, fname, val)
                elif op == "+":
                    setattr(prof, fname, type(cur)(cur + val * k) if not isinstance(cur, bool) else cur)
                elif op == "*":
                    setattr(prof, fname, cur * (val ** k))
            notes.append(f"'{w}'{' (x%.1f)' % k if k != 1.0 else ''}: {expl}")
            break
    m = re.search(r"(\d{2,3})\s*(?:bpm|beats)", low)
    if m:
        prof.tempo_scale = -float(m.group(1))       # negative = absolute BPM
        notes.append(f"tempo set to {m.group(1)} BPM")
    prof.legato = float(np.clip(prof.legato, -0.9, 1.2))
    prof.reverb = int(np.clip(prof.reverb, 0, 127))
    prof.tempo_scale = float(np.clip(prof.tempo_scale, 0.4, 2.0)) if prof.tempo_scale > 0 else prof.tempo_scale
    prof.swing = float(np.clip(prof.swing, 0.0, 1.0))
    return prof, notes


def humanize_profile(strength: float) -> PerformanceProfile:
    if strength <= 0:
        return STYLES["literal"]
    p = STYLES["natural"].scaled(min(2.0, 2.0 * strength))
    p.name = f"natural x{strength:.1f}"
    return p


def get_profile(spec) -> PerformanceProfile:
    """Profile from a style name, a JSON file path, a free-text description, or a profile."""
    if isinstance(spec, PerformanceProfile):
        return spec
    if spec is None or spec == "":
        return STYLES["natural"]
    s = str(spec)
    if s.lower() in STYLES:
        return STYLES[s.lower()]
    if s.endswith(".json"):
        return PerformanceProfile.load(s)
    return profile_from_text(s)[0]


def _arch(t: float, s: float, e: float, peak: float) -> float:
    """Phrase arch with mean ~0 over the phrase, peaking at the climax."""
    if e <= s:
        return 0.0
    peak = min(max(peak, s + 0.15 * (e - s)), s + 0.85 * (e - s))
    y = 0.5 * (t - s) / (peak - s) if t < peak else 0.5 + 0.5 * (t - peak) / (e - peak)
    y = min(1.0, max(0.0, y))
    return math.sin(math.pi * y) - 0.64


@dataclass
class RuleContext:
    tl: Timeline
    an: Analysis
    grid: np.ndarray
    T: Dict[str, np.ndarray]
    V: Dict[str, np.ndarray]
    melody: np.ndarray
    bass: np.ndarray
    phrase_last: np.ndarray
    leap_after: np.ndarray
    step_after: np.ndarray
    meter_pos: List[Tuple[float, float, int]]   # per note: (position in bar, beat unit, n beats)


def _tempo_grid(tl: Timeline, base: TempoMap) -> np.ndarray:
    L = float(tl.length)
    step = 0.25 if L <= 4000 else 0.5
    g = set(np.round(np.arange(0.0, L + 1e-9, step), 6).tolist())
    g.update(base.q)
    for t, d in tl.fermatas:
        g.add(float(t))
        g.add(float(t + d))
    return np.array(sorted(x for x in g if x <= L + 1e-9))


def build_features(tl: Timeline, an: Analysis, base: Optional[TempoMap] = None) -> RuleContext:
    base = base or tl.literal_tempo_map(1.0)
    grid = _tempo_grid(tl, base)
    G = len(grid)
    N = len(tl.notes)
    T = {k: np.zeros(G) for k in TEMPO_RULES}
    V = {k: np.zeros(N) for k in VELOCITY_RULES}
    L = float(tl.length)
    phrases = an.phrases
    for ph in phrases:
        sel = (grid >= ph.start) & (grid < ph.end)
        T["phrase_rubato"][sel] += np.array([_arch(x, ph.start, ph.end, ph.peak) for x in grid[sel]])
    for k in range(0, len(phrases) - 1, 2):
        a, b = phrases[k], phrases[k + 1]
        pk = a.peak if a.peak_pitch >= b.peak_pitch else b.peak
        sel = (grid >= a.start) & (grid < b.end)
        T["phrase_rubato"][sel] += 0.5 * np.array([_arch(x, a.start, b.end, pk) for x in grid[sel]])
    # final ritard model of Friberg & Sundberg (1999)
    if tl.measures:
        last = phrases[-1] if phrases else None
        bar = float(tl.measures[-1].nominal)
        span = min(2.0 * bar, 0.45 * (L - last.start)) if last else 2.0 * bar
        span = max(span, min(bar, L))
        r0 = L - span
        sel = grid >= r0
        x = np.clip((grid[sel] - r0) / max(span, 1e-6), 0, 1)
        q, w = 3.0, 0.5
        v = (1 + (w ** q - 1) * x) ** (1 / q)
        T["final_ritard"][sel] = np.log(v) / -math.log(w)        # 0 .. -1
    strength = {"PAC": 1.0, "IAC": 0.7, "HC": 0.6, "DC": 0.5, "PC": 0.8}
    beat = float(tl.measures[0].beat_unit) if tl.measures else 1.0
    cad_times = [(c.time, strength.get(c.kind, 0.5)) for c in an.cadences]
    if not cad_times:
        cad_times = [(p.end - beat, 0.4) for p in phrases[:-1]]
    for ct, st in cad_times:
        if ct > L - 2 * beat:
            continue
        nxt = min([p.start for p in phrases if p.start > ct + 1e-6] or [ct + beat])
        a0 = ct - 2 * beat
        for gi in np.nonzero((grid >= a0) & (grid < nxt))[0]:
            x = grid[gi]
            T["cadence_ritard"][gi] += -st * (min(1.0, (x - a0) / (2 * beat)) if x < ct else 1.0)
    if len(an.tension):
        tens = np.array([an.tension_at(x) for x in grid])
        T["tension_tempo"] = -(tens - tens.mean())
    slot_starts = [s.start for s in an.slots]
    lowest_part: List[Optional[int]] = [None] * len(an.slots)
    low_pitch = [999] * len(an.slots)
    for n in tl.notes:
        if n.grace:
            continue
        i = max(0, bisect.bisect_right(slot_starts, float(n.start)) - 1)
        if i < len(an.slots) and n.pitch < low_pitch[i] and tl.parts[n.part].family not in ("percussion", "timpani"):
            low_pitch[i] = n.pitch
            lowest_part[i] = n.part
    melody = np.zeros(N, dtype=bool)
    bass = np.zeros(N, dtype=bool)
    part_mean: Dict[int, float] = {}
    part_med_dur: Dict[int, float] = {}
    for p in range(len(tl.parts)):
        ps = [n.pitch for n in tl.notes if n.part == p and not n.grace]
        ds = [float(n.duration) for n in tl.notes if n.part == p and not n.grace and not n.ornament]
        part_mean[p] = float(np.mean(ps)) if ps else 60.0
        part_med_dur[p] = float(np.median(ds)) if ds else 1.0
    tens_mean = float(np.mean(an.tension)) if len(an.tension) else 0.0
    meter_pos = []
    by_part: Dict[int, List[int]] = {}
    for i, n in enumerate(tl.notes):
        if not n.chord:
            by_part.setdefault(n.part, []).append(i)
    leap_after = np.zeros(N, dtype=bool)
    step_after = np.zeros(N, dtype=bool)
    phrase_last = np.zeros(N, dtype=bool)
    phrase_ends = [p.end for p in phrases]
    for p, idxs in by_part.items():
        for a, b in zip(idxs, idxs[1:]):
            na, nb = tl.notes[a], tl.notes[b]
            iv = abs(nb.pitch - na.pitch)
            gap = float(nb.start - na.end)
            if iv >= 7 and gap < 0.01:
                leap_after[a] = True
            if 0 < iv <= 2 and abs(gap) < 0.01:
                step_after[a] = True
            k = bisect.bisect_right(phrase_ends, float(na.start) + 1e-9)
            if k < len(phrase_ends) and float(nb.start) >= phrase_ends[k] - 1e-6:
                phrase_last[a] = True
    for i, n in enumerate(tl.notes):
        t = float(n.start)
        si = max(0, min(len(an.slots) - 1, bisect.bisect_right(slot_starts, t) - 1)) if an.slots else 0
        mp = an.melody_part[si] if an.melody_part else None
        melody[i] = mp == n.part
        bass[i] = lowest_part[si] == n.part if an.slots else False
        m = tl.measures[n.measure] if tl.measures else None
        if m is not None:
            pos = float(n.beat) + (float(m.nominal - m.length) if m.index == 0 and m.length < m.nominal else 0.0)
            bu = float(m.beat_unit)
            nb = m.n_beats
        else:
            pos, bu, nb = float(n.start), 1.0, 4
        meter_pos.append((pos, bu, nb))
        if abs(pos) < 1e-6:
            lvl = 1.0
        elif abs(pos / bu - round(pos / bu)) < 1e-6:
            lvl = 0.5 if (nb % 2 == 0 and abs(pos - nb * bu / 2) < 1e-6) else 0.0
        elif abs(pos / (bu / 2) - round(pos / (bu / 2))) < 1e-6:
            lvl = -0.5
        else:
            lvl = -0.8
        V["metric_accent"][i] = lvl
        if nb == 4 and abs(pos / bu - round(pos / bu)) < 1e-6 and int(round(pos / bu)) in (1, 3):
            V["backbeat"][i] = 1.0
        ph = an.phrase_at(t)
        if ph is not None:
            V["phrase_dynamics"][i] = _arch(t, ph.start, ph.end, ph.peak)
        if len(an.tension):
            V["tension_dynamics"][i] = an.tension_at(t) - tens_mean
        if melody[i]:
            c = an.chord_at(t)
            if c is not None:
                V["melodic_charge"][i] = CHARGE[(n.pitch - c.root) % 12] / 6.0 - 0.35
        V["high_loud"][i] = (n.pitch - part_mean[n.part]) / 12.0 * (1.0 if melody[i] else 0.5)
        if not n.grace and not n.ornament:
            V["duration_contrast"][i] = float(np.clip(math.log2(max(float(n.duration), 1e-3) / part_med_dur[n.part]), -2, 2)) / 2
        if len(tl.parts) > 1:
            V["melody_lead"][i] = 1.0 if melody[i] else (-0.5 if not bass[i] else 0.0)
            V["bass_support"][i] = 1.0 if bass[i] and not melody[i] else 0.0
    return RuleContext(tl=tl, an=an, grid=grid, T=T, V=V, melody=melody, bass=bass, phrase_last=phrase_last,
                       leap_after=leap_after, step_after=step_after, meter_pos=meter_pos)


def _resolve_tempo_scale(prof: PerformanceProfile, tl: Timeline) -> float:
    if prof.tempo_scale < 0:
        return float(-prof.tempo_scale) / max(1.0, float(tl.base_tempo))
    return float(prof.tempo_scale)


def perform(tl: Timeline, profile=None, analysis: Optional[Analysis] = None,
            ctx: Optional[RuleContext] = None) -> Performance:
    prof = get_profile(profile)
    an = analysis or (ctx.an if ctx is not None else analyze(tl))
    base = tl.literal_tempo_map(1.0)
    ctx = ctx or build_features(tl, an, base)
    rng = random.Random(prof.seed)
    nrng = np.random.default_rng(prof.seed)
    N = len(tl.notes)
    scale = _resolve_tempo_scale(prof, tl)
    logt = np.zeros(len(ctx.grid))
    for r in TEMPO_RULES:
        logt += getattr(prof, r) * ctx.T[r]
    pts = []
    for gi, q in enumerate(ctx.grid):
        b = base.bpm_at(q) * scale * math.exp(float(logt[gi]))
        if prof.fermata_hold > 1.0 and any(float(t) <= q < float(t + d) for t, d in tl.fermatas):
            b /= prof.fermata_hold
        pts.append((float(q), b))
    tm = TempoMap(pts).compressed(0.002)
    vel = np.array([float(n.velocity) for n in tl.notes])
    vel = 74.0 + (vel - 74.0) * prof.dynamic_range + prof.velocity_offset
    for r in VELOCITY_RULES:
        vel += getattr(prof, r) * ctx.V[r]
    if prof.velocity_jitter > 0:
        vel += nrng.normal(0, prof.velocity_jitter, N)
    for i, n in enumerate(tl.notes):
        if n.grace or n.ornament:
            vel[i] -= 6
        if n.added:
            vel[i] -= 4
    vel = np.clip(np.round(vel), 1, 127).astype(int)
    durf = np.array([articulation_factor(n) for n in tl.notes])
    for i, n in enumerate(tl.notes):
        if n.staccato:
            durf[i] = prof.staccato_len
            continue
        if n.grace or n.ornament:
            continue
        f = durf[i]
        if ctx.step_after[i] or n.legato:
            f = 1.0 + 0.06 * prof.legato if prof.legato > 0 else f * (1.0 + 0.3 * prof.legato)
        elif prof.legato < 0:
            f *= 1.0 + 0.3 * prof.legato
        else:
            f = f + (1.0 - f) * min(1.0, prof.legato)
        if ctx.leap_after[i]:
            f *= 1.0 - prof.leap_detach
        if ctx.phrase_last[i] and not n.fermata:
            f *= 1.0 - prof.phrase_end_lift
        durf[i] = max(0.15, min(1.25, f))
    off_q = np.zeros(N)
    if prof.swing > 0 or prof.inegale > 0:
        for i, n in enumerate(tl.notes):
            pos, bu, nb = ctx.meter_pos[i]
            if abs(bu - 1.0) > 1e-6:
                continue
            frac = pos - math.floor(pos + 1e-9)
            d = float(n.duration)
            amt = prof.swing / 6.0 + prof.inegale * 0.1
            if abs(frac - 0.5) < 1e-6 and d <= 0.5 + 1e-6:
                off_q[i] = amt
                durf[i] *= max(0.3, (d - amt) / d)
            elif abs(frac) < 1e-6 and abs(d - 0.5) < 1e-6:
                durf[i] *= (d + amt) / d
    off_s = np.zeros(N)
    onset_jit: Dict[Tuple[int, Fraction], float] = {}
    for i, n in enumerate(tl.notes):
        if prof.timing_jitter_ms > 0:
            key = (n.part, n.start)
            if key not in onset_jit:
                onset_jit[key] = rng.gauss(0, prof.timing_jitter_ms / 1000.0)
            off_s[i] += onset_jit[key]
        if ctx.melody[i] and len(tl.parts) > 1:
            off_s[i] -= prof.melody_lead_ms / 1000.0
    if prof.chord_spread_ms > 0:
        groups: Dict[Tuple[str, Fraction], List[int]] = {}
        for i, n in enumerate(tl.notes):
            if tl.parts[n.part].family == "keyboard" and not n.grace:
                groups.setdefault((tl.parts[n.part].instrument, n.start), []).append(i)
        for idxs in groups.values():
            if len(idxs) >= 3:
                for k, i in enumerate(sorted(idxs, key=lambda j: tl.notes[j].pitch)):
                    off_s[i] += k * prof.chord_spread_ms / 1000.0
    off_s = np.clip(off_s, -0.04, 0.12)
    cc: Dict[int, List[Tuple[float, int, int]]] = {}
    for pi, p in enumerate(tl.parts):
        lst: List[Tuple[float, int, int]] = []
        if prof.pedal == "score" or (prof.pedal == "auto" and p.family != "keyboard"):
            lst += [(float(t), 64, v) for t, v in tl.pedal.get(pi, [])]
        elif prof.pedal == "auto" and p.family == "keyboard":
            lst += _auto_pedal(tl, an, pi)
        if prof.expression and p.family in SUSTAINED:
            lst += _expression_curve(tl, an, pi, prof)
        if prof.vibrato > 0 and p.family in VIBRATO_FAMILIES:
            lst += _vibrato(tl, pi, prof.vibrato)
        cc[pi] = sorted(lst)
    mix = default_mix(tl, reverb=int(prof.reverb))
    markers: List[Tuple[float, str]] = []
    for k, ph in enumerate(an.phrases):
        markers.append((ph.start, f"Phrase {k + 1} (bar {an.bar_label(ph.first_measure)})"))
    for c in an.cadences:
        markers.append((c.time, f"{c.kind} cadence"))
    for m, key in an.modulations():
        if tl.measures:
            markers.append((float(tl.measures[m].start), f"Key: {key.name}"))
    key_modes = [(float(tl.measures[m].start), key.fifths, key.mode) for m, key in an.modulations()] if tl.measures else []
    perf = Performance(tempo_map=tm, velocity=[int(v) for v in vel], dur_factor=[float(x) for x in durf],
                       offset_s=[float(x) for x in off_s], offset_qn=[float(x) for x in off_q], cc=cc, mix=mix,
                       markers=markers, key_modes=key_modes, profile_name=prof.name)
    perf.report = {
        "profile": prof.name, "description": prof.description,
        "tempo_bpm": [round(min(tm.bpm), 1), round(max(tm.bpm), 1)],
        "duration_s": round(tm.seconds(float(tl.length)), 2),
        "velocity": [int(vel.min()) if N else 0, int(vel.max()) if N else 0],
        "phrases": len(an.phrases), "cadences": len(an.cadences),
        "melody_notes": int(ctx.melody.sum()),
    }
    return perf


def _auto_pedal(tl: Timeline, an: Analysis, pi: int) -> List[Tuple[float, int, int]]:
    out: List[Tuple[float, int, int]] = []
    notes = sorted((float(n.start), float(n.end)) for n in tl.notes if n.part == pi)
    if not notes:
        return out
    phrase_ends = {round(p.end, 4) for p in an.phrases}
    starts = [a for a, _ in notes]
    run_max = []
    m = -1.0
    for _, e in notes:
        m = max(m, e)
        run_max.append(m)
    for c in an.chords:
        k = bisect.bisect_right(starts, c.start + 1e-6) - 1
        if k < 0 or run_max[k] <= c.start + 1e-9:
            continue
        out.append((c.start, 64, 0))
        out.append((c.start + 0.12, 64, 100))
        if round(c.end, 4) in phrase_ends:
            out.append((max(c.start + 0.13, c.end - 0.15), 64, 0))
    out.append((float(tl.length), 64, 0))
    return out


def _expression_curve(tl: Timeline, an: Analysis, pi: int, prof: PerformanceProfile) -> List[Tuple[float, int, int]]:
    out: List[Tuple[float, int, int]] = []
    base = 100
    pts: Dict[float, float] = {}
    step = 0.5
    for t0, t1, kind in tl.hairpins.get(pi, []):
        t0, t1 = float(t0), float(t1)
        if t1 <= t0:
            continue
        k = 0
        while t0 + k * step <= t1 + 1e-9:
            x = (k * step) / max(1e-6, t1 - t0)
            pts[t0 + k * step] = base + (22 * x if kind == "cresc" else -28 * x)
            k += 1
        pts[t1 + step] = base
    arch_amp = min(10.0, prof.phrase_dynamics * 0.6)
    if arch_amp > 0:
        for ph in an.phrases:
            t = ph.start
            while t < ph.end:
                pts.setdefault(round(t, 3), base + arch_amp * _arch(t, ph.start, ph.end, ph.peak))
                t += 1.0
    for t in sorted(pts):
        out.append((t, 11, int(max(30, min(127, round(pts[t]))))))
    return out


def _vibrato(tl: Timeline, pi: int, depth: float) -> List[Tuple[float, int, int]]:
    out: List[Tuple[float, int, int]] = []
    for n in tl.notes:
        if n.part != pi or n.grace or n.chord or float(n.duration) < 1.0:
            continue
        s, d = float(n.start), float(n.duration)
        out.append((s, 1, 0))
        out.append((s + 0.35 * d, 1, int(30 * depth)))
        out.append((s + 0.6 * d, 1, int(70 * depth)))
        out.append((s + d - 0.05, 1, 0))
    return out


def _clusters(times: Sequence[float], pitches: Sequence[int], tol: float) -> List[Tuple[float, List[int], List[int]]]:
    order = sorted(range(len(times)), key=lambda i: times[i])
    out: List[Tuple[float, List[int], List[int]]] = []
    for i in order:
        if out and times[i] - out[-1][0] <= tol:
            out[-1][1].append(pitches[i])
            out[-1][2].append(i)
        else:
            out.append((times[i], [pitches[i]], [i]))
    return out


def align_performance(tl: Timeline, perf_notes: Sequence[Tuple[float, float, int, int]], band: int = 400):
    sc_idx = [i for i, n in enumerate(tl.notes) if not n.grace and not n.ornament]
    s_clusters: Dict[Fraction, List[int]] = {}
    for i in sc_idx:
        s_clusters.setdefault(tl.notes[i].start, []).append(i)
    S = [(t, s_clusters[t]) for t in sorted(s_clusters)]
    P = _clusters([p[0] for p in perf_notes], [p[2] for p in perf_notes], 0.04)
    K, J = len(S), len(P)
    if K == 0 or J == 0:
        return []
    gap = 0.75
    INF = 1e18
    ratio = J / K
    D = [dict() for _ in range(K + 1)]
    B = [dict() for _ in range(K + 1)]
    D[0][0] = 0.0
    for k in range(K + 1):
        center = int(k * ratio)
        lo, hi = max(0, center - band), min(J, center + band)
        for j in range(lo, hi + 1):
            if k == 0 and j == 0:
                continue
            best, arg = INF, None
            if k > 0 and j > 0 and (j - 1) in D[k - 1]:
                sp = {tl.notes[i].pitch for i in S[k - 1][1]}
                pp = set(P[j - 1][1])
                cost = 1.0 - len(sp & pp) / max(1, len(sp | pp))
                v = D[k - 1][j - 1] + cost
                if v < best:
                    best, arg = v, (k - 1, j - 1)
            if k > 0 and j in D[k - 1]:
                v = D[k - 1][j] + gap
                if v < best:
                    best, arg = v, (k - 1, j)
            if j > 0 and (j - 1) in D[k]:
                v = D[k][j - 1] + gap
                if v < best:
                    best, arg = v, (k, j - 1)
            if arg is not None:
                D[k][j] = best
                B[k][j] = arg
    k, j = K, J
    if j not in D[k]:
        j = min(D[k], key=lambda x: abs(x - J)) if D[k] else 0
    pairs = []
    while (k, j) != (0, 0) and j in B[k]:
        pk, pj = B[k][j]
        if pk == k - 1 and pj == j - 1:
            pairs.append((k - 1, j - 1))
        k, j = pk, pj
    pairs.reverse()
    matches = []
    for ks, jp in pairs:
        used = set()
        for si in S[ks][1]:
            for pidx in P[jp][2]:
                if pidx not in used and perf_notes[pidx][2] == tl.notes[si].pitch:
                    matches.append((si, pidx))
                    used.add(pidx)
                    break
    return matches


def read_performance_midi(path: str) -> List[Tuple[float, float, int, int]]:
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(path)
    out = []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            out.append((float(n.start), float(n.end), int(n.pitch), int(n.velocity)))
    out.sort()
    return out


def learn_profile(tl: Timeline, perf_notes, analysis: Optional[Analysis] = None, name: str = "learned",
                  base: Optional[PerformanceProfile] = None, legacy: bool = False) -> Tuple[PerformanceProfile, Dict]:
    """Fit a profile to a recorded performance of the score (MIDI path or note list)."""
    from scipy.optimize import nnls
    if isinstance(perf_notes, str):
        perf_notes = read_performance_midi(perf_notes)
    an = analysis or analyze(tl)
    lit = tl.literal_tempo_map(1.0)
    ctx = build_features(tl, an, lit)
    matches = align_performance(tl, perf_notes)
    prof = PerformanceProfile(**asdict(base or STYLES["literal"]))
    prof.name = name
    rep: Dict = {"matched_notes": len(matches), "score_notes": len(tl.notes), "performed_notes": len(perf_notes)}
    if len(matches) < 8:
        rep["error"] = "too few notes could be aligned"
        return prof, rep
    by_onset: Dict[Fraction, List[float]] = {}
    for si, pj in matches:
        by_onset.setdefault(tl.notes[si].start, []).append(perf_notes[pj][0])
    pts = sorted((float(t), float(np.median(v))) for t, v in by_onset.items())
    ferm = [(float(t), float(t + d)) for t, d in tl.fermatas]
    X, y, hold_obs = [], [], []
    for (q0, s0), (q1, s1) in zip(pts, pts[1:]):
        if s1 - s0 <= 1e-3 or q1 - q0 <= 1e-6:
            continue
        bpm = 60.0 * (q1 - q0) / (s1 - s0)
        lit_bpm = 60.0 * (q1 - q0) / max(1e-6, lit.seconds(q1) - lit.seconds(q0))
        mid = 0.5 * (q0 + q1)
        gi = int(np.clip(np.searchsorted(ctx.grid, mid), 0, len(ctx.grid) - 1))
        feats = [ctx.T[r][gi] for r in TEMPO_RULES]
        if any(a <= q0 < b for a, b in ferm):
            hold_obs.append((feats, math.log(bpm / lit_bpm)))
            continue
        X.append(feats)
        y.append(math.log(bpm / lit_bpm))
    if len(y) >= 4:
        Xa, ya = np.array(X), np.array(y)
        Xm, ym = Xa.mean(axis=0), ya.mean()
        w, _ = nnls(Xa - Xm, ya - ym)
        c = ym - float(Xm @ w)
        for r, v in zip(TEMPO_RULES, w):
            setattr(prof, r, float(v))
        prof.tempo_scale = float(math.exp(c))
        pred = (Xa - Xm) @ w + ym
        rep["tempo_r2"] = float(1 - ((ya - pred) ** 2).sum() / max(1e-12, ((ya - ym) ** 2).sum()))
        rep["tempo_intervals"] = len(y)
    if hold_obs:
        if legacy:
            hs = [math.exp(-obs) for _, obs in hold_obs]
        else:
            c_scale = math.log(prof.tempo_scale) if prof.tempo_scale > 0 else 0.0
            hs = [math.exp(c_scale + sum(getattr(prof, r) * f for r, f in zip(TEMPO_RULES, feats)) - obs)
                  for feats, obs in hold_obs]
        prof.fermata_hold = float(np.clip(np.median(hs), 1.0, 4.0))
    idx = [si for si, _ in matches]
    v_obs = np.array([perf_notes[pj][3] for _, pj in matches], dtype=float)
    v_not = np.array([tl.notes[si].velocity for si in idx], dtype=float) - 74.0
    F = np.column_stack([v_not] + [ctx.V[r][idx] for r in VELOCITY_RULES])
    Fm, vm = F.mean(axis=0), v_obs.mean()
    w, _ = nnls(F - Fm, v_obs - vm)
    # without notated dynamics the range is unidentifiable (constant column)
    has_dyn = float(np.std(v_not)) > 1e-6
    prof.dynamic_range = float(w[0]) if (has_dyn and w[0] > 0) else 1.0
    w_eff = w.copy()
    w_eff[0] = prof.dynamic_range
    for r, v in zip(VELOCITY_RULES, w[1:]):
        setattr(prof, r, float(v))
    prof.velocity_offset = float(vm - 74.0 - float(Fm @ (w if legacy else w_eff)))
    pred = (F - Fm) @ w + vm
    rep["velocity_r2"] = float(1 - ((v_obs - pred) ** 2).sum() / max(1e-12, ((v_obs - vm) ** 2).sum()))
    resid = v_obs - pred
    prof.velocity_jitter = float(np.clip(resid.std() * 0.5, 0, 10))
    perf_tm = TempoMap([(q, 60.0 * (q1 - q) / max(1e-6, s1 - s)) for (q, s), (q1, s1) in zip(pts, pts[1:])] or [(0, 100)])
    ratios, legato_r = [], []
    for si, pj in matches:
        n = tl.notes[si]
        if n.staccato or n.fermata or float(n.duration) <= 0:
            continue
        nominal = perf_tm.seconds(float(n.end)) - perf_tm.seconds(float(n.start))
        if nominal <= 0.02:
            continue
        r = (perf_notes[pj][1] - perf_notes[pj][0]) / nominal
        (legato_r if ctx.step_after[si] else ratios).append(r)
    if legato_r:
        r = float(np.median(legato_r))
        prof.legato = float(np.clip((r - 1.0) / 0.06 if r >= 1.0 else (r - 1.0) / 0.3, -0.9, 1.2))
    rep["articulation_ratio"] = round(float(np.median(ratios)), 3) if ratios else None
    sw = []
    for si, pj in matches:
        n = tl.notes[si]
        pos, bu, nb = ctx.meter_pos[si]
        frac = pos - math.floor(pos + 1e-9)
        if abs(bu - 1.0) < 1e-6 and abs(frac - 0.5) < 1e-6 and float(n.duration) <= 0.5:
            b0 = math.floor(float(n.start) + 1e-9)
            s_b0, s_b1 = perf_tm.seconds(b0), perf_tm.seconds(b0 + 1)
            if s_b1 - s_b0 > 1e-3:
                sw.append((perf_notes[pj][0] - s_b0) / (s_b1 - s_b0))
    if len(sw) >= 6:
        prof.swing = float(np.clip((np.median(sw) - 0.5) * 6.0, 0.0, 1.0))
        rep["swing_ratio"] = round(float(np.median(sw)), 3)
    spreads = []
    for t, ss in by_onset.items():
        if len(ss) >= 2:
            spreads.append(np.std(ss) * 1000.0)
    prof.timing_jitter_ms = float(np.clip(np.median(spreads), 0, 30)) if spreads else 0.0
    prof.melody_lead_ms = 0.0
    prof.description = f"learned from a performance ({len(matches)} aligned notes)"
    rep["profile"] = asdict(prof)
    return prof, rep


def explain_profile(prof: PerformanceProfile) -> str:
    t = f"{prof.tempo_scale:.2f}x tempo" if prof.tempo_scale > 0 else f"{-prof.tempo_scale:.0f} BPM"
    bits = [t, f"rubato {prof.phrase_rubato * 100:.0f}%", f"final ritardando {prof.final_ritard * 100:.0f}%",
            f"phrase dynamics ±{prof.phrase_dynamics:.0f}", f"melody lead +{prof.melody_lead:.0f}",
            f"legato {prof.legato:+.2f}"]
    if prof.swing:
        bits.append(f"swing {prof.swing:.2f}")
    if prof.inegale:
        bits.append(f"inegale {prof.inegale:.2f}")
    if prof.pedal != "score":
        bits.append(f"pedal {prof.pedal}")
    bits.append(f"reverb {prof.reverb}")
    return f"**{prof.name}** — {prof.description}: " + ", ".join(bits)
