"""Instrument identification for multi-part scores."""
from __future__ import annotations

import difflib
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# (name variants, canonical name, GM program, semitones from written to sounding)
INSTRUMENT_TABLE: List[Tuple[Sequence[str], str, int, int]] = [
    (("violin", "violino", "violine", "vln", "vl", "vn", "violins", "violini", "violon", "v-ni", "vni"), "Violin", 40, 0),
    (("viola", "vla", "va", "viole", "bratsche", "v-le", "vle"), "Viola", 41, 0),
    (("violoncello", "cello", "vc", "vcl", "vlc", "celli", "violoncelle", "v-c"), "Cello", 42, 0),
    (("contrabass", "double bass", "bass", "cb", "db", "kontrabass", "contrabbasso", "basso", "c-b"), "Contrabass", 43, -12),
    (("flute", "flauto", "fl", "flöte", "flote", "flauti", "flutes"), "Flute", 73, 0),
    (("piccolo", "picc", "ottavino", "flauto piccolo"), "Piccolo", 72, 12),
    (("oboe", "ob", "hautbois", "oboi"), "Oboe", 68, 0),
    (("english horn", "cor anglais", "corno inglese", "eh", "e.h."), "English Horn", 69, -7),
    (("clarinet", "clarinetto", "cl", "klarinette", "clarinette", "clarinetti", "clar"), "Clarinet", 71, -2),
    (("bass clarinet", "clarinetto basso", "b. cl", "bcl"), "Bass Clarinet", 71, -14),
    (("bassoon", "fagotto", "bsn", "fg", "fagott", "basson", "fagotti", "fag"), "Bassoon", 70, 0),
    (("contrabassoon", "contrafagotto", "cbsn", "kfg"), "Contrabassoon", 70, -12),
    (("horn", "corno", "hn", "cor", "corni", "french horn", "horns", "waldhorn", "hrn"), "Horn", 60, -7),
    (("trumpet", "tromba", "tpt", "tr", "trp", "trompete", "trombe", "trompette", "tr-be", "trbe"), "Trumpet", 56, -2),
    (("trombone", "tbn", "trb", "pos", "posaune", "tromboni", "tr-ni", "trni"), "Trombone", 57, 0),
    (("tuba", "tba", "basstuba"), "Tuba", 58, 0),
    (("timpani", "timp", "pauken", "kettledrums", "tymp"), "Timpani", 47, 0),
    (("piano", "pno", "pianoforte", "klavier", "pf", "p-no", "pfte"), "Piano", 0, 0),
    (("harpsichord", "cembalo", "clavecin", "hpschd"), "Harpsichord", 6, 0),
    (("organ", "org", "orgel", "orgue"), "Organ", 19, 0),
    (("harp", "hp", "arpa", "harfe"), "Harp", 46, 0),
    (("guitar", "gtr", "chitarra", "gitarre", "guitare"), "Guitar", 24, -12),
    (("soprano", "sop", "s", "sopran", "cantus"), "Soprano", 52, 0),
    (("alto", "a", "altus", "mezzo", "mezzo-soprano"), "Alto", 52, 0),
    (("tenor", "t", "ten"), "Tenor", 52, -12),
    (("bass voice", "b", "bassus", "baritone", "bar"), "Bass Voice", 52, 0),
    (("choir", "chorus", "coro", "chor", "voice", "voices", "satb"), "Choir", 52, 0),
    (("alto saxophone", "alto sax", "a. sax", "asax", "sax alto"), "Alto Saxophone", 65, -9),
    (("tenor saxophone", "tenor sax", "t. sax", "tsax"), "Tenor Saxophone", 66, -14),
    (("soprano saxophone", "soprano sax", "s. sax"), "Soprano Saxophone", 64, -2),
    (("baritone saxophone", "bari sax", "b. sax"), "Baritone Saxophone", 67, -21),
    (("saxophone", "sax"), "Alto Saxophone", 65, -9),
    (("glockenspiel", "glock", "bells", "campanelli"), "Glockenspiel", 9, 24),
    (("xylophone", "xyl", "xilofono"), "Xylophone", 13, 12),
    (("marimba", "mar"), "Marimba", 12, 0),
    (("vibraphone", "vib", "vibes"), "Vibraphone", 11, 0),
    (("celesta", "cel"), "Celesta", 8, 12),
    (("accordion", "acc", "fisarmonica", "akkordeon"), "Accordion", 21, 0),
    (("recorder", "blockflöte", "flauto dolce"), "Recorder", 74, 0),
    (("snare drum", "snare", "percussion", "perc", "drums", "tamburo"), "Percussion", 0, 0),
    (("cymbals", "piatti", "becken"), "Percussion", 0, 0),
    (("bass drum", "gran cassa", "grosse trommel"), "Percussion", 0, 0),
    (("euphonium", "euph", "baritone horn"), "Euphonium", 58, 0),
    (("cornet", "cornetto", "cornet à pistons"), "Cornet", 56, -2),
    (("mandolin", "mandolino"), "Mandolin", 25, 0),
    (("banjo",), "Banjo", 105, 0),
    (("electric bass", "bass guitar", "e. bass"), "Electric Bass", 33, -12),
    (("synth", "synthesizer", "keyboard", "keys"), "Synth", 80, 0),
]
PERCUSSION_NAMES = {"Percussion"}

KEY_TRANSPOSE = {  # "in X" markings: written to sounding semitones
    "bb": -2, "b♭": -2, "b": -2, "sib": -2, "a": -3, "la": -3, "f": -7, "fa": -7, "eb": -9, "e♭": -9, "es": -9, "mib": -9,
    "d": 2, "re": 2, "g": -5, "sol": -5, "c": 0, "do": 0, "e": -8, "ab": -4, "as": -4, "lab": -4,
}

D39_ALIASES = {"v-ni", "vni", "v-le", "vle", "v-c", "c-b", "fag", "tr-be", "trbe", "tr-ni", "trni", "p-no", "pfte"}
if os.environ.get("OMR_D39_ALIASES", "1") == "0":
    INSTRUMENT_TABLE = [(tuple(v for v in variants if v not in D39_ALIASES), canon, program, transpose)
                        for variants, canon, program, transpose in INSTRUMENT_TABLE]

PLAUSIBLE_KEYS = {
    "Clarinet": {"bb", "b", "sib", "a", "la", "eb", "es", "mib", "c", "do"},
    "Bass Clarinet": {"bb", "b", "sib", "a"},
    "Trumpet": {"bb", "b", "sib", "c", "do", "d", "re", "eb", "es", "f", "fa", "a"},
    "Cornet": {"bb", "b", "sib", "a", "eb", "es"},
    "Horn": {"f", "fa", "eb", "es", "e", "d", "re", "c", "do", "g", "sol", "a", "bb", "b"},
    "English Horn": {"f", "fa"},
    "Alto Saxophone": {"eb", "es"}, "Tenor Saxophone": {"bb", "b"}, "Baritone Saxophone": {"eb", "es"}, "Soprano Saxophone": {"bb", "b"},
}

CLEF_DEFAULT = {"G2": ("Violin", 40, 0), "G1": ("Violin", 40, 0), "F4": ("Cello", 42, 0), "F3": ("Cello", 42, 0), "F5": ("Contrabass", 43, -12),
                "C3": ("Viola", 41, 0), "C4": ("Cello", 42, 0), "C1": ("Soprano", 52, 0), "C2": ("Alto", 52, 0), "C5": ("Tenor", 52, -12)}


@dataclass
class InstrumentGuess:
    name: str
    program: int
    transpose: int
    source: str
    text: str = ""
    score: float = 0.0
    is_percussion: bool = False
    group: Optional[str] = None
    staff_role: str = ''                   # 'upper' / 'lower' for the two staves of a grand staff


def _normalise(text: str) -> str:
    text = text.lower().replace("♭", "b").replace("♯", "#")
    text = re.sub(r"[^a-z0-9#.\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def match_instrument(text: str) -> Optional[InstrumentGuess]:
    norm = _normalise(text)
    if not norm:
        return None
    key_shift = None
    key_name = None
    m = re.search(r"\bin\s+([a-z]{1,3}b?#?)\b", norm) or re.search(r"in\s*([a-g](?:b|#)?)\s*$", norm)
    if m and m.group(1) in KEY_TRANSPOSE:
        key_shift = KEY_TRANSPOSE[m.group(1)]
        key_name = m.group(1)
        norm_base = norm[: m.start()].strip()
    else:
        norm_base = norm
    # "V-le", "V-ni" begin with what the numeral stripping takes for a roman five: both readings are scored
    raw_base = re.sub(r"[.\s]+$", "", norm_base).strip()
    norm_base = re.sub(r"\b(i|ii|iii|iv|v|1|2|3|4|1st|2nd|3rd|solo|tutti|div|a2)\b\.?", " ", norm_base)
    norm_base = re.sub(r"[.\s]+$", "", norm_base).strip()
    best, best_score = None, 0.0
    for norm_base in dict.fromkeys([norm_base, raw_base]):
        for variants, canon, program, transpose in INSTRUMENT_TABLE:
            for v in variants:
                v_norm = v.lower()
                if not norm_base:
                    continue
                if norm_base == v_norm:
                    score = 1.0
                elif len(v_norm) >= 4 and (norm_base.startswith(v_norm) or v_norm in norm_base):
                    score = 0.8 + 0.15 * len(v_norm) / max(len(norm_base), 1)
                else:
                    score = difflib.SequenceMatcher(None, norm_base, v_norm).ratio()
                    if len(v_norm) <= 3 and norm_base != v_norm:
                        score *= 0.7   # short abbreviations must match exactly
                if score > best_score:
                    best, best_score = (canon, program, transpose), score
    if best is None or best_score < 0.72:
        return None
    canon, program, transpose = best
    if key_shift is None and os.environ.get("OMR_INSTR_KEY_AFTER_NAME", "0") == "1":
        for variants, c, _, _ in INSTRUMENT_TABLE:
            if c != canon:
                continue
            for v in sorted(variants, key=len, reverse=True):
                k = norm.find(v.lower())
                if k < 0 or len(v) < 3:
                    continue
                m2 = re.match(r"[.\s]*in\s*([a-g](?:b|#|s|es)?)(?![a-z])", norm[k + len(v):])
                if m2 and m2.group(1) in KEY_TRANSPOSE:
                    key_shift, key_name = KEY_TRANSPOSE[m2.group(1)], m2.group(1)
                    break
            if key_shift is not None:
                break
    plausible = PLAUSIBLE_KEYS.get(canon)
    if key_shift is not None and plausible and key_name in plausible:
        transpose = key_shift
        if canon == "Clarinet" and key_name in ("eb", "es", "mib"):
            transpose = 3  # Eb clarinet sounds a minor third higher
    return InstrumentGuess(name=canon, program=program, transpose=transpose, source="ocr", text=text, score=best_score,
                           is_percussion=canon in PERCUSSION_NAMES)


def _tesseract_cmd() -> Optional[str]:
    cands = [os.environ.get("TESSERACT_CMD", ""), r"C:\Program Files\Tesseract-OCR\tesseract.exe", "/usr/bin/tesseract", "tesseract"]
    for c in cands:
        if c and (os.path.exists(c) or c == "tesseract"):
            return c
    return None


OCR_WHITELIST = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.#=0123456789 "


def ocr_text(gray: np.ndarray, psm: int = 7, whitelist: Optional[str] = None) -> str:
    try:
        import pytesseract
    except ImportError:
        return ""
    cmd = _tesseract_cmd()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    if gray.size == 0:
        return ""
    h = gray.shape[0]
    scale = max(1.0, 64.0 / max(h, 1))
    img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else gray
    img = cv2.copyMakeBorder(img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    try:
        return pytesseract.image_to_string(img, config=f"--psm {psm} -c tessedit_char_whitelist={whitelist or OCR_WHITELIST}").strip()
    except Exception:
        return ""


def label_region(page_image: np.ndarray, staff, margin_mult: float = 1.5) -> np.ndarray:
    sp = staff.spacing
    y0 = int(max(0, staff.top - margin_mult * sp))
    y1 = int(min(page_image.shape[0], staff.bottom + margin_mult * sp))
    x1 = int(max(0, staff.x0 - 0.3 * sp))
    return page_image[y0:y1, 0:x1]


def header_region(page_image: np.ndarray, staff, height_mult: float = 10.0) -> np.ndarray:
    sp = staff.spacing
    y0 = int(max(0, staff.top - height_mult * sp))
    y1 = int(max(0, staff.top - 0.3 * sp))
    x1 = int(min(page_image.shape[1], staff.x0 + 0.7 * (staff.x1 - staff.x0)))
    return page_image[y0:y1, 0:x1]


def instrument_from_header(page_image: np.ndarray, staff) -> Optional[InstrumentGuess]:
    region = header_region(page_image, staff)
    if region.size == 0 or region.shape[0] < 4:
        return None
    from .tempo import TEMPO_WORDS, parse_tempo_text
    best: Optional[InstrumentGuess] = None
    for psm in (6, 7):
        text = ocr_text(region, psm=psm)
        for line in text.splitlines():
            line = line.strip()
            if len(line) < 3 or parse_tempo_text(line) is not None:
                continue
            low = line.lower()
            if any(w in low for w, _ in TEMPO_WORDS):
                continue
            g = match_instrument(line)
            if g is not None and (best is None or g.score > best.score):
                best = g
        if best is not None and best.score >= 0.9:
            break
    return best


def _pair_label_region(page_image: np.ndarray, a, b) -> np.ndarray:
    sp = max(a.spacing, b.spacing)
    y0 = int(max(0, min(a.top, b.top) - 1.0 * sp))
    y1 = int(min(page_image.shape[0], max(a.bottom, b.bottom) + 1.0 * sp))
    x1 = int(max(0, min(a.x0, b.x0) - 0.3 * sp))
    return page_image[y0:y1, 0:x1]


def group_label_guess(page_image: np.ndarray, a, b) -> Optional[InstrumentGuess]:
    """The instrument named once for a bracketed pair of staves ("4 Corni (F)"), or None."""
    region = _pair_label_region(page_image, a, b)
    if region.size == 0 or region.shape[1] < 2 * max(a.spacing, b.spacing):
        return None
    best: Optional[InstrumentGuess] = None
    for psm in (7, 6):
        text = ocr_text(region, psm=psm)
        for line in (text.splitlines() if psm == 6 else [text]):
            g = match_instrument(line) if line.strip() else None
            if g is not None and (best is None or g.score > best.score):
                best = g
        if best is not None and best.score >= 0.9:
            break
    if best is not None:
        best.source = "group-label"
    return best


def identify_instruments(page_image: np.ndarray, staves, parts: Sequence[Sequence[int]],
                         first_tokens: Optional[Sequence[Sequence[str]]] = None,
                         header_fallback: bool = False, header_first: bool = False) -> List[InstrumentGuess]:
    """One guess per part (staff position within the system)."""
    import copy
    label: List[Optional[InstrumentGuess]] = []
    for pi, staff_ids in enumerate(parts):
        votes: Dict[str, Tuple[InstrumentGuess, float]] = {}
        if header_first and staff_ids:
            g = instrument_from_header(page_image, staves[staff_ids[0]])
            if g is not None:
                g.source = "header"
                votes[g.name] = (g, 10.0)
        for k, si in enumerate(staff_ids[:3] if not votes else []):  # full name on the first system, abbreviations later
            s = staves[si]
            region = label_region(page_image, s)
            if region.shape[1] < 2 * s.spacing:
                continue
            text = ocr_text(region)
            g = match_instrument(text) if text else None
            if g is not None:
                w = g.score * (1.5 if k == 0 else 1.0)
                if g.name not in votes or votes[g.name][1] < w:
                    votes[g.name] = (g, w)
        if not votes and header_fallback and staff_ids:
            g = instrument_from_header(page_image, staves[staff_ids[0]])
            if g is not None:
                g.source = "header"
                votes[g.name] = (g, g.score)
        label.append(max(votes.values(), key=lambda t: t[1])[0] if votes else None)
    for pi in range(len(parts) - 1):
        if label[pi] is not None or label[pi + 1] is not None:
            continue
        if len(parts[pi]) != 1 or len(parts[pi + 1]) != 1:
            continue
        a, b = staves[parts[pi][0]], staves[parts[pi + 1][0]]
        if getattr(a, "system", 0) != getattr(b, "system", 0):
            continue
        best = group_label_guess(page_image, a, b)
        if best is not None:
            label[pi] = best
            label[pi + 1] = copy.copy(best)
    guesses: List[InstrumentGuess] = []
    for pi, staff_ids in enumerate(parts):
        if label[pi] is not None:
            guesses.append(label[pi])
            continue
        clef = None
        toks = first_tokens[pi] if first_tokens is not None and pi < len(first_tokens) else staves[staff_ids[0]].tokens
        for t in toks:
            if t.startswith("clef-"):
                clef = t[5:]
                break
        if len(parts) == 1:
            guesses.append(InstrumentGuess(name="Piano", program=0, transpose=0, source="default"))
        else:
            name, program, transpose = CLEF_DEFAULT.get(clef or "G2", ("Piano", 0, 0))
            guesses.append(InstrumentGuess(name=name, program=program, transpose=transpose, source="clef"))
    voices = {"Soprano", "Alto", "Tenor", "Bass Voice", "Choir"}
    if sum(1 for g in guesses if g.name in voices) >= 2:
        for g in guesses:
            if g.name == "Contrabass" and g.source == "ocr" and "bass" in g.text.lower():
                g.name, g.program, g.transpose = "Bass Voice", 52, 0
    return guesses


def identify_group_instrument(page_image: np.ndarray, staves, staff_ids: Sequence[int]) -> InstrumentGuess:
    """The instrument of a brace-joined pair of staves (its label is printed once); default piano."""
    upper, lower = staves[staff_ids[0]], staves[staff_ids[-1]]
    sp = upper.spacing
    y0 = int(max(0, upper.top - 1.0 * sp))
    y1 = int(min(page_image.shape[0], lower.bottom + 1.0 * sp))
    x1 = int(max(0, min(upper.x0, lower.x0) - 0.3 * sp))
    region = page_image[y0:y1, 0:x1]
    best: Optional[InstrumentGuess] = None
    if region.size and region.shape[1] >= 2 * sp:
        for psm in (7, 6):
            text = ocr_text(region, psm=psm)
            for line in (text.splitlines() if psm == 6 else [text]):
                g = match_instrument(line) if line.strip() else None
                if g is not None and (best is None or g.score > best.score):
                    best = g
            if best is not None and best.score >= 0.9:
                break
    if best is None:
        best = InstrumentGuess(name="Piano", program=0, transpose=0, source="brace")
    best.group = best.name
    return best


# written key - concert key (in fifths): written to sounding semitones
FIFTHS_TO_TRANSPOSE = {2: -2, 3: -3, 1: -7, 5: -9, -2: 2, 4: -4}   # Bb, A, F, Eb(alto sax), D, Ab


def infer_transpositions_from_keys(guesses: Sequence[InstrumentGuess], part_tokens: Sequence[Sequence[str]]) -> List[str]:
    """Transpositions inferred from each part's key against the ensemble's; returns notes describing them."""
    from omr.music.semantic import KEY_FIFTHS
    fifths = []
    for toks in part_tokens:
        k = next((KEY_FIFTHS.get(t.split("-", 1)[1]) for t in toks if t.startswith("keySignature-")), None)
        fifths.append(k)
    known = [f for f in fifths if f is not None]
    if len(known) < 2:
        return []
    from collections import Counter
    concert = Counter(known).most_common(1)[0][0]
    notes = []
    for g, f in zip(guesses, fifths):
        if f is None or g.source in ("ocr", "slot") or g.group:
            continue
        diff = f - concert
        if diff == 0 or diff not in FIFTHS_TO_TRANSPOSE:
            continue
        semis = FIFTHS_TO_TRANSPOSE[diff]
        label = {2: "B-flat", 3: "A", 1: "F", 5: "E-flat", -2: "D", 4: "A-flat"}[diff]
        g.transpose = semis
        g.source = "key-signature"
        g.name = f"{g.name} (in {label})"
        notes.append(f"part '{g.name}': key {diff:+d} fifths vs ensemble -> transposition {semis:+d}")
    return notes
