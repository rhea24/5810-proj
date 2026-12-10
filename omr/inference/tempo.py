"""Tempo from the page: OCR of tempo words and metronome marks."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .instruments import ocr_text

TEMPO_WORDS = [  # longer / more specific patterns first
    ("prestissimo", 200), ("presto", 176), ("vivacissimo", 172), ("vivace", 160), ("allegrissimo", 168),
    ("allegro molto", 150), ("allegro assai", 150), ("molto allegro", 150), ("allegro vivace", 160),
    ("allegro moderato", 116), ("allegro ma non troppo", 116), ("allegretto", 112), ("allegro", 132),
    ("moderato", 108), ("andantino", 90), ("andante con moto", 92), ("andante", 84), ("larghetto", 66),
    ("adagietto", 72), ("adagio", 66), ("lento", 56), ("largo", 50), ("grave", 42), ("maestoso", 80),
    ("marcia", 112), ("march", 112), ("tempo di valse", 150), ("valse", 150), ("walzer", 150),
    ("langsam", 60), ("schnell", 140), ("lebhaft", 140), ("mässig", 100), ("massig", 100), ("ruhig", 72),
    ("vif", 140), ("lent", 56), ("modéré", 108), ("modere", 108),
]
FUZZY_SAME_LENGTH = os.environ.get("OMR_TEMPO_FUZZY_LEN", "0") == "1"
GLYPH_DOT = os.environ.get("OMR_TEMPO_GLYPH_DOT", "0") == "1"
NOTE_VALUE_BEATS = {"h": 2.0, "q": 1.0, "e": 0.5, "half": 2.0, "quarter": 1.0, "eighth": 0.5}

# a metronome figure without a readable note value is counted in the beat of the metre in force
TEMPO_D41 = os.environ.get("OMR_TEMPO_D41", "0") == "1"
BEAT_QUARTERS = {"C/": 2.0, "2/2": 2.0, "3/2": 2.0, "4/2": 2.0, "6/8": 1.5, "9/8": 1.5, "12/8": 1.5}


def beat_quarters(meter: Optional[str]) -> float:
    if not meter:
        return 1.0
    m = meter.split("-", 1)[1] if meter.startswith("timeSignature-") else meter
    return BEAT_QUARTERS.get(m, 1.0)


def note_value_in_text(text: str) -> Optional[float]:
    t = (text or "").lower().replace("\u2669", "q").replace("\u266a", "e")
    m = re.search(r"\b(h|q|e|half|quarter|eighth)(\.)?\s*[=:]\s*(\d{2,3})\b", t)
    if not m:
        return None
    raw = int(m.group(3))
    beats = NOTE_VALUE_BEATS[m.group(1)] * (1.5 if m.group(2) else 1.0)
    if m.group(1) in ("e", "h") and not (40 <= raw * beats <= 240) and 40 <= raw <= 240:
        return None  # as in parse_tempo_text: no unit was read
    return beats


def metronome_in_quarters(bpm: int, source: str, text: str, meter: Optional[str]) -> int:
    if not TEMPO_D41 or source != "metronome" or bpm is None or bpm <= 0:
        return bpm
    if note_value_in_text(text) is not None:
        return bpm
    return int(round(bpm * beat_quarters(meter)))


TEMPO_D41B = os.environ.get("OMR_TEMPO_D41B", "0") == "1"
GLYPH_BAND_SP = 9.0


def metronome_glyphs(page_image: np.ndarray, staff, x_max_frac: float = 1.0, head_max_sp: float = 1.3) -> List[Tuple[float, int]]:
    """(quarters per note value, page x) of every stemmed note glyph in the band above ``staff``."""
    sp = float(staff.spacing)
    y0, y1 = int(max(0, staff.top - GLYPH_BAND_SP * sp)), int(max(0, staff.top - 0.3 * sp))
    x0 = int(max(0, staff.x0 - 0.5 * sp))
    x1 = int(min(page_image.shape[1], staff.x0 + x_max_frac * (staff.x1 - staff.x0)))
    if y1 - y0 < 3 * sp or x1 - x0 < 3 * sp:
        return []
    region = page_image[y0:y1, x0:x1]
    _, binv = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(binv, connectivity=8)
    out: List[Tuple[float, int]] = []

    def dotted(x, y, w, h) -> bool:
        for j in range(1, n):
            dx, dy, dw, dh, area = (int(v) for v in stats[j])
            cx, cy = cents[j]
            if (0.2 * sp <= dw <= 0.65 * sp and 0.2 * sp <= dh <= 0.65 * sp and area >= 0.5 * dw * dh
                    and x + w <= cx <= x + w + 1.3 * sp and y + 0.5 * h <= cy <= y + h + 0.2 * sp):
                return True
        return False
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i][:4])
        if not (2.6 * sp <= h <= 4.0 * sp and 0.6 * sp <= w <= 1.5 * sp) or y + h >= region.shape[0] - 1:
            continue
        m = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        rows_w = m.sum(axis=1)
        head = m[int(0.6 * h):]
        head_w = float(head.sum(axis=1).max()) if head.size else 0.0
        stem_w = float(np.median(rows_w[: max(1, int(0.45 * h))]))
        if not (0.6 * sp <= head_w <= head_max_sp * sp) or stem_w > 0.35 * sp:
            continue
        pad = cv2.copyMakeBorder(head, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0) * 255
        mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
        cv2.floodFill(pad, mask, (0, 0), 128)
        holes = int((pad == 0).sum())
        hw = m[int(0.55 * h):].sum(axis=1)
        hrows = m[int(0.55 * h):][hw >= 0.5 * hw.max()]
        hcols = np.nonzero(hrows.any(axis=0))[0]
        hbox = hrows[:, hcols.min(): hcols.max() + 1] if hcols.size else hrows
        fill = float(hbox.sum()) / max(1, hbox.size)
        # a solid ellipse inks pi/4 of its box; a hollow head whose hole closes in the scan inks less
        value = 2.0 if (holes >= 0.04 * sp * sp or fill <= 0.70) else 1.0
        if GLYPH_DOT and dotted(x, y, w, h):
            value *= 1.5
        out.append((value, x0 + x))
    return out


def score_glyph_convention(pages) -> Tuple[Optional[float], List[Dict]]:
    """The note value the score's metronome glyphs agree on (None without agreement), and the evidence."""
    evidence: List[Dict] = []
    for pi, page in enumerate(pages):
        staves = getattr(page, "staves", None) or []
        firsts: Dict[int, object] = {}
        for s in staves:
            k = getattr(s, "system", 0)
            if k not in firsts or s.top < firsts[k].top:
                firsts[k] = s
        for k, s in firsts.items():
            for value, x in metronome_glyphs(page.image, s):
                evidence.append({"page": pi, "system": k, "value": value, "x": x})
    if not evidence:
        return None, evidence
    from collections import Counter
    value, n = Counter(e["value"] for e in evidence).most_common(1)[0]
    return (value if n >= 0.75 * len(evidence) else None), evidence


TEMPO_D41C = os.environ.get("OMR_TEMPO_D41C", "1") != "0"


def local_convention(evidence: Sequence[Dict], page: int, k: int = 1) -> Optional[float]:
    """The note value of the glyph nearest to ``page``: the last at or before it, else the first after."""
    if not evidence:
        return None
    before = sorted((e for e in evidence if e["page"] <= page), key=lambda e: (-e["page"], -e.get("system", 0)))
    pool = before[:k] if before else sorted(evidence, key=lambda e: (e["page"], e.get("system", 0)))[:k]
    from collections import Counter
    value, n = Counter(e["value"] for e in pool).most_common(1)[0]
    return value if n >= (2 if len(pool) >= 3 else len(pool)) else None


# a figure at a later system's start is a tempo only with a note glyph, a note letter or '=' / ':' beside it
TEMPO_D42 = os.environ.get("OMR_TEMPO_D42", "1") != "0"


def has_mark_syntax(text: str) -> bool:
    t = text or ""
    return bool(re.search(r"[=:]\s*\d{2,3}|\d{2,3}\s*[=:]", t)) or note_value_in_text(t) is not None


def later_system_tempo_ok(source: str, text: str, glyph: Optional[float]) -> bool:
    if FUZZY_SAME_LENGTH and source not in ("metronome", "default") and source.lower() not in (text or "").lower():
        return False
    if not TEMPO_D42 or source != "metronome":
        return True
    return glyph is not None or has_mark_syntax(text)


def metronome_value(bpm: int, source: str, text: str, glyph: Optional[float] = None, convention: Optional[float] = None) -> int:
    """A metronome reading in quarter bpm: the figure times the note value of its glyph, text or convention."""
    if not (TEMPO_D41B or TEMPO_D41C) or source != "metronome" or bpm is None or bpm <= 0:
        return bpm
    explicit = note_value_in_text(text)
    figure = bpm / explicit if explicit else bpm
    value = glyph or explicit or convention or 1.0
    return int(round(figure * value))


def mark_glyph(page_image: np.ndarray, staff) -> Optional[float]:
    """The note value of the one glyph in the tempo region of ``staff``; None when absent or ambiguous."""
    vals = {v for v, _ in metronome_glyphs(page_image, staff, x_max_frac=0.6)}
    return vals.pop() if len(vals) == 1 else None

# (regex, kind, factor)
RELATIVE_TEMPO_WORDS: List[Tuple[str, str, Optional[float]]] = [
    (r"ritardando|ritard\.?|rit\.?|rallentando|rall\.?", "rit", 0.75),
    (r"a\s*tempo|tempo\s*(?:primo|i|1)|[a-z]?[tl]empo", "a_tempo", None),
    (r"(?:piu|più|plu)\s*mosso", "relative", 1.15),
    (r"meno\s*mosso", "relative", 0.87),
]


@dataclass
class TempoWord:
    word: str
    kind: str
    factor: Optional[float] = None
    bpm: Optional[int] = None
    pos: int = 0


def parse_tempo_text(text: str, bare_number: bool = True) -> Optional[Tuple[int, str]]:
    """(quarter-note bpm, source) read from OCR text; source is 'metronome' or the tempo word matched."""
    t = text.lower().replace("♩", "q").replace("♪", "e").replace("𝅗𝅥", "h")
    m = re.search(r"\b(h|q|e|half|quarter|eighth)(\.)?\s*[=:]\s*(\d{2,3})\b", t)
    if m:
        raw = int(m.group(3))
        beats = NOTE_VALUE_BEATS[m.group(1)] * (1.5 if m.group(2) else 1.0)
        bpm = int(round(raw * beats))
        # the OCR often reads the quarter-note glyph as "e" or "h": trust the letter only if the tempo stays sane
        if m.group(1) in ("e", "h") and not (40 <= bpm <= 240) and 40 <= raw <= 240:
            bpm = raw
        if 20 <= bpm <= 300:
            return bpm, "metronome"
    m = re.search(r"m\.?\s*m\.?\s*[=:]?\s*(\d{2,3})\b", t)
    if m and 20 <= int(m.group(1)) <= 300:
        return int(m.group(1)), "metronome"
    m = re.search(r"[=:]\s*(\d{2,3})\b", t)
    if m and 30 <= int(m.group(1)) <= 240:
        return int(m.group(1)), "metronome"
    for word, bpm in TEMPO_WORDS:
        if word in t:
            return bpm, word
    import difflib
    tokens = re.findall(r"[a-zäöüéè]{4,}", t)
    best, best_r = None, 0.0
    for tok in tokens:
        for word, bpm in TEMPO_WORDS:
            if " " in word:
                continue
            if FUZZY_SAME_LENGTH and abs(len(tok) - len(word)) > 2:
                continue
            r = difflib.SequenceMatcher(None, tok, word).ratio()
            if r > best_r:
                best, best_r = (bpm, word), r
    if best is not None and best_r >= (0.8 if FUZZY_SAME_LENGTH else 0.75):
        return best
    if not bare_number:
        return None
    nums = [int(n) for n in re.findall(r"\d{2,3}", t)]
    nums = [n for n in nums if 40 <= n <= 240]
    if len(nums) == 1:
        return nums[0], "metronome"
    return None


def parse_tempo_word(text: str, absolute: bool = True) -> Optional[TempoWord]:
    t = text.lower()
    for pat, kind, factor in RELATIVE_TEMPO_WORDS:
        m = re.search(rf"(?<![a-z])(?:{pat})(?![a-z])", t)
        if m:
            return TempoWord(word=re.sub(r"\s+", " ", m.group(0)).strip(), kind=kind, factor=factor, pos=m.start())
    if absolute:
        for word, bpm in TEMPO_WORDS:
            m = re.search(rf"(?<![a-z]){re.escape(word)}(?![a-z])", t)
            if m:
                return TempoWord(word=word, kind="absolute", bpm=bpm, pos=m.start())
    return None


def tempo_region(page_image: np.ndarray, staves) -> Optional[np.ndarray]:
    if not staves:
        return None
    s = staves[0]
    sp = s.spacing
    y0 = int(max(0, s.top - 5.5 * sp))
    y1 = int(max(0, s.top - 0.3 * sp))
    x0 = int(max(0, s.x0 - 0.5 * sp))
    x1 = int(min(page_image.shape[1], s.x0 + 0.6 * (s.x1 - s.x0)))
    if y1 - y0 < 2 or x1 - x0 < 10:
        return None
    return page_image[y0:y1, x0:x1]


def clean_text_band(region: np.ndarray, spacing: float) -> np.ndarray:
    _, binv = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binv, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    for i in range(1, n):
        x, y, w_, h_, area = stats[i]
        if h_ > 1.9 * spacing or w_ > 6 * spacing:
            continue
        if area < 3:
            continue
        keep[i] = True
    mask = keep[labels]
    out = np.full_like(region, 255)
    out[mask] = region[mask]
    return out


def _text_band(region: np.ndarray) -> Optional[np.ndarray]:
    ink = (region < 128).sum(axis=1)
    rows = np.nonzero(ink > 2)[0]
    if len(rows) == 0:
        return None
    band = region[max(0, rows.min() - 4): rows.max() + 5]
    cols = np.nonzero((band < 128).sum(axis=0) > 0)[0]
    if len(cols):
        band = band[:, max(0, cols.min() - 6): cols.max() + 7]
    return band


def detect_tempo(page_image: np.ndarray, staves, default: int = 100, bare_number: bool = True) -> Tuple[int, str, str]:
    """Returns (bpm, source, ocr_text); source is 'metronome', the tempo word, or 'default'."""
    raw = tempo_region(page_image, staves)
    if raw is None or raw.size == 0:
        return default, "default", ""
    texts = []
    regions = [clean_text_band(raw, staves[0].spacing), raw]
    for region in regions:
        band = _text_band(region)
        if band is None:
            continue
        for psm in (7, 6):
            text = ocr_text(band, psm=psm)
            if not text:
                continue
            texts.append(text)
            parsed = parse_tempo_text(text, bare_number=bare_number)
            if parsed is not None:
                return parsed[0], parsed[1], text
    # a title ("Sonata No. 40") also contains digits: a bare number counts only when no word was read
    has_words = any(re.search(r"[a-z]{4,}", t.lower()) for t in texts)
    for region in regions:
        band = _text_band(region)
        if band is None:
            continue
        digits = ocr_text(band, psm=7, whitelist="0123456789=. ")
        if not digits:
            continue
        texts.append(digits)
        m = re.search(r"=\s*\.?\s*(\d{2,3})(?!\d)", digits)
        if m is not None and 40 <= int(m.group(1)) <= 240:
            return int(m.group(1)), "metronome", digits
        if m is None and not has_words and bare_number:
            nums = [int(n) for n in re.findall(r"(?<!\d)\d{2,3}(?!\d)", digits) if 40 <= int(n) <= 240]
            if len(nums) == 1:
                return nums[0], "metronome", digits
    return default, "default", " | ".join(texts)


def staff_text_band(page_image: np.ndarray, staves: Sequence, k: int) -> Optional[Tuple[np.ndarray, int, int]]:
    s = staves[k]
    sp = s.spacing
    y1 = int(max(0, s.top - 0.3 * sp))
    y0 = int(max(0, s.top - 5.5 * sp))
    if k > 0:
        y0 = max(y0, int(staves[k - 1].bottom + 1.0 * sp))
    x0 = int(max(0, s.x0 - 0.5 * sp))
    x1 = int(min(page_image.shape[1], s.x1 + 0.5 * sp))
    if y1 - y0 < 1.5 * sp or x1 - x0 < 10:
        return None
    return page_image[y0:y1, x0:x1], x0, y0


def _text_islands(cleaned: np.ndarray, spacing: float, gap: float = 2.0) -> List[Tuple[int, int]]:
    cols = np.nonzero((cleaned < 128).sum(axis=0) > 0)[0]
    if cols.size == 0:
        return []
    out: List[Tuple[int, int]] = []
    start = prev = int(cols[0])
    for c in cols[1:]:
        c = int(c)
        if c - prev > gap * spacing:
            out.append((start, prev + 1))
            start = c
        prev = c
    out.append((start, prev + 1))
    return out


def bar_index_at_x(staff, x: float) -> Optional[int]:
    xs = getattr(staff, "x_positions", None) or []
    toks = getattr(staff, "tokens", None) or []
    if not toks or len(xs) < len(toks):
        return None
    timed = ("note-", "rest-", "gracenote-", "multirest-")
    first = min((xs[i] for i, t in enumerate(toks) if t.startswith(timed)), default=None)
    if first is None:
        return None
    starts = [first] + sorted(xs[i] for i, t in enumerate(toks) if t.startswith("barline") and xs[i] > first)
    return int(min(range(len(starts)), key=lambda i: abs(starts[i] - x)))


def scan_tempo_words(page_image: np.ndarray, staves: Sequence, absolute_from: int = 1, max_islands: int = 8) -> List[Dict]:
    found: List[Dict] = []
    for k, s in enumerate(staves):
        band = staff_text_band(page_image, staves, k)
        if band is None:
            continue
        region, xoff, _ = band
        sp = float(s.spacing)
        cleaned = clean_text_band(region, sp)
        islands = [(a, b) for a, b in _text_islands(cleaned, sp) if 1.5 * sp <= b - a <= 40 * sp]
        for a, b in islands[:max_islands]:
            crop = _text_band(cleaned[:, max(0, a - 4): b + 4])
            if crop is None or crop.shape[0] < 0.5 * sp:
                continue
            text = ocr_text(crop, psm=7)
            if not text or not re.search(r"[a-z]{2,}", text.lower()):
                continue
            w = parse_tempo_word(text, absolute=k >= absolute_from)
            if w is None and re.search(r"[a-z]{3,}", text.lower()):
                # the line reader garbles thin italics in low-resolution scans; single-word mode at 96 px reads them
                big = cv2.resize(crop, None, fx=96.0 / crop.shape[0], fy=96.0 / crop.shape[0],
                                 interpolation=cv2.INTER_CUBIC) if crop.shape[0] < 96 else crop
                text2 = ocr_text(big, psm=8)
                w = parse_tempo_word(text2, absolute=k >= absolute_from) if text2 else None
                if w is not None:
                    text = text2
            if w is None:
                continue
            x = xoff + a + (b - a) * (w.pos / max(1, len(text)))
            found.append({"staff_in_system": k, "word": w.word, "kind": w.kind, "factor": w.factor, "bpm": w.bpm,
                          "x": int(round(x)), "bar_in_system": bar_index_at_x(s, x), "ocr": text})
    return found
