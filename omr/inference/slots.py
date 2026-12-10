"""Every staff of a condensed orchestral score is placed on an instrument slot of a fixed template."""
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SLOTS_ON = os.environ.get("OMR_SLOTS", "0") == "1"


@dataclass
class Slot:
    key: str
    family: str
    desk: int
    name: str
    program: int
    transpose: int
    clefs: Tuple[str, ...]
    lo: int                  # written range (MIDI) of the instrument
    hi: int
    alt: Tuple[str, ...] = ()


def _desks(key, family, n, name, program, transpose, clefs, lo, hi, names=None):
    out = []
    for d in range(1, n + 1):
        nm = (names[d - 1] if names else (name if n == 1 else f"{name} {['I', 'II', 'III', 'IV'][d - 1]}"))
        out.append(Slot(f"{key}{d}" if n > 1 else key, family, d, nm, program, transpose, clefs, lo, hi))
    return out


TEMPLATE: List[Slot] = (
    _desks("Picc", "piccolo", 1, "Piccolo", 72, 12, ("G2",), 60, 96)
    + _desks("Fl", "flute", 3, "Flute", 73, 0, ("G2",), 58, 98)
    + _desks("Ob", "oboe", 2, "Oboe", 68, 0, ("G2",), 57, 93)
    + _desks("EH", "english horn", 1, "English Horn", 69, -7, ("G2",), 57, 90)
    + _desks("Kl", "clarinet", 2, "Clarinet", 71, -2, ("G2",), 50, 96)
    + _desks("BKl", "bass clarinet", 1, "Bass Clarinet", 71, -14, ("G2", "F4"), 40, 84)
    + _desks("Fg", "bassoon", 2, "Bassoon", 70, 0, ("F4", "C4"), 32, 76)
    + _desks("KFg", "contrabassoon", 1, "Contrabassoon", 70, -12, ("F4",), 30, 65)
    + _desks("Hr", "horn", 3, "Horn", 60, -7, ("G2", "F4"), 41, 84, names=["Horn I-II", "Horn III-IV", "Horn V-VI"])
    + _desks("Trp", "trumpet", 2, "Trumpet", 56, -2, ("G2",), 52, 86)
    + _desks("Pos", "trombone", 2, "Trombone", 57, 0, ("C3", "C4", "F4"), 34, 77, names=["Trombone I-II", "Trombone III"])
    + _desks("Tuba", "tuba", 1, "Tuba", 58, 0, ("F4",), 26, 67)
    + _desks("Pk", "timpani", 1, "Timpani", 47, 0, ("F4",), 36, 60)
    + _desks("Perc", "percussion", 1, "Percussion", 0, 0, ("F4", "G2"), 0, 127)
    + _desks("Hp", "harp", 2, "Harp", 46, 0, ("G2", "F4"), 23, 104)
    + _desks("Pno", "piano", 2, "Piano", 0, 0, ("G2", "F4"), 21, 108, names=["Piano (upper)", "Piano (lower)"])
    + _desks("Vl", "violin", 2, "Violin", 40, 0, ("G2",), 55, 103)
    + _desks("Vla", "viola", 1, "Viola", 41, 0, ("C3", "G2"), 48, 88)
    + _desks("Vc", "cello", 1, "Cello", 42, 0, ("F4", "C4", "G2"), 36, 81)
    + _desks("Kb", "contrabass", 1, "Contrabass", 43, -12, ("F4",), 28, 67)
)
# the trombone's second desk is the bass trombone / Trombone III (with tuba): bass clef only
for s in TEMPLATE:
    if s.key == "Pos2":
        s.clefs = ("F4",)
        s.alt = ("tuba",)
    if s.key == "Pos1":
        s.clefs = ("C3", "C4")

# tried in order on the normalised label (lower case, letters and dots); OCR distortions included
FAMILY_PATTERNS: List[Tuple[str, str]] = [
    ("piccolo", r"^picc|^ottavino|^kl\.?\s*fl"),
    ("english horn", r"engl|cor\.?\s*ingl|cor anglais"),
    ("bass clarinet", r"bass\s*kl|bass\s*cl|cl\.?\s*b"),
    ("contrabassoon", r"kontrafag|contrafag|cfg|kfg"),
    ("contrabass", r"kontrab|contrab|^k\s*b|^kb|^cb|^c\.?b|^db|bassi\b|^double\s*b"),
    ("cello", r"violonc|^ve[lc]+|^ve\.|^vc|^vlc|cello"),
    ("viola", r"^viola|^v[il]a\b|^viel|^bratsch|^v-?le|^alto"),
    ("violin", r"^violin|^viol\b|^viol\.|^vio[l.i]|^viot|^vl\b|^vl\.|^v[il]n\b|^v-?ni|^violon\b"),
    ("flute", r"^fl|^fi\.|^fl\.|^f\s*l|^flot|^flöt|^flaut|^flute"),
    ("oboe", r"^ob|^ub\.|^ov\.|^hautb|^oboe"),
    ("clarinet", r"^kl|^ki?ar|^klat|^cl|^clar|^klarin"),
    ("bassoon", r"^fag|^fg|^bsn|^basso?on|^fagott"),
    ("horn", r"^hr\b|^hr\.|^horn|^hn\b|^cor\b|^cor\.|^corni|^waldh"),
    ("trumpet", r"^trp|^tr\.|^tpt|^trump|^tromp|^tromba|^trombe|^tr-be"),
    ("trombone", r"^pos|^trb|^tbn|^tromboni|^trombone|^tr-ni"),
    ("tuba", r"tuba"),
    ("timpani", r"^pk|^pauk|^timp|^tymp"),
    ("harp", r"^hp|^harf|^harp|^arpa"),
    ("piano", r"^p-?no|^piano|^pfte|^klavier"),
]


def parse_family(label: str) -> Optional[str]:
    t = (label or "").lower().replace("ö", "o").replace("ä", "a")
    t = re.sub(r"[^a-z.\- ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(re.sub(r"[^a-z]", "", t)) < 2:
        return None
    if re.search(r"^pos", t) and "tuba" in t:
        return "trombone"
    for fam, pat in FAMILY_PATTERNS:
        if re.search(pat, t):
            return fam
    return None


def staff_profile(tokens: Sequence[str]) -> Tuple[Optional[str], Optional[float]]:
    from omr.music.semantic import pitch_to_midi
    clef = next((t[5:] for t in tokens if t.startswith("clef-")), None)
    ps = [pitch_to_midi(t[5:].split("_", 1)[0]) for t in tokens if t.startswith("note-")]
    ps = [p for p in ps if p is not None]
    return clef, (float(np.median(ps)) if ps else None)


DESK_COST = 0.6
NEXT_DESK = 0.7
BRACED_SAME = 0.8
CONTINUITY = 0.4
UNNAMED = 2.0
NUMERAL = 0.8

_ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}


def label_numeral(label: str) -> Optional[int]:
    t = re.sub(r"[^a-z ]", " ", (label or "").lower())
    words = t.split()
    for k, w in enumerate(words):
        if k > 0 and w in _ROMAN:
            return _ROMAN[w]
    return None


def slot_numeral(s: "Slot") -> Optional[int]:
    return label_numeral(s.name.replace("-", " "))


def slot_score(fam: Optional[str], weak_fam: Optional[str], clef: Optional[str], med: Optional[float], s: Slot,
               numeral: Optional[int] = None) -> float:
    sc = 0.0
    if fam is not None:
        sc += 3.0 if fam == s.family else (2.0 if fam in s.alt else -2.5)
        if numeral is not None and fam == s.family and slot_numeral(s) == numeral:
            sc += NUMERAL
    elif weak_fam is not None:
        sc += 1.5 if weak_fam == s.family else (1.0 if weak_fam in s.alt else -1.0)
    if clef:
        sc += 0.8 if clef in s.clefs else -0.8
    if med is not None:
        if s.lo <= med <= s.hi:
            sc += 0.4
        else:
            sc -= 0.4 * min(3.0, min(abs(med - s.lo), abs(med - s.hi)) / 12.0 + 0.5)
    sc -= DESK_COST * (s.desk - 1)
    return sc


def assign_system(labels: Sequence[str], pair_labels: Sequence[str], tokens: Sequence[Sequence[str]],
                  template: Sequence[Slot] = TEMPLATE, used_families: Optional[set] = None,
                  braces: Sequence[Sequence[int]] = (), prev_used: Sequence[int] = ()) -> List[int]:
    """Template slot index of every staff (top to bottom), strictly increasing."""
    n, R = len(labels), len(template)
    fams = [parse_family(l) for l in labels]
    prof = [staff_profile(t) for t in tokens]
    fam_clefs: Dict[str, set] = {}
    for s in template:
        for f in (s.family,) + tuple(s.alt):
            fam_clefs.setdefault(f, set()).update(s.clefs)
    weak: List[Optional[str]] = [None] * n
    for k, pl in enumerate(pair_labels):          # the label band between staff k and k + 1
        f = parse_family(pl)
        if f is None or f in (fams[k], fams[k + 1]):
            continue                              # the band re-read a staff's own label
        for j in (k, k + 1):
            if fams[j] is None and weak[j] is None:
                weak[j] = f
    nums = [label_numeral(l) for l in labels]
    S = np.array([[slot_score(fams[i], weak[i], prof[i][0], prof[i][1], s, nums[i]) for s in template] for i in range(n)])
    if used_families:
        for j, s in enumerate(template):
            if s.family not in used_families:
                S[:, j] -= UNNAMED
    for j in prev_used:
        if 0 <= j < R:
            S[:, j] += CONTINUITY
    braced = {(a, b) for a, b in braces if b == a + 1}
    fam = [s.family for s in template]
    desk = [s.desk for s in template]
    NEG = -1e9
    dp = np.full((n + 1, R + 1), NEG)
    dp[0, :] = 0.0
    back = np.zeros((n + 1, R + 1), dtype=int)
    for i in range(1, n + 1):
        br = (i - 2, i - 1) in braced
        for j in range(1, R + 1):
            best, arg = NEG, 0
            for jp in range(0, j):                 # the staff above on slot jp-1 (jp = 0: none)
                v = dp[i - 1, jp]
                if v <= NEG / 2:
                    continue
                if i > 1 and jp > 0 and fam[jp - 1] == fam[j - 1]:
                    # no next-desk bonus when an unlabelled staff above would push a staff that names the family onto it
                    pushed = fams[i - 1] == fam[j - 1] and fams[i - 2] is None and weak[i - 2] != fam[j - 1]
                    if desk[j - 1] == desk[jp - 1] + 1 and not pushed:
                        v += NEXT_DESK
                    if br:
                        v += BRACED_SAME
                if v > best:
                    best, arg = v, jp
            if best <= NEG / 2:
                continue
            dp[i, j] = best + S[i - 1, j - 1]
            back[i, j] = arg
    j = int(np.argmax(dp[n]))
    out = [0] * n
    for i in range(n, 0, -1):
        out[i - 1] = j - 1
        j = back[i, j]
    return out


def score_families(all_labels: Sequence[Sequence[str]], all_pair_labels: Sequence[Sequence[str]] = ()) -> set:
    """The families the score's labels name anywhere (staff labels and group labels)."""
    return {f for labs in list(all_labels) + list(all_pair_labels) for f in (parse_family(l) for l in labs) if f}


def pair_family_text(lines: Sequence[str], fallback: str = "") -> str:
    for l in lines:
        if parse_family(l) is not None:
            return l
    return fallback


def _pair_lines(page, a, b) -> List[str]:
    """The group label centred in the gap between two staves: small glyphs only, so a brace is left out."""
    import cv2
    from omr.inference.instruments import ocr_text
    sp = max(a.spacing, b.spacing)
    g0, g1 = int(a.bottom) + 1, int(b.top) - 1
    x1 = int(max(0, min(_label_right(page, a), _label_right(page, b)) - 0.3 * sp))
    if g1 - g0 < sp or x1 < 2 * sp:
        return []
    ink = np.ascontiguousarray(page.binary[g0:g1 + 1, 0:x1])
    n, _, stats, cents = cv2.connectedComponentsWithStats(ink, connectivity=8)
    lo, hi = 0.3 * (g1 - g0), 0.7 * (g1 - g0)
    keep = [i for i in range(1, n) if stats[i][3] <= 2.5 * sp and stats[i][2] <= 6 * sp and stats[i][4] >= 4
            and lo <= cents[i][1] <= hi]
    if not keep:
        return []
    m = int(0.3 * sp) + 1
    ys0 = g0 + min(int(stats[i][1]) for i in keep) - m
    ys1 = g0 + max(int(stats[i][1] + stats[i][3]) for i in keep) + m
    xs0 = min(int(stats[i][0]) for i in keep) - m
    xs1 = max(int(stats[i][0] + stats[i][2]) for i in keep) + m
    reg = page.image[max(0, ys0):ys1, max(0, xs0):min(x1, xs1)]
    if reg.size == 0:
        return []
    text = ocr_text(reg, psm=7)
    return [text] if text.strip() else []



def _label_right(page, s) -> int:
    import os
    from omr.inference.page import _body_left, _true_left
    if os.environ.get("OMR_PAGE_BODY_LEFT", "0") == "1":
        return _body_left(s, page.binary)
    return min(s.x0, _true_left(s, page.binary))


def _label_text(page, s) -> str:
    from omr.inference.instruments import label_region, ocr_text
    x0 = s.x0
    try:
        s.x0 = _label_right(page, s)
        reg = label_region(page.image, s)
        return ocr_text(reg) if reg.size and reg.shape[1] >= 2 * s.spacing else ""
    finally:
        s.x0 = x0


def _family_transpose(lab: str, fam: str) -> Optional[int]:
    from omr.inference.instruments import KEY_TRANSPOSE, PLAUSIBLE_KEYS
    t = (lab or "").lower()
    m = re.search(r"in\s*([a-g](?:b|#|s|es)?)(?![a-z])", t)
    if not m or m.group(1) not in KEY_TRANSPOSE:
        return None
    canon = {"clarinet": "Clarinet", "trumpet": "Trumpet", "horn": "Horn", "english horn": "English Horn",
             "bass clarinet": "Bass Clarinet"}.get(fam)
    if canon is None or m.group(1) not in PLAUSIBLE_KEYS.get(canon, set()):
        return None
    if canon == "Clarinet" and m.group(1) in ("eb", "es"):
        return 3
    return KEY_TRANSPOSE[m.group(1)]


def plan_slots(pages, template: Sequence[Slot] = TEMPLATE):
    """Returns (used template indices, {(page, system): [index into used]}, {family: transpose}, record)."""
    from omr.inference.instruments import group_label_guess
    systems = []
    for pi, page in enumerate(pages):
        by_sys: Dict[int, List[int]] = {}
        for i, s in enumerate(page.staves):
            by_sys.setdefault(s.system, []).append(i)
        for sy in sorted(by_sys, key=lambda k: min(page.staves[i].top for i in by_sys[k])):
            ids = sorted(by_sys[sy], key=lambda i: page.staves[i].top)
            labels = [_label_text(page, page.staves[i]) for i in ids]
            local = {i: k for k, i in enumerate(ids)}
            braces = [[local[a], local[b]] for a, b in (getattr(page, "braces", None) or []) if a in local and b in local]
            braced = {(a, b) for a, b in braces}
            pairs = []
            group_named = []
            for k, (a, b) in enumerate(zip(ids, ids[1:])):
                g = group_label_guess(page.image, page.staves[a], page.staves[b])
                guess = g.text if g is not None else ""
                if (k, k + 1) in braced:
                    text = pair_family_text(_pair_lines(page, page.staves[a], page.staves[b]), "")
                    if text:
                        group_named.append(text)
                    pairs.append(text or guess)
                else:
                    pairs.append(guess)
            systems.append((pi, sy, ids, labels, pairs, braces, [page.staves[i].tokens for i in ids], group_named))
    used_fams = score_families([s[3] for s in systems], [s[7] for s in systems])
    raw: Dict[Tuple[int, int], List[int]] = {}
    prev: List[int] = []
    for pi, sy, ids, labels, pairs, braces, toks, _ in systems:
        got = assign_system(labels, pairs, toks, template, used_families=used_fams, braces=braces, prev_used=prev)
        raw[(pi, sy)] = got
        prev = got
    used = sorted({j for v in raw.values() for j in v})
    pos = {j: k for k, j in enumerate(used)}
    plan = {k: [pos[j] for j in v] for k, v in raw.items()}
    transpose: Dict[str, int] = {}
    for _, _, _, labels, _, _, _, _ in systems:
        for lab in labels:
            fam = parse_family(lab)
            if fam is not None and fam not in transpose:
                t = _family_transpose(lab, fam)
                if t is not None:
                    transpose[fam] = t
    record = [{"page": pi, "system": sy, "staves": ids, "labels": labels, "pair_labels": pairs, "braces": braces,
               "slots": [template[j].key for j in raw[(pi, sy)]]} for pi, sy, ids, labels, pairs, braces, _, _ in systems]
    return used, plan, transpose, record
