"""Symphony mode: full orchestral scores, condensed systems, several movements."""
from __future__ import annotations

import difflib
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from omr.inference.instruments import InstrumentGuess, group_label_guess, label_region, match_instrument, ocr_text
from omr.music.semantic import KEY_FIFTHS, pitch_to_midi

SYMPHONY_ABLATION = {t for t in os.environ.get("OMR_SYMPHONY_ABLATION", "").split(",") if t}
PAIR_BONUS, PAIR_BREAK = 3.0, 2.0
CONTINUITY_BONUS = 0.4

ROMAN = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "1": 1, "2": 2, "3": 3, "4": 4, "1st": 1, "2nd": 2, "3rd": 3}


def label_number(text: str) -> Optional[int]:
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    for t in reversed(toks[1:] if len(toks) > 1 else []):
        if t in ROMAN:
            return ROMAN[t]
    return None


@dataclass
class StaffFeatures:
    clef: Optional[str]
    fifths: Optional[int]
    median_pitch: Optional[float]
    label: str = ""
    guess: Optional[InstrumentGuess] = None
    number: Optional[int] = None


@dataclass
class RosterEntry:
    guess: InstrumentGuess
    label: str
    clef: Optional[str]
    fifths: Optional[int]
    median_pitch: Optional[float]
    number: Optional[int] = None
    meter: Optional[str] = None


def staff_features(tokens: Sequence[str], label: str = "") -> StaffFeatures:
    clef = next((t[5:] for t in tokens if t.startswith("clef-")), None)
    key = next((t.split("-", 1)[1] for t in tokens if t.startswith("keySignature-")), None)
    fifths = KEY_FIFTHS.get(key, None) if key else 0
    pitches = []
    for t in tokens:
        if t.startswith("note-"):
            p = pitch_to_midi(t[5:].split("_", 1)[0])
            if p is not None:
                pitches.append(p)
    g = match_instrument(label) if label else None
    return StaffFeatures(clef=clef, fifths=fifths, median_pitch=float(np.median(pitches)) if pitches else None,
                         label=label, guess=g, number=label_number(label))


def pair_score(f: StaffFeatures, r: RosterEntry) -> float:
    s = 0.2
    if f.guess is not None:
        if f.guess.name == r.guess.name.split(" (")[0]:
            s += 2.0 * f.guess.score
            if f.number is not None and r.number is not None:
                s += 0.6 if f.number == r.number else -1.2
        else:
            s -= 1.5 * f.guess.score
    elif f.label and r.label:
        s += 0.8 * difflib.SequenceMatcher(None, f.label.lower(), r.label.lower()).ratio() - 0.3
    if f.clef and r.clef:
        s += 0.8 if f.clef == r.clef else -0.8
    if f.fifths is not None and r.fifths is not None:
        s += 0.5 if f.fifths == r.fifths else -0.5
    if f.median_pitch is not None and r.median_pitch is not None:
        d = abs(f.median_pitch - r.median_pitch) / 12.0
        # a penalty-only term would let an unknown register beat a matched one
        s += (-0.5 * d) if "median_off" in SYMPHONY_ABLATION else (0.5 - 0.5 * d)
    return s


def roster_grand_staff_pairs(roster: Sequence[RosterEntry]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for k in range(len(roster) - 1):
        ga, gb = roster[k].guess, roster[k + 1].guess
        if (ga is not None and gb is not None and ga.group and ga.group == gb.group
                and getattr(ga, "staff_role", "") != "lower" and getattr(gb, "staff_role", "") != "upper"):
            out.append((k, k + 1))
    return out


def align_staves(feats: Sequence[StaffFeatures], roster: Sequence[RosterEntry],
                 staff_pairs: Sequence[Tuple[int, int]] = (), roster_pairs: Sequence[Tuple[int, int]] = (),
                 prev_present: Sequence[int] = ()) -> List[int]:
    """Monotonic assignment of the system's staves (top to bottom) to roster entries (score order)."""
    n, R = len(feats), len(roster)
    if n == 0:
        return []
    if n >= R:
        return list(range(n)) if n == R else list(range(R)) + [R - 1] * (n - R)
    S = np.array([[pair_score(f, r) for r in roster] for f in feats])
    if prev_present and "continuity_off" not in SYMPHONY_ABLATION:
        for r in prev_present:
            if 0 <= r < R:
                S[:, r] += CONTINUITY_BONUS
    NEG = -1e9
    dp = np.full((n + 1, R + 1), NEG)
    dp[0, :] = 0.0
    back = np.zeros((n + 1, R + 1), dtype=int)
    lower = set() if "pairs_off" in SYMPHONY_ABLATION else {b for a, b in staff_pairs if b == a + 1}
    rpairs = {(a, b) for a, b in roster_pairs if b == a + 1}
    for i in range(1, n + 1):
        braced = i >= 2 and (i - 1) in lower
        for j in range(i, R - (n - i) + 1):  # staff i-1 on roster j-1, leaving room for the rest
            prev = dp[i - 1, :j]
            if braced:
                prev = prev - PAIR_BREAK
                if (j - 2, j - 1) in rpairs:
                    prev[j - 1] += PAIR_BREAK + PAIR_BONUS
            k = int(np.argmax(prev))
            if prev[k] <= NEG / 2:
                continue
            dp[i, j] = prev[k] + S[i - 1, j - 1]
            back[i, j] = k
    j = int(np.argmax(dp[n]))
    out = [0] * n
    for i in range(n, 0, -1):
        out[i - 1] = j - 1
        j = back[i, j]
    return out


@dataclass
class CondensedResult:
    part_tokens: List[List[str]]
    assignments: List[Dict]
    report: Dict = field(default_factory=dict)
    part_events: Optional[List[list]] = None
    part_origins: List[list] = field(default_factory=list)  # parallel to part_tokens: (page, staff, token) or None


def _bar_lengths(token_lists: Sequence[Sequence[str]]) -> List[float]:
    from omr.music.semantic import parse_sequence
    from omr.music.sync import split_measures
    lens: List[float] = []
    for toks in token_lists:
        ms = [m for m in split_measures(parse_sequence(toks)) if m.duration() > 0]
        inner = ms[1:-1] if len(ms) > 2 else ms
        lens += [float(m.duration()) for m in inner]
    return lens


def _meter_length(tok: str) -> float:
    from omr.music.semantic import measure_length, parse_token
    e = parse_token(tok)
    return float(measure_length(e.time_num, e.time_den))


def estimate_meter_support(token_lists: Sequence[Sequence[str]], tol: float = 0.3) -> Tuple[Optional[str], float]:
    lens = _bar_lengths(token_lists)
    if not lens:
        return None, 0.0
    med = float(np.median(lens))
    q = round(med)
    if abs(med - q) <= tol and 1 <= q <= 7:
        tok, length = f"timeSignature-{q}/4", float(q)
    else:
        e = int(round(med * 2))
        if not 3 <= e <= 15:
            return None, 0.0
        tok, length = f"timeSignature-{e}/8", e / 2.0
    return tok, sum(1 for x in lens if abs(x - length) <= 0.125) / len(lens)


def estimate_meter(token_lists: Sequence[Sequence[str]]) -> Optional[str]:
    return estimate_meter_support(token_lists)[0]


def decide_meter(token_lists: Sequence[Sequence[str]], current: Optional[str],
                 min_support: float = 0.6) -> Tuple[Optional[str], Dict]:
    """The metre in force for one system, from the tokens read, the metre carried over and the bar lengths."""
    reads: Counter = Counter()
    for toks in token_lists:
        t = next((t for t in toks if t.startswith("timeSignature-")), None)
        if t:
            reads[t] += 1
    n = max(1, len(token_lists))
    est, support = estimate_meter_support(token_lists)
    chosen, why = current, "carried over"
    if reads:
        tok, c = reads.most_common(1)[0]
        tied = [t for t, k in reads.items() if k == c]
        tie_note = ""
        if len(tied) > 1:
            if current in tied:
                tok = current
            elif est is not None and any(_meter_length(t) == _meter_length(est) for t in tied):
                tok = next(t for t in tied if _meter_length(t) == _meter_length(est))
                tie_note = f" (tie between {', '.join(sorted(tied))} broken by the bar lengths)"
        if current is None or tok == current:
            chosen, why = tok, "read" + tie_note
        elif 2 * c >= n:
            chosen, why = tok, f"read by {c} of {n} staves"
        elif _meter_length(tok) == _meter_length(current):
            why = f"{tok} read on {c} of {n} staves: same bar length, metre kept"
        elif est is not None and support >= min_support and _meter_length(est) == _meter_length(tok):
            chosen, why = tok, f"read by {c} of {n} staves, confirmed by the bar lengths"
        else:
            why = f"{tok} read on only {c} of {n} staves: rejected"
    if chosen is None:
        chosen, why = est, "estimated from the bar lengths"
    elif est is not None and support >= min_support and _meter_length(est) != _meter_length(chosen) and 2 * reads.get(chosen, 0) < n:
        lens = _bar_lengths(token_lists)
        own = sum(1 for x in lens if abs(x - _meter_length(chosen)) <= 0.125) / max(1, len(lens))
        if own <= 0.3:
            chosen, why = est, f"bar lengths ({support:.0%} agree) overrule {chosen}"
    return chosen, {"reads": dict(reads), "estimate": est, "support": round(support, 2), "why": why}


def _meter_slot(toks: Sequence[str]) -> int:
    k = 0
    while k < len(toks) and toks[k].startswith(("tempo-", "clef-", "keySignature-")):
        k += 1
    return k


def _conform_meter(toks: Sequence[str], meter: Optional[str], origins: Sequence) -> Tuple[List[str], List]:
    if not meter:
        return list(toks), list(origins)
    length = _meter_length(meter)
    out: List[str] = []
    kept: List = []
    for t, o in zip(toks, origins):
        if t.startswith("timeSignature-") and _meter_length(t) != length:
            t = meter
        if t.startswith("timeSignature-") and out and out[-1] == t:
            continue
        out.append(t)
        kept.append(o)
    return out, kept


def system_bar_count(staves: Sequence, min_frac: float = 0.3, tol_spacings: float = 1.5) -> Optional[int]:
    rows = [s for s in staves if getattr(s, "x_positions", None) and len(s.x_positions) >= len(s.tokens)]
    if len(rows) < 2:
        return None
    timed = ("note-", "rest-", "gracenote-", "multirest-")
    firsts, pts, lasts = [], [], []
    for si, s in enumerate(rows):
        xs_timed = [s.x_positions[i] for i, t in enumerate(s.tokens) if t.startswith(timed)]
        if not xs_timed:
            continue
        firsts.append(min(xs_timed)); lasts.append(max(xs_timed))
        pts += [(s.x_positions[i], si) for i, t in enumerate(s.tokens) if t.startswith("barline")]
    if not firsts:
        return None
    sp = float(np.median([s.spacing for s in rows]))
    lead = float(np.median(firsts))
    pts.sort()
    clusters: List[List[Tuple[float, int]]] = []
    for x, si in pts:
        if clusters and x - clusters[-1][-1][0] <= tol_spacings * sp:
            clusters[-1].append((x, si))
        else:
            clusters.append([(x, si)])
    need = max(2, int(np.ceil(min_frac * len(rows))))
    bars = []
    for c in clusters:
        staves_in = {si for _, si in c}
        cx = float(np.median([x for x, _ in c]))
        if len(staves_in) >= need and cx >= lead - 0.5 * sp:
            bars.append(cx)
    if not bars:
        return None
    if sum(1 for L in lasts if L > bars[-1] + 1.5 * sp) * 2 > len(lasts):
        bars.append(float(np.median(lasts)))
    return len(bars)


def _staff_vertical_lines(binary: np.ndarray, s, min_frac: float = 0.95, max_width_sp: float = 0.6) -> List[float]:
    top, bot = int(s.lines[0]), int(s.lines[-1])
    x0, x1 = int(s.crop_box[0]), int(s.crop_box[2])
    if bot <= top or x1 <= x0 or binary is None:
        return []
    band = binary[top:bot + 1, x0:x1 + 1] > 0
    run = np.zeros(band.shape[1], dtype=np.int32)
    cur = np.zeros(band.shape[1], dtype=np.int32)
    for row in band:
        cur = np.where(row, cur + 1, 0)
        run = np.maximum(run, cur)
    cols = np.where(run >= min_frac * band.shape[0])[0]
    if cols.size == 0:
        return []
    lines, start, prev = [], cols[0], cols[0]
    for c in cols[1:]:
        if c > prev + 1:
            lines.append((start, prev)); start = c
        prev = c
    lines.append((start, prev))
    return [x0 + (a + b) / 2.0 for a, b in lines if (b - a + 1) <= max_width_sp * s.spacing]


def _not_two_stems(binary: np.ndarray, staves: Sequence, cluster: List[Tuple[float, int]]) -> bool:
    ids = sorted({si for _, si in cluster})
    if len(ids) != 2 or ids[1] - ids[0] != 1:
        return True
    a, b = staves[ids[0]], staves[ids[1]]
    upper, lower = (a, b) if a.lines[0] < b.lines[0] else (b, a)
    y0, y1 = int(upper.lines[-1]) + 2, int(lower.lines[0]) - 2
    if y1 - y0 < 3:
        return True
    x = int(round(float(np.median([x for x, _ in cluster]))))
    col = (binary[y0:y1, max(0, x - 3):x + 4] > 0).any(axis=1)
    return float(col.mean()) >= 0.95


def system_bar_count_image(binary: Optional[np.ndarray], staves: Sequence, min_frac: float = 0.5,
                           tol_spacings: float = 1.0) -> Optional[int]:
    if binary is None or not staves:
        return None
    pts: List[Tuple[float, int]] = []
    for si, s in enumerate(staves):
        if not getattr(s, "lines", None) or len(s.lines) < 2:
            continue
        pts += [(x, si) for x in _staff_vertical_lines(binary, s)]
    if not pts:
        return None
    sp = float(np.median([s.spacing for s in staves]))
    pts.sort()
    clusters: List[List[Tuple[float, int]]] = []
    for x, si in pts:
        if clusters and x - clusters[-1][-1][0] <= tol_spacings * sp:
            clusters[-1].append((x, si))
        else:
            clusters.append([(x, si)])
    need = max(2, int(np.ceil(min_frac * len(staves)))) if len(staves) > 1 else 1
    left = min(float(s.crop_box[0]) for s in staves)
    if os.environ.get("OMR_BAR_HINT_GAP", "0") == "1":
        clusters = [c for c in clusters if _not_two_stems(binary, staves, c)]
    bars = [float(np.median([x for x, _ in c])) for c in clusters if len({si for _, si in c}) >= need]
    bars = [x for x in bars if x > left + 2.5 * sp]
    return len(bars) if bars else None


def sync_system(token_lists: Sequence[Sequence[str]], meter: Optional[str], bar_hint: Optional[int] = None,
                origins: Optional[Sequence[Sequence]] = None) -> Tuple[List[list], int, Dict]:
    """Synchronise the staves of one system; returns (event lists, bars in the system, report)."""
    from omr.music.semantic import parse_sequence, parse_token
    from omr.music.sync import split_measures, synchronize_parts
    if not meter:
        meter = estimate_meter(token_lists)
    evs = []
    for k, toks in enumerate(token_lists):
        e = parse_sequence(toks, origins[k] if origins is not None else None)
        if meter and not any(x.kind == "time" for x in e):
            m = parse_token(meter)
            m.extra["synthetic"] = True
            e = [m] + e
        evs.append(e)
    rep: Dict = {}
    if len(evs) > 1:
        evs, rep = synchronize_parts(evs, bar_hint=bar_hint)
    evs = [[x for x in e if not x.extra.get("synthetic")] for e in evs]
    n_bars = len(split_measures(evs[0])) if evs else 0
    return evs, n_bars, rep


def condensed_streams(pages, roster: List[RosterEntry], detect_tempi: bool = True, ocr_labels: bool = True,
                      base_tempo: Optional[int] = None, align: str = "dp",
                      slot_plan: Optional[Dict[Tuple[int, int], List[int]]] = None) -> CondensedResult:
    """Per-instrument streams over all pages/systems of a score, synchronised system by system."""
    from omr.music.semantic import parse_sequence
    R = len(roster)
    streams: List[list] = [[] for _ in range(R)]
    raw_streams: List[List[List[str]]] = [[] for _ in range(R)]
    raw_origins: List[List[list]] = [[] for _ in range(R)]
    assignments = []
    roster_pairs = roster_grand_staff_pairs(roster)
    prev_present: List[int] = []
    n_hidden = 0
    n_systems = 0
    repairs = 0
    repair_breakdown = {"split_or_merged": 0, "padded": 0, "trimmed": 0, "scaled": 0}
    tempo_changes = []
    glyph_convention, glyph_evidence = None, []
    tempo_dropped: List[Dict] = []
    if detect_tempi:
        try:
            from omr.inference.tempo import TEMPO_D41B, TEMPO_D41C, score_glyph_convention
            if TEMPO_D41B or TEMPO_D41C:
                glyph_convention, glyph_evidence = score_glyph_convention(pages)
        except Exception:
            pass
    tempo_words: List[Dict] = []
    bars_before = 0
    first_done = False
    current_meter: Optional[str] = None
    emitted_meter: Dict[int, str] = {}
    meter_log: List[Dict] = []
    for pi, page in enumerate(pages):
        by_sys: Dict[int, List[int]] = {}
        for i, s in enumerate(page.staves):
            by_sys.setdefault(s.system, []).append(i)
        for sy in sorted(by_sys, key=lambda k: min(page.staves[i].top for i in by_sys[k])):
            staff_ids = sorted(by_sys[sy], key=lambda i: page.staves[i].top)
            n_systems += 1
            labels = []
            for i in staff_ids:
                txt = ""
                if ocr_labels and align == "dp" and len(staff_ids) != R and slot_plan is None:
                    reg = label_region(page.image, page.staves[i])
                    if reg.size and reg.shape[1] >= 2 * page.staves[i].spacing:
                        txt = ocr_text(reg)
                labels.append(txt)
            if ocr_labels and align == "dp" and len(staff_ids) != R and "pairlabel_off" not in SYMPHONY_ABLATION and slot_plan is None:
                for k in range(len(staff_ids) - 1):
                    if match_instrument(labels[k]) is not None or match_instrument(labels[k + 1]) is not None:
                        continue
                    g = group_label_guess(page.image, page.staves[staff_ids[k]], page.staves[staff_ids[k + 1]])
                    if g is not None:
                        labels[k] = labels[k + 1] = g.text
            feats = [staff_features(page.staves[i].tokens, lab) for i, lab in zip(staff_ids, labels)]
            local = {s: k for k, s in enumerate(staff_ids)}
            staff_pairs = [(local[a], local[b]) for a, b in (getattr(page, "braces", None) or []) if a in local and b in local]
            if slot_plan is not None:
                amap = list(slot_plan.get((pi, sy), [])) or [min(R - 1, k) for k in range(len(staff_ids))]
            elif align == "position":
                amap = [min(R - 1, page.staves[i].index_in_system) for i in staff_ids]
            else:
                amap = [int(r) for r in align_staves(feats, roster, staff_pairs, roster_pairs, prev_present)]
            assignments.append({"page": pi, "system": sy, "staves": staff_ids, "roster": amap, "labels": labels,
                                "braces": staff_pairs})
            present: Dict[int, int] = {}
            for i, r in zip(staff_ids, amap):
                present.setdefault(r, i)
            prev_present = sorted(present)
            tempo_tok = None
            tempo_read = None
            if detect_tempi and first_done:
                try:
                    from omr.inference.tempo import detect_tempo
                    bpm, src, txt = detect_tempo(page.image, [page.staves[staff_ids[0]]], default=-1,
                                                 bare_number="d40_strict_tempo" not in SYMPHONY_ABLATION)
                    if bpm > 0 and src != "default":
                        from omr.inference.tempo import later_system_tempo_ok, mark_glyph
                        g = mark_glyph(page.image, page.staves[staff_ids[0]])
                        if later_system_tempo_ok(src, txt, g):
                            tempo_read = (bpm, src, txt, g)
                        else:
                            tempo_dropped.append({"page": pi, "system": sy, "figure": bpm, "ocr": txt})
                except Exception:
                    pass
            first_done = True
            order = sorted(present)
            toks_present, orig_present = [], []
            for r in order:
                toks = list(page.staves[present[r]].tokens)
                f = staff_features(toks)
                if f.clef:
                    roster[r].clef = f.clef
                if f.median_pitch is not None:
                    roster[r].median_pitch = f.median_pitch if roster[r].median_pitch is None else \
                        0.7 * roster[r].median_pitch + 0.3 * f.median_pitch
                toks_present.append(toks)
                orig_present.append([(pi, present[r], k) for k in range(len(toks))])
            sys_meter, info = decide_meter(toks_present, current_meter)
            meter_log.append({"page": pi, "system": sy, "meter": sys_meter, **info})
            current_meter = sys_meter or current_meter
            if tempo_read is not None:
                from omr.inference.tempo import TEMPO_D41B, TEMPO_D41C, local_convention, metronome_in_quarters, metronome_value
                if TEMPO_D41B or TEMPO_D41C:
                    conv = local_convention(glyph_evidence, pi) if TEMPO_D41C else glyph_convention
                    bpm = metronome_value(tempo_read[0], tempo_read[1], tempo_read[2], tempo_read[3], conv)
                else:
                    bpm = metronome_in_quarters(tempo_read[0], tempo_read[1], tempo_read[2], current_meter)
                tempo_tok = f"tempo-{bpm}"
                tempo_changes.append({"page": pi, "system": sy, "bpm": bpm, "source": tempo_read[1], "ocr": tempo_read[2],
                                      "figure": tempo_read[0], "meter": current_meter, "glyph": tempo_read[3]})
            for k, (toks, orig) in enumerate(zip(toks_present, orig_present)):
                toks_present[k], orig_present[k] = _conform_meter(toks, sys_meter, orig)
            if tempo_tok:
                toks_present[0] = [tempo_tok] + toks_present[0]
                orig_present[0] = [None] + orig_present[0]
            for k, (r, toks) in enumerate(zip(order, toks_present)):
                # without the system's metre the part's multi-bar rests for hidden systems would be measured in 4/4
                if sys_meter and not any(t.startswith("timeSignature-") for t in toks) and emitted_meter.get(r) != sys_meter:
                    slot = _meter_slot(toks)
                    toks = toks[:slot] + [sys_meter] + toks[slot:]
                    toks_present[k] = toks
                    orig_present[k] = orig_present[k][:slot] + [None] + orig_present[k][slot:]
                last_t = next((t for t in reversed(toks) if t.startswith("timeSignature-")), None)
                if last_t:
                    emitted_meter[r] = last_t
                roster[r].meter = sys_meter or roster[r].meter
                raw_streams[r].append(toks)
                raw_origins[r].append(orig_present[k])
            sys_staves = [page.staves[present[r]] for r in order]
            if detect_tempi:
                try:
                    from omr.inference.tempo import scan_tempo_words
                    seen_words = set()
                    for w in scan_tempo_words(page.image, sys_staves):
                        if w.get("bar_in_system") is None:
                            continue
                        key = (w["kind"], w.get("bpm"), bars_before + w["bar_in_system"])
                        if key in seen_words:
                            continue
                        seen_words.add(key)
                        tempo_words.append({"page": pi, "system": sy, "staff": present[order[w["staff_in_system"]]],
                                            "bar": bars_before + w["bar_in_system"], "word": w["word"], "kind": w["kind"],
                                            "factor": w["factor"], "bpm": w["bpm"], "x": w["x"], "ocr": w["ocr"]})
                except Exception:
                    pass
            bar_hint = system_bar_count_image(getattr(page, "binary", None), sys_staves)
            meter_log[-1]["bar_hint_source"] = "image" if bar_hint is not None else "tokens"
            if bar_hint is None:
                bar_hint = system_bar_count(sys_staves)
            meter_log[-1]["bar_hint"] = bar_hint
            evs, n_bars, rep = sync_system(toks_present, sys_meter, bar_hint=bar_hint, origins=orig_present)
            for key in repair_breakdown:
                repair_breakdown[key] += int(rep.get(key, 0))
            repairs += (int(rep.get("split_or_merged", 0)) + int(rep.get("padded", 0)) + int(rep.get("trimmed", 0))
                        + int(rep.get("scaled", 0)))
            bars_before += max(0, n_bars)
            for r, e in zip(order, evs):
                streams[r].extend(e)
            for r in range(R):
                if r in present:
                    continue
                n_hidden += 1
                if n_bars <= 0:
                    continue
                seg = []
                if sys_meter and sys_meter != emitted_meter.get(r):
                    seg.append(sys_meter)
                    emitted_meter[r] = sys_meter
                    roster[r].meter = sys_meter
                if tempo_tok and r == 0:
                    seg.append(tempo_tok)
                seg.append(f"multirest-{n_bars}")
                streams[r].extend(parse_sequence(seg))
                raw_streams[r].append(seg)
                raw_origins[r].append([None] * len(seg))
    from omr.inference.page import merge_part_origins, merge_part_tokens
    part_tokens = [merge_part_tokens(chunks) for chunks in raw_streams]
    part_origins = [merge_part_origins(chunks, ochunks) for chunks, ochunks in zip(raw_streams, raw_origins)]
    rep = {"systems": n_systems, "hidden_staff_slots": n_hidden, "tempo_changes": tempo_changes, "tempo_words": tempo_words,
           "metronome_glyphs": {"convention": glyph_convention, "evidence": glyph_evidence}, "tempo_figures_dropped": tempo_dropped,
           "roster": [r.guess.name for r in roster], "system_repairs": repairs, "system_repair_breakdown": repair_breakdown,
           "meter_decisions": meter_log}
    return CondensedResult(part_tokens=part_tokens, assignments=assignments, report=rep, part_events=streams,
                           part_origins=part_origins)


def is_condensed(pages) -> bool:
    sizes = []
    for page in pages:
        c = Counter(s.system for s in page.staves)
        sizes.extend(c.values())
    return len(set(sizes)) > 1


def roster_from_page(page, guesses: Sequence[InstrumentGuess], staff_ids: Sequence[int]) -> List[RosterEntry]:
    out = []
    for g, i in zip(guesses, staff_ids):
        f = staff_features(page.staves[i].tokens)
        out.append(RosterEntry(guess=g, label=g.text or g.name, clef=f.clef, fifths=f.fifths, median_pitch=f.median_pitch,
                               number=label_number(g.text or ""),
                               meter=next((t for t in page.staves[i].tokens if t.startswith("timeSignature-")), None)))
    return out


def assemble_movements(movements: Sequence, names: Optional[Sequence[str]] = None, pause_bars: int = 1):
    """Join the synchronised scores of several movements into one; returns (Score, per-movement report)."""
    from omr.music.midi import Part, Score
    from omr.music.semantic import Event, parse_token
    from omr.music.sync import split_measures
    def keyed(sc):
        cnt: Dict[str, int] = {}
        out = []
        for p in sc.parts:
            cnt[p.name] = cnt.get(p.name, 0) + 1
            out.append((p.name if cnt[p.name] == 1 else f"{p.name}#{cnt[p.name]}", p))
        return out
    keys: List[str] = []
    meta: Dict[str, Part] = {}
    for sc in movements:
        for k, p in keyed(sc):
            if k not in meta:
                keys.append(k)
                meta[k] = p
    out_parts = {k: Part(name=meta[k].name, events=[], program=meta[k].program, transpose=meta[k].transpose,
                         is_percussion=meta[k].is_percussion, group=meta[k].group, staff_role=meta[k].staff_role)
                 for k in keys}
    report = []
    tempo_words: List[Dict] = []
    bar_offset = 0
    for mi, sc in enumerate(movements):
        title = names[mi] if names and mi < len(names) else f"Movement {mi + 1}"
        ref = max(sc.parts, key=lambda p: sum(1 for e in p.events if e.kind == "barline")) if sc.parts else None
        n_bars = len(split_measures(ref.events)) if ref else 0
        for w in getattr(sc, "tempo_words", None) or []:
            tempo_words.append({**w, "bar": int(w.get("bar", 0)) + bar_offset, "movement": mi})
        # the pause between movements is a multi-measure rest with no barline: the bar index does not advance for it
        bar_offset += n_bars
        meter = next((e for e in ref.events if e.kind == "time"), None) if ref else None
        present = dict(keyed(sc))
        report.append({"movement": title, "bars": n_bars, "tempo": sc.tempo, "instruments": list(present)})
        for k in keys:
            evs = out_parts[k].events
            marker = Event(kind="marker", token="marker", value=title)
            tempo = parse_token(f"tempo-{int(sc.tempo)}")
            evs.extend([marker, tempo])
            if k in present:
                evs.extend(present[k].events)
                if evs and evs[-1].kind != "barline":
                    evs.append(parse_token("barline"))
            else:
                if meter is not None:
                    evs.append(meter)
                if n_bars:
                    evs.append(parse_token(f"multirest-{n_bars}"))
            if mi + 1 < len(movements) and pause_bars > 0:
                evs.append(parse_token(f"multirest-{pause_bars}"))
    title = " / ".join(names) if names else "Symphony"
    return Score(parts=[out_parts[k] for k in keys], tempo=int(movements[0].tempo) if movements else 100, title=title,
                 tempo_words=tempo_words), report
