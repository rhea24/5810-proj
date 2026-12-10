"""Evaluation metrics for symbolic OMR output."""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from omr.music.semantic import pitch_to_midi

try:
    import editdistance as _ed

    def edit_distance(a: Sequence, b: Sequence) -> int:
        return int(_ed.eval(list(a), list(b)))
except Exception:  # pragma: no cover
    def edit_distance(a: Sequence, b: Sequence) -> int:
        n, m = len(a), len(b)
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            cur = [i] + [0] * m
            for j in range(1, m + 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            prev = cur
        return prev[m]


def align(a: Sequence, b: Sequence) -> List[Tuple[int, int]]:
    """Edit-distance alignment; returns (i, j) pairs for matched/substituted positions."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (ai != b[j - 1]))
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        c = dp[i][j]
        if c == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif c == dp[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def symbol_error_rate(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> float:
    tot_err = sum(edit_distance(p, g) for p, g in zip(preds, gts))
    tot_len = sum(len(g) for g in gts)
    return tot_err / max(tot_len, 1)


def sequence_error_rate(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> float:
    wrong = sum(1 for p, g in zip(preds, gts) if list(p) != list(g))
    return wrong / max(len(gts), 1)


def _split_note(tok: str) -> Tuple[str, str]:
    body = tok.split("-", 1)[1] if "-" in tok else tok
    if "_" in body:
        pitch, dur = body.split("_", 1)
    else:
        pitch, dur = body, ""
    if tok.startswith("gracenote"):
        pitch = "g:" + pitch
    return pitch, dur


def note_metrics(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, float]:
    pitch_ok = rhythm_ok = both_ok = 0
    denom = 0
    for p, g in zip(preds, gts):
        pn = [t for t in p if t.startswith("note-") or t.startswith("gracenote-")]
        gn = [t for t in g if t.startswith("note-") or t.startswith("gracenote-")]
        denom += max(len(pn), len(gn))
        for i, j in align(pn, gn):
            pp, pd = _split_note(pn[i])
            gp, gd = _split_note(gn[j])
            a, b = pp == gp, pd == gd
            pitch_ok += a; rhythm_ok += b; both_ok += a and b
    d = max(denom, 1)
    return {"PA": pitch_ok / d, "RA": rhythm_ok / d, "NLA": both_ok / d, "n_notes": denom}


def evaluate_sequences(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, float]:
    out = {
        "SER": symbol_error_rate(preds, gts),
        "SeqER": sequence_error_rate(preds, gts),
        "n_seqs": len(gts),
    }
    out.update(note_metrics(preds, gts))
    out.update(chord_metrics(preds, gts))
    return out


# what a wrong, missing or extra token does to the music when played back
AUDIBLE_KINDS = ("pitch", "rhythm")


def _token_kind(tok: str) -> str:
    c = tok.split("-", 1)[0] if "-" in tok else tok
    if c in ("note", "gracenote", "rest", "multirest"):
        return "rhythm"
    if c in ("clef", "keySignature", "chord"):
        return "pitch"
    if c == "tie":
        return "tie"
    return "notation"


def error_kinds(pred: Sequence[str], gt: Sequence[str]) -> set:
    """Kinds of error in one staff: a subset of {pitch, rhythm, tie, notation}, empty if exact."""
    kinds: set = set()
    pairs = align(pred, gt)
    matched_p = {i for i, _ in pairs}
    matched_g = {j for _, j in pairs}
    note = ("note-", "gracenote-")
    for i, j in pairs:
        p, g = pred[i], gt[j]
        if p == g:
            continue
        if p.startswith(note) and g.startswith(note):
            pp, pd = _split_note(p)
            gp, gd = _split_note(g)
            if pp != gp:
                kinds.add("pitch")
            if pd != gd:
                kinds.add("rhythm")
        else:
            kinds.add(_token_kind(p))
            kinds.add(_token_kind(g))
    for j, t in enumerate(gt):
        if j not in matched_g:
            kinds.add(_token_kind(t))
    for i, t in enumerate(pred):
        if i not in matched_p:
            kinds.add(_token_kind(t))
    return kinds


def staff_level_summary(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, float]:
    """Staves that play back with no error, and what is wrong with the rest."""
    n = len(gts)
    c = {"exact": 0, "wrong": 0, "pitch": 0, "rhythm": 0, "audible": 0, "tie_only": 0, "notation_only": 0, "tie_notation": 0}
    for p, g in zip(preds, gts):
        if list(p) == list(g):
            c["exact"] += 1
            continue
        c["wrong"] += 1
        k = error_kinds(p, g)
        if "pitch" in k:
            c["pitch"] += 1
        if "rhythm" in k:
            c["rhythm"] += 1
        if k & set(AUDIBLE_KINDS):
            c["audible"] += 1
        elif k == {"tie"}:
            c["tie_only"] += 1
        elif "tie" in k:
            c["tie_notation"] += 1
        else:
            c["notation_only"] += 1
    out: Dict[str, float] = {"n": n, "symbols_per_staff": sum(len(g) for g in gts) / max(n, 1)}
    out.update(c)
    out.update({f"frac_{k}": v / max(n, 1) for k, v in c.items()})
    return out


def per_category_errors(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, Dict[str, int]]:
    cats: Dict[str, Dict[str, int]] = {}

    def cat(tok: str) -> str:
        return tok.split("-", 1)[0] if "-" in tok else tok

    for p, g in zip(preds, gts):
        pairs = align(p, g)
        matched_g = {j for _, j in pairs}
        matched_p = {i for i, _ in pairs}
        for i, j in pairs:
            c = cat(g[j])
            d = cats.setdefault(c, {"total": 0, "sub": 0, "del": 0, "ins": 0})
            d["total"] += 1
            if p[i] != g[j]:
                d["sub"] += 1
        for j, t in enumerate(g):
            if j not in matched_g:
                d = cats.setdefault(cat(t), {"total": 0, "sub": 0, "del": 0, "ins": 0})
                d["total"] += 1; d["del"] += 1
        for i, t in enumerate(p):
            if i not in matched_p:
                d = cats.setdefault(cat(t), {"total": 0, "sub": 0, "del": 0, "ins": 0})
                d["ins"] += 1
    return cats


class _BarNote(NamedTuple):
    measure: int
    written: int
    grace: bool = False


def bar_pitch_f1(pred_notes, gt_notes):
    """Multiset match of (bar index, written pitch), independent of small rhythm misreads."""
    pc = Counter((n.measure, n.written) for n in pred_notes if not n.grace)
    gc = Counter((n.measure, n.written) for n in gt_notes if not n.grace)
    tp = sum((pc & gc).values())
    p = tp / max(1, sum(pc.values()))
    r = tp / max(1, sum(gc.values()))
    return 2 * p * r / max(1e-9, p + r)


def _tok_midi(tok: str) -> Optional[int]:
    if not tok.startswith(("note-", "gracenote-", "chord-")):
        return None
    return pitch_to_midi(tok.split("-", 1)[1].split("_", 1)[0])


_STACK_CLOSERS = ("rest-", "multirest-", "gracenote-", "barline")  # mirrors semantic.CHORD_BARRIERS


def _note_groups(seq: Sequence[str]) -> Tuple[List[str], List[List[str]], int]:
    mains: List[str] = []
    stacks: List[List[str]] = []
    orphans = 0
    open_stack = False
    for t in seq:
        if t.startswith("note-"):
            mains.append(t); stacks.append([]); open_stack = True
        elif t.startswith("chord-"):
            if open_stack:
                stacks[-1].append(t)
            else:
                orphans += 1
        elif t.startswith(_STACK_CLOSERS):
            open_stack = False
    return mains, stacks, orphans


def chord_tone_counts(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, int]:
    tp_r = tp_p = n_gt = n_pred = 0
    for p, g in zip(preds, gts):
        pm, ps, po = _note_groups(p)
        gm, gs, go = _note_groups(g)
        n_pred += sum(len(s) for s in ps) + po
        n_gt += sum(len(s) for s in gs) + go
        if not any(ps) and not any(gs):
            continue
        for i, j in align(pm, gm):
            sp = Counter([_tok_midi(pm[i])] + [_tok_midi(t) for t in ps[i]])
            sg = Counter([_tok_midi(gm[j])] + [_tok_midi(t) for t in gs[j]])
            both = sum((sp & sg).values())
            hits = max(0, both - int(_tok_midi(pm[i]) in sg))
            tp_p += hits
            tp_r += hits
    return {"n_chord_gt": n_gt, "n_chord_pred": n_pred, "chord_tp_recall": tp_r, "chord_tp_precision": tp_p}


HOLLOW_DURS = ("whole", "half", "double_whole", "quadruple_whole")


def chord_cell(main_tok: str, n_tones: int) -> str:
    """Cell of a stack: size 2 / 3 / 4+ (main note + tones) x density 16th / 8th / quarter / half+."""
    dur = (main_tok.split("_", 1) + ["quarter"])[1] if main_tok.startswith("note-") else "quarter"
    base = dur.rstrip(".").split("_fermata")[0]
    if base in ("sixteenth", "thirty_second", "sixty_fourth"):
        dens = "16th"
    elif base == "eighth":
        dens = "8th"
    elif base in HOLLOW_DURS:
        dens = "half+"
    else:
        dens = "quarter"
    size = 1 + n_tones
    return f"{'4+' if size >= 4 else size}x{dens}"


def chord_tone_cells(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, Dict[str, int]]:
    """chord_tone_counts per chord_cell; a cell holds n_gt / tp_recall / n_pred / tp_precision."""
    cells: Dict[str, Dict[str, int]] = {}

    def cell(name: str) -> Dict[str, int]:
        return cells.setdefault(name, {"n_gt": 0, "tp_recall": 0, "n_pred": 0, "tp_precision": 0})

    for p, g in zip(preds, gts):
        pm, ps, _ = _note_groups(p)
        gm, gs, _ = _note_groups(g)
        for m, s in zip(gm, gs):
            if s:
                cell(chord_cell(m, len(s)))["n_gt"] += len(s)
        for m, s in zip(pm, ps):
            if s:
                cell(chord_cell(m, len(s)))["n_pred"] += len(s)
        if not any(ps) and not any(gs):
            continue
        for i, j in align(pm, gm):
            sp = Counter([_tok_midi(pm[i])] + [_tok_midi(t) for t in ps[i]])
            sg = Counter([_tok_midi(gm[j])] + [_tok_midi(t) for t in gs[j]])
            hits = max(0, sum((sp & sg).values()) - int(_tok_midi(pm[i]) in sg))
            if ps[i]:
                cell(chord_cell(pm[i], len(ps[i])))["tp_precision"] += hits
            if gs[j]:
                cell(chord_cell(gm[j], len(gs[j])))["tp_recall"] += hits
    return dict(sorted(cells.items()))


def sort_stacks(seq: Sequence[str]) -> List[str]:
    out = list(seq)
    i = 0
    while i < len(out):
        if out[i].startswith("chord-"):
            j = i
            while j < len(out) and out[j].startswith("chord-"):
                j += 1
            out[i:j] = sorted(out[i:j], key=lambda t: (-(_tok_midi(t) if _tok_midi(t) is not None else -1), t))
            i = j
        else:
            i += 1
    return out


def bar_pitch_sets(seq: Sequence[str]) -> List[Counter]:
    """Per bar, the multiset of written pitches that start in it (grace notes left out)."""
    bars: List[Counter] = [Counter()]
    content = False
    held: set = set()          # pitches sounding in the onset a tie would extend
    pending_tie = continuing = open_stack = False
    for t in seq:
        if t == "tie":
            pending_tie = True
        elif t.startswith("barline"):
            bars.append(Counter()); content = False
        elif t.startswith("multirest-"):
            try:
                n = max(1, int(t.split("-", 1)[1]))
            except ValueError:
                n = 1
            bars.extend(Counter() for _ in range(n - 1))
            content, pending_tie, open_stack = True, False, False
        elif t.startswith("rest-"):
            content, pending_tie, open_stack = True, False, False
        elif t.startswith("gracenote-"):
            content, open_stack = True, False
        elif t.startswith("note-"):
            m = _tok_midi(t)
            content, open_stack = True, True
            continuing = pending_tie and m is not None and m in held
            pending_tie = False
            if not continuing:
                held = set()
                if m is not None:
                    bars[-1][m] += 1
            if m is not None:
                held.add(m)
        elif t.startswith("chord-"):
            m = _tok_midi(t)
            if open_stack and m is not None:
                if not (continuing and m in held):
                    bars[-1][m] += 1
                held.add(m)
    if not content and len(bars) > 1:
        bars.pop()
    return bars


def align_bars(pred: Sequence[Counter], gt: Sequence[Counter]) -> List[Tuple[int, int]]:
    """Matched (prediction bar, truth bar) pairs; a substitution costs 1 - Jaccard of the pitches."""
    def cost(a: Counter, b: Counter) -> float:
        u = sum((a | b).values())
        return 0.0 if u == 0 else 1.0 - sum((a & b).values()) / u

    n, m = len(pred), len(gt)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = float(i)
    for j in range(1, m + 1):
        dp[0][j] = float(j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(dp[i - 1][j] + 1.0, dp[i][j - 1] + 1.0, dp[i - 1][j - 1] + cost(pred[i - 1], gt[j - 1]))
    pairs: List[Tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        c = dp[i][j]
        if abs(c - (dp[i - 1][j - 1] + cost(pred[i - 1], gt[j - 1]))) < 1e-9:
            pairs.append((i - 1, j - 1)); i -= 1; j -= 1
        elif abs(c - (dp[i - 1][j] + 1.0)) < 1e-9:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs


def token_bar_pitch_f1(pred: Sequence[str], gt: Sequence[str]) -> Tuple[float, bool]:
    """bar_pitch_f1 of two token streams, and whether the bars had to be aligned (bar counts differ)."""
    pb, gb = bar_pitch_sets(pred), bar_pitch_sets(gt)
    if not any(pb) and not any(gb):
        return 1.0, False
    realigned = len(pb) != len(gb)
    mapping = dict(align_bars(pb, gb)) if realigned else {i: i for i in range(len(pb))}
    pn = [_BarNote(mapping.get(i, -1 - i), m) for i, c in enumerate(pb) for m, k in c.items() for _ in range(k)]
    gn = [_BarNote(j, m) for j, c in enumerate(gb) for m, k in c.items() for _ in range(k)]
    return bar_pitch_f1(pn, gn), realigned


def chord_metrics(preds: Sequence[Sequence[str]], gts: Sequence[Sequence[str]]) -> Dict[str, object]:
    out: Dict[str, object] = dict(chord_tone_counts(preds, gts))
    n_gt, n_pred = out["n_chord_gt"], out["n_chord_pred"]
    out["chord_recall"] = out["chord_tp_recall"] / n_gt if n_gt else None
    out["chord_precision"] = out["chord_tp_precision"] / n_pred if n_pred else None
    if n_gt or n_pred:
        sp = [sort_stacks(p) for p in preds]
        sg = [sort_stacks(g) for g in gts]

        def errors(cats: Dict[str, Dict[str, int]]) -> int:
            d = cats.get("chord", {})
            return d.get("sub", 0) + d.get("del", 0) + d.get("ins", 0)

        out["SER_orderfree"] = symbol_error_rate(sp, sg)
        out["chord_errors"] = errors(per_category_errors(preds, gts))
        out["chord_errors_orderfree"] = errors(per_category_errors(sp, sg))
    else:
        out["SER_orderfree"] = symbol_error_rate(preds, gts)
        out["chord_errors"] = out["chord_errors_orderfree"] = 0
    out["chord_order_errors"] = out["chord_errors"] - out["chord_errors_orderfree"]
    f1s: List[float] = []
    realigned = 0
    for p, g in zip(preds, gts):
        f, r = token_bar_pitch_f1(p, g)
        f1s.append(f)
        realigned += int(r)
    out["bar_pitch_f1"] = sum(f1s) / len(f1s) if f1s else None
    out["bars_realigned"] = realigned
    return out
