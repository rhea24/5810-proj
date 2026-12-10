"""D32 - error analysis of the reader v7: every remaining error on the benchmarks classified from the archived dumps.

    python scripts/error_analysis_v7.py
    python scripts/error_analysis_v7.py --no-page-analysis
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from omr.eval.metrics import (AUDIBLE_KINDS, _split_note, _token_kind, align, edit_distance, error_kinds,  # noqa: E402
                              evaluate_sequences, per_category_errors, staff_level_summary)
from omr.inference.postprocess import load_tie_params, rescore_ties  # noqa: E402
import grace_run_order as GRO  # noqa: E402
import tie_label_audit as TLA  # noqa: E402

RECORD = "D32"
OUT_DEFAULT = os.path.join("output", "error_analysis_v7")
VERDICT = os.path.join("output", "eval_v7", "verdict.json")
TIE_PARAMS_V7 = os.path.join("assets", "recognizer", "tie_rescoring_v7.json")
INDEX = os.path.join("data", "primus_index.json")
CAMERA_INDEX = os.path.join("data", "camera_primus_index.json")
SPLIT = os.path.join("data", "primus_split.json")
BENCH = OrderedDict([
    ("s1_test", {"label": "S1 PRIMUS test (v7 + tie rescoring, as scored by the verdict)", "dump": "output/eval_v7/primus_test_preds.json",
                 "archived": "output/eval_v7/primus_test.json", "index": INDEX, "kind": "staff"}),
    ("s1_val", {"label": "S1 PRIMUS validation (greedy dump + v7 tie thresholds; the 'chosen on' split)", "dump": "output/postproc/v7_primus_val_ties.json",
                "archived": "output/eval_v7/primus_val.json", "index": INDEX, "kind": "staff"}),
    ("s2_camera", {"label": "S2 Camera-PrIMuS test (photographed staves)", "dump": "output/eval_v7/camera_test_preds.json",
                   "archived": "output/eval_v7/camera_test.json", "index": CAMERA_INDEX, "kind": "staff"}),
    ("p1_pages", {"label": "P1 synthetic pages, clean (staves the page pipeline cut; keySignature-CM ignored)", "dump": "output/eval_v7/pages_clean_staves.json",
                  "archived": "output/eval_v7/pages_clean.json", "meta": "data/synth_pages/meta.json", "kind": "page"}),
    ("p2_pages", {"label": "P2 real-music pages (Bach chorales, Monteverdi), clean (keySignature-CM ignored)", "dump": "output/eval_v7/corpus_clean_staves.json",
                  "archived": "output/eval_v7/corpus_clean.json", "meta": "data/corpus_pages/meta.json", "kind": "page"}),
])
PAGE_IGNORE = {"keySignature-CM"}
BOX_WIDE, BOX_NARROW, BOX_TALL, BOX_SHORT = 1.2, 0.8, 1.33, 0.75

STEPS = {c: i for i, c in enumerate("CDEFGAB")}
SEMI = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACC = {"": 0, "#": 1, "##": 2, "b": -1, "bb": -2, "n": 0}
CLEF_REF = {"clef-G2": ("G4", 2), "clef-G1": ("G4", 0), "clef-F4": ("F3", 6), "clef-F3": ("F3", 4), "clef-F5": ("F3", 8),
            "clef-C1": ("C4", 0), "clef-C2": ("C4", 2), "clef-C3": ("C4", 4), "clef-C4": ("C4", 6), "clef-C5": ("C4", 8)}
LEVEL = {"quadruple_whole": -2, "double_whole": -1, "whole": 0, "half": 1, "quarter": 2, "eighth": 3, "sixteenth": 4,
         "thirty_second": 5, "sixty_fourth": 6, "hundred_twenty_eighth": 7}
NOTE_LIKE = ("note", "gracenote")
EVENT = ("note", "gracenote", "rest", "multirest")


def cls(tok: str) -> str:
    return tok.split("-", 1)[0] if "-" in tok else tok


def parse_pitch(p: str) -> Tuple[str, str, int]:
    letter, rest = p[:1], p[1:]
    i = 0
    while i < len(rest) and rest[i] in "#bn":
        i += 1
    try:
        octave = int(rest[i:])
    except ValueError:
        octave = 4
    return letter, rest[:i], octave


def diatonic(p: str) -> int:
    letter, _, octave = parse_pitch(p)
    return octave * 7 + STEPS.get(letter, 0)


def semitone(p: str) -> int:
    letter, acc, octave = parse_pitch(p)
    return octave * 12 + SEMI.get(letter, 0) + ACC.get(acc, 0)


def has_accidental(p: str) -> bool:
    return parse_pitch(p)[1] != ""


def parse_dur(d: str) -> Tuple[str, int, bool]:
    fermata = d.endswith("_fermata")
    if fermata:
        d = d[: -len("_fermata")]
    base = d.rstrip(".")
    return base, len(d) - len(base), fermata


def note_parts(tok: str) -> Tuple[str, str]:
    body = tok.split("-", 1)[1] if "-" in tok else tok
    if "_" in body:
        pitch, dur = body.split("_", 1)
        return pitch, dur
    return body, ""


def staff_pos(pitch: str, clef: Optional[str]) -> Optional[int]:
    if clef not in CLEF_REF:
        return None
    ref, refpos = CLEF_REF[clef]
    return diatonic(pitch) - diatonic(ref) + refpos


def pos_band(pos: Optional[int]) -> str:
    if pos is None:
        return "unknown"
    if 0 <= pos <= 8:
        return "inside"
    if pos in (-1, 9):
        return "edge_space"
    if -3 <= pos <= -2:
        return "ledger1_below"
    if 10 <= pos <= 11:
        return "ledger1_above"
    if -5 <= pos <= -4:
        return "ledger2_below"
    if 12 <= pos <= 13:
        return "ledger2_above"
    return "beyond_below" if pos < 0 else "beyond_above"


def clef_in_force(seq: Sequence[str], j: int) -> Optional[str]:
    for k in range(j - 1, -1, -1):
        if seq[k].startswith("clef-"):
            return seq[k]
    return next((t for t in seq if t.startswith("clef-")), None)


def kinds_of(err: dict) -> set:
    if err["type"] == "sub":
        p, g = err["pred"], err["gt"]
        if cls(p) in NOTE_LIKE and cls(g) in NOTE_LIKE:
            pp, pd = _split_note(p)
            gp, gd = _split_note(g)
            out = set()
            if pp != gp:
                out.add("pitch")
            if pd != gd:
                out.add("rhythm")
            return out
        return {_token_kind(p), _token_kind(g)}
    return {_token_kind(err["gt"] if err["type"] == "del" else err["pred"])}


def dur_detail(gd: str, pd: str) -> dict:
    gb, gdots, gf = parse_dur(gd)
    pb, pdots, pf = parse_dur(pd)
    lg, lp = LEVEL.get(gb), LEVEL.get(pb)
    dlevel = None if lg is None or lp is None else lp - lg
    if gb == pb and gdots == pdots and gf != pf:
        sub = "fermata_only"
    elif gb == pb and gdots != pdots and gf == pf:
        sub = "dot_only"
    elif gb == pb:
        sub = "dot_and_fermata"
    elif dlevel is not None and abs(dlevel) == 1 and gdots == pdots and gf == pf:
        sub = "one_flag_or_beam_level"
    elif dlevel is not None and abs(dlevel) >= 2 and gdots == pdots and gf == pf:
        sub = "two_or_more_levels"
    elif dlevel is not None and gdots != pdots:
        sub = "level_and_dot"
    else:
        sub = "other"
    return {"pair": f"{gd}->{pd}", "subkind": sub, "level_delta": dlevel,
            "direction": None if not dlevel else ("pred_coarser" if dlevel < 0 else "pred_finer"),
            "dot_delta": pdots - gdots, "fermata_delta": int(pf) - int(gf)}


def pitch_detail(gp: str, pp: str, clef: Optional[str]) -> dict:
    d_dia = diatonic(pp) - diatonic(gp)
    d_semi = semitone(pp) - semitone(gp)
    gpos, ppos = staff_pos(gp, clef), staff_pos(pp, clef)
    outside = (gpos is not None and (gpos < 0 or gpos > 8)) or (ppos is not None and (ppos < 0 or ppos > 8))
    if d_dia == 0:
        shape = "accidental_only"
    elif abs(d_dia) == 1:
        shape = "one_step"
    elif abs(d_dia) == 2:
        shape = "third"
    elif abs(d_dia) == 7:
        shape = "octave"
    else:
        shape = "other"
    ga, pa = has_accidental(gp), has_accidental(pp)
    change = "none" if not ga and not pa else ("dropped" if ga and not pa else ("added" if pa and not ga else "changed"))
    return {"pair": f"{gp}->{pp}", "diatonic": d_dia, "semitones": d_semi, "shape": shape,
            "accidental_involved": ga or pa, "accidental_true": ga, "accidental_pred": pa, "accidental_change": change,
            "rare_spelling": rare_spelling(gp),
            "clef": clef, "true_pos": gpos, "pred_pos": ppos, "true_band": pos_band(gpos), "pred_band": pos_band(ppos),
            "ledger2_plus": gpos is not None and (gpos <= -4 or gpos >= 12),
            "ledger_miscount": bool(outside and abs(d_dia) in (2, 4))}


RARE_SPELLINGS = {"E#", "B#", "Cb", "Fb"}


def rare_spelling(pitch: str) -> bool:
    letter, acc, _ = parse_pitch(pitch)
    return (letter + acc) in RARE_SPELLINGS or acc in ("##", "bb")


SHARP_ORDER, FLAT_ORDER = "FCGDAEB", "BEADGCF"
KEY_FIFTHS = {"C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5, "F#": 6, "C#": 7, "F": -1, "Bb": -2, "Eb": -3, "Ab": -4, "Db": -5, "Gb": -6, "Cb": -7}


def key_in_force(seq: Sequence[str], j: int) -> Optional[str]:
    return next((seq[k] for k in range(j - 1, -1, -1) if seq[k].startswith("keySignature-")), None)


def key_alteration(key_tok: Optional[str], letter: str) -> str:
    if not key_tok:
        return ""
    n = KEY_FIFTHS.get(key_tok[len("keySignature-"):].rstrip("Mm"), 0)
    if n > 0 and letter in SHARP_ORDER[:n]:
        return "#"
    if n < 0 and letter in FLAT_ORDER[:-n]:
        return "b"
    return ""


def drawn_accidentals(sem: Sequence[str], agn: Optional[Sequence[str]]) -> Optional[Dict[int, List[str]]]:
    if not agn:
        return None
    units: List[List[str]] = []
    pending: List[str] = []
    for t in agn:
        if t.startswith("accidental."):
            pending.append(t)
        elif t.startswith(("note.", "gracenote.")):
            units.append(pending)
            pending = []
        else:
            pending = []
    idx = [k for k, t in enumerate(sem) if cls(t) in NOTE_LIKE]
    if len(idx) != len(units):
        return None
    return dict(zip(idx, units))


def accidental_mechanism(rows: Sequence[dict], pitch_subs: Sequence[dict]) -> Optional[dict]:
    by_id = {r["id"]: r for r in rows}
    drawn = {r["id"]: drawn_accidentals(r["gt"], r.get("agnostic")) for r in rows}
    n_with = sum(d is not None for d in drawn.values())
    if not n_with:
        return None

    def mech(seq, j, acc, letter, d):
        if d is None:
            return "unknown"
        if d.get(j):
            return "drawn"
        return "key_signature" if key_alteration(key_in_force(seq, j), letter) == acc else "carried_in_bar"

    true_acc, dropped, changed, added, dropped_key, rare_err = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
    pairs: Dict[str, Counter] = defaultdict(Counter)
    for e in pitch_subs:
        r = by_id[e["id"]]
        letter, acc, _ = parse_pitch(note_parts(e["gt"])[0])
        d = drawn[r["id"]]
        if acc:
            m = mech(r["gt"], e["j"], acc, letter, d)
            true_acc[m] += 1
            ch = e["pitch"]["accidental_change"]
            if ch == "dropped":
                dropped[m] += 1
                pairs[m][e["pitch"]["pair"]] += 1
                if m == "key_signature":
                    dropped_key[key_in_force(r["gt"], e["j"]) or "none"] += 1
            elif ch == "changed":
                changed[m] += 1
            if e["pitch"]["rare_spelling"]:
                rare_err[m] += 1
            e["accidental_mechanism"] = m
        elif e["pitch"]["accidental_change"] == "added":
            natural = d is not None and any(t.startswith("accidental.natural") for t in d.get(e["j"], []))
            added["unknown" if d is None else ("natural_drawn" if natural else "no_glyph")] += 1
    pop, pop_rare, plain_natural = Counter(), Counter(), 0
    for r in rows:
        d = drawn[r["id"]]
        if d is None:
            continue
        g = r["gt"]
        for k, t in enumerate(g):
            if cls(t) != "note":
                continue
            p = note_parts(t)[0]
            letter, acc, _ = parse_pitch(p)
            if acc:
                m = mech(g, k, acc, letter, d)
                pop[m] += 1
                if rare_spelling(p):
                    pop_rare[m] += 1
            elif any(x.startswith("accidental.natural") for x in d.get(k, [])):
                plain_natural += 1
    return {"definition": "for a pitch error whose TRUE note carries an accidental: 'drawn' = an accidental glyph stands right before the note in the "
                          "agnostic label; 'key_signature' = no glyph, the alteration is the key signature's; 'carried_in_bar' = no glyph and not in the key",
            "staves_with_agnostic": n_with, "staves": len(rows),
            "true_accidental_by_mechanism": true_acc, "dropped_by_mechanism": dropped, "changed_by_mechanism": changed,
            "added_by_glyph": added, "dropped_key_signature_by_key": OrderedDict(dropped_key.most_common()),
            "dropped_top_pairs_by_mechanism": {m: top_pairs(c, 8) for m, c in pairs.items()},
            "rare_spelling_errors_by_mechanism": rare_err,
            "population_by_mechanism": pop, "population_rare_spelling_by_mechanism": pop_rare,
            "population_plain_notes_with_natural_glyph": plain_natural,
            "wrong_share_by_mechanism": {m: round(true_acc.get(m, 0) / pop[m], 5) for m in pop if pop[m]}}


def note_population(gts: Sequence[Sequence[str]]) -> dict:
    n = acc = rare = l2 = outside = 0
    for g in gts:
        for k, t in enumerate(g):
            if cls(t) != "note":
                continue
            n += 1
            p = note_parts(t)[0]
            acc += has_accidental(p)
            rare += rare_spelling(p)
            pos = staff_pos(p, clef_in_force(g, k))
            if pos is not None:
                l2 += pos <= -4 or pos >= 12
                outside += pos < 0 or pos > 8
    return {"notes": n, "with_accidental": acc, "rare_spelling": rare, "at_or_beyond_second_ledger_line": l2, "outside_staff": outside}


def seq_position(seq: Sequence[str], k: int) -> List[str]:
    flags = []
    if k == 0:
        flags.append("first")
    if k == len(seq) - 1:
        flags.append("last")
    if k > 0 and cls(seq[k - 1]) == "barline":
        flags.append("after_barline")
    if k + 1 < len(seq) and cls(seq[k + 1]) == "barline":
        flags.append("before_barline")
    t = seq[k]
    if cls(t) in NOTE_LIKE:
        d = note_parts(t)[1]
        prev = next((seq[a] for a in range(k - 1, -1, -1) if cls(seq[a]) in NOTE_LIKE), None)
        nxt = next((seq[a] for a in range(k + 1, len(seq)) if cls(seq[a]) in NOTE_LIKE), None)
        if prev and nxt and note_parts(prev)[1] == d and note_parts(nxt)[1] == d:
            flags.append("inside_equal_duration_run")
        if prev and note_parts(prev) == note_parts(t):
            flags.append("repeats_previous_note")
    if not flags:
        flags.append("internal")
    return flags


def barline_detail(seq: Sequence[str], k: int) -> dict:
    n = len(seq)
    where = "final" if k == n - 1 else ("first" if k == 0 else "internal")
    prev = seq[k - 1] if k > 0 else None
    nxt = seq[k + 1] if k + 1 < n else None
    return {"where": where, "prev_class": cls(prev) if prev else None, "next_class": cls(nxt) if nxt else None,
            "doubled": bool((prev and cls(prev) == "barline") or (nxt and cls(nxt) == "barline")),
            "next_to_special_barline": bool((prev and prev.startswith("barline-")) or (nxt and nxt.startswith("barline-"))
                                            or seq[k].startswith("barline-")),
            "after_multirest": bool(prev and cls(prev) == "multirest"),
            "variant": seq[k]}


def staff_errors(pred: Sequence[str], gt: Sequence[str]) -> List[dict]:
    pairs = align(pred, gt)
    mg = {j: i for i, j in pairs}
    mp = {i: j for i, j in pairs}
    errs: List[dict] = []
    for i, j in pairs:
        if pred[i] != gt[j]:
            errs.append({"type": "sub", "i": i, "j": j, "pred": pred[i], "gt": gt[j], "cat": cls(gt[j])})
    for j, t in enumerate(gt):
        if j not in mg:
            errs.append({"type": "del", "i": None, "j": j, "pred": None, "gt": t, "cat": cls(t)})
    for i, t in enumerate(pred):
        if i not in mp:
            errs.append({"type": "ins", "i": i, "j": None, "pred": t, "gt": None, "cat": cls(t)})
    errs.sort(key=lambda e: (e["j"] if e["j"] is not None else (mp.get(e["i"] - 1, -1) + 0.5 if e["i"] else -0.5)))
    gt_runs = set()
    for s, e in GRO.grace_runs(gt):
        gt_runs.update(range(s, e))
    pred_runs = set()
    for s, e in GRO.grace_runs(pred):
        pred_runs.update(range(s, e))
    for e in errs:
        e["kinds"] = sorted(kinds_of(e))
        e["audible"] = bool(set(e["kinds"]) & set(AUDIBLE_KINDS))
        g, p, c = e["gt"], e["pred"], e["cat"]
        if e["type"] == "sub":
            gc, pc = cls(g), cls(p)
            e["pred_cat"] = pc
            if gc in NOTE_LIKE and pc in NOTE_LIKE:
                gp, gd = note_parts(g)
                pp, pd = note_parts(p)
                if gc != pc:
                    e["sub_kind"] = "class"
                    e["class_pair"] = f"{gc}->{pc}"
                else:
                    e["sub_kind"] = "pitch" if gp != pp and gd == pd else ("duration" if gp == pp else "both")
                if gp != pp:
                    e["pitch"] = pitch_detail(gp, pp, clef_in_force(gt, e["j"]))
                if gd != pd:
                    e["duration"] = dur_detail(gd, pd)
            else:
                e["sub_kind"] = "class"
                e["class_pair"] = f"{gc}->{pc}"
                if gc == pc:
                    e["pair"] = f"{g}->{p}"
                    if gc == "multirest":
                        try:
                            e["multirest_delta"] = int(p.split("-", 1)[1]) - int(g.split("-", 1)[1])
                            e["multirest_digits"] = f"{len(g.split('-', 1)[1])}->{len(p.split('-', 1)[1])}"
                        except ValueError:
                            pass
                    if gc == "rest":
                        e["duration"] = dur_detail(g.split("-", 1)[1], p.split("-", 1)[1])
                    e["sub_kind"] = "same_class"
        else:
            seq, k = (gt, e["j"]) if e["type"] == "del" else (pred, e["i"])
            e["position"] = seq_position(seq, k)
        tok = g if e["type"] != "ins" else p
        if c == "barline":
            seq, k = (gt, e["j"]) if e["type"] != "ins" else (pred, e["i"])
            e["barline"] = barline_detail(seq, k)
        if c == "tie":
            seq, k = (gt, e["j"]) if e["type"] != "ins" else (pred, e["i"])
            e["tie_context"] = TLA.tie_context(seq, k)
            e["tie_set_aside"] = k in set(TLA.setaside_positions(seq))
        if c == "gracenote" or (e["type"] == "ins" and cls(tok) == "gracenote"):
            e["grace_in_run"] = (e["j"] in gt_runs) if e["type"] != "ins" else (e["i"] in pred_runs)
    return errs


def fine_class(e: dict) -> str:
    c, t = e["cat"], e["type"]
    if c in ("note", "gracenote"):
        name = "note" if c == "note" else "grace"
        if t == "sub":
            k = e.get("sub_kind")
            if k == "class":
                return f"{name} read as {e.get('pred_cat')}"
            return f"{name} substitution: {k} only" if k in ("pitch", "duration") else f"{name} substitution: pitch+duration"
        return f"{name} {'deletion' if t == 'del' else 'insertion'}"
    if c == "tie":
        if t == "ins":
            return "tie insertion: same pitch across one barline (set-aside class)" if e.get("tie_set_aside") else "tie insertion: other"
        if t == "del":
            return "tie deletion"
        return "tie substitution"
    if c == "barline":
        if t == "sub":
            return "barline substitution"
        where = e["barline"]["where"]
        return f"barline {'deletion' if t == 'del' else 'insertion'}: {'final position' if where == 'final' else 'internal'}"
    if t == "sub" and e.get("pred_cat") not in (None, c):
        return f"{c} read as {e.get('pred_cat')}"
    return f"{c} {'substitution' if t == 'sub' else ('deletion' if t == 'del' else 'insertion')}"


AUDIBLE_STAFF_CLASSES = ("pitch", "duration", "deletion", "insertion", "pitch+duration", "grace order", "other")


def audible_staff_class(e: dict) -> Optional[str]:
    if not e["audible"]:
        return None
    c, t = e["cat"], e["type"]
    if t == "sub" and c in NOTE_LIKE and e.get("sub_kind") in ("pitch", "duration", "both"):
        return {"pitch": "pitch", "duration": "duration", "both": "pitch+duration"}[e["sub_kind"]]
    if t == "del" and c in EVENT:
        return "deletion"
    if t == "ins" and (c in EVENT):
        return "insertion"
    return "other"


def ranked(counter: Counter, total: int, audible: Optional[Counter] = None, top: Optional[int] = None) -> List[dict]:
    rows = []
    for k, v in counter.most_common(top):
        r = {"class": k, "count": v, "share_of_all_errors": round(v / max(total, 1), 4)}
        if audible is not None:
            r["audible_count"] = audible.get(k, 0)
        rows.append(r)
    return rows


def dist(values: Sequence[float]) -> Optional[dict]:
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"n": len(v), "median": round(float(statistics.median(v)), 4), "mean": round(float(statistics.fmean(v)), 4),
            "share_below_0.9": round(sum(x < 0.9 for x in v) / len(v), 4), "share_below_0.6": round(sum(x < 0.6 for x in v) / len(v), 4)}


def size_stats(rows: Sequence[dict]) -> dict:
    toks = [r["n_tokens"] for r in rows]
    widths = [r["width"] for r in rows if r.get("width")]
    out = {"n": len(rows)}
    if toks:
        out.update({"tokens_median": statistics.median(toks), "tokens_mean": round(statistics.fmean(toks), 2)})
    if widths:
        out.update({"width_px_median": statistics.median(widths), "width_px_mean": round(statistics.fmean(widths), 1)})
    return out


def top_pairs(counter: Counter, n: int = 15) -> List[List]:
    return [[k, v] for k, v in counter.most_common(n)]


def analyze_set(name: str, rows: List[dict]) -> dict:
    preds = [r["pred"] for r in rows]
    gts = [r["gt"] for r in rows]
    t0 = time.time()
    all_errs: List[dict] = []
    per_staff: Dict[str, List[dict]] = {}
    for r in rows:
        errs = staff_errors(r["pred"], r["gt"])
        for e in errs:
            e["id"] = r["id"]
        r["errors"] = errs
        r["n_errors"] = len(errs)
        r["n_audible_errors"] = sum(e["audible"] for e in errs)
        per_staff[r["id"]] = errs
        all_errs.extend(errs)
    cats = per_category_errors(preds, gts)
    n_tokens = sum(len(g) for g in gts)
    total_ed = sum(edit_distance(p, g) for p, g in zip(preds, gts))
    cat_from_errs: Dict[str, Counter] = defaultdict(Counter)
    for e in all_errs:
        cat_from_errs[e["cat"]][e["type"]] += 1
    cat_ok = all(cats[c][t] == cat_from_errs[c][t] for c in cats for t in ("sub", "del", "ins"))
    assert len(all_errs) == total_ed, f"{name}: {len(all_errs)} classified errors but edit distance {total_ed}"
    assert cat_ok, f"{name}: per-category counts differ from per_category_errors"
    staff = staff_level_summary(preds, gts)
    strip = lambda q: q[:-1] if q and q[-1] == "barline" else q
    metrics = evaluate_sequences(preds, gts)
    audible_total = sum(e["audible"] for e in all_errs)
    grace = GRO.score_items([{"id": r["id"], "pred": r["pred"], "gt": r["gt"]} for r in rows])
    order_only = grace["official"]["errors"] - grace["order_free"]["errors"]
    classes: Counter = Counter()
    classes_aud: Counter = Counter()
    for e in all_errs:
        if e["cat"] == "gracenote" or (e["type"] == "ins" and cls(e["pred"]) == "gracenote"):
            continue
        k = fine_class(e)
        classes[k] += 1
        if e["audible"]:
            classes_aud[k] += 1
    of = grace["order_free"]
    g_rows = {"grace: order only (label order vs drawn order; official - order-free)": order_only,
              "grace residual substitution (order-free)": of["sub"], "grace residual deletion (order-free)": of["del"],
              "grace residual insertion (order-free)": of["ins"]}
    for k, v in g_rows.items():
        if v:
            classes[k] = v
            classes_aud[k] = v
    assert sum(classes.values()) == len(all_errs), f"{name}: ranked classes do not add up ({sum(classes.values())} vs {len(all_errs)})"
    note_errs = [e for e in all_errs if e["cat"] == "note" or (e["type"] == "ins" and cls(e["pred"]) == "note")]
    subs = [e for e in note_errs if e["type"] == "sub"]
    pitch_subs = [e for e in subs if "pitch" in e and e.get("sub_kind") in ("pitch", "both")]
    dur_subs = [e for e in subs if "duration" in e and e.get("sub_kind") in ("duration", "both")]
    pitch_only = [e for e in subs if e.get("sub_kind") == "pitch"]
    dur_only = [e for e in subs if e.get("sub_kind") == "duration"]
    both = [e for e in subs if e.get("sub_kind") == "both"]
    outside = [e for e in pitch_subs if e["pitch"]["true_band"] != "inside"]
    population = note_population(gts)
    notes = {
        "substitutions": {"total": len(subs), "pitch_only": len(pitch_only), "duration_only": len(dur_only), "pitch_and_duration": len(both),
                          "class_change": Counter(e.get("class_pair") for e in subs if e.get("sub_kind") == "class")},
        "pitch_errors": {
            "n": len(pitch_subs),
            "diatonic_distance_signed": OrderedDict(sorted(Counter(e["pitch"]["diatonic"] for e in pitch_subs).items())),
            "semitone_distance_signed": OrderedDict(sorted(Counter(e["pitch"]["semitones"] for e in pitch_subs).items())),
            "shape": Counter(e["pitch"]["shape"] for e in pitch_subs),
            "accidental_involved": sum(e["pitch"]["accidental_involved"] for e in pitch_subs),
            "accidental_true": sum(e["pitch"]["accidental_true"] for e in pitch_subs),
            "accidental_pred": sum(e["pitch"]["accidental_pred"] for e in pitch_subs),
            "accidental_only_same_position": sum(e["pitch"]["shape"] == "accidental_only" for e in pitch_subs),
            "by_clef": Counter(e["pitch"]["clef"] or "none" for e in pitch_subs),
            "true_position_band": Counter(e["pitch"]["true_band"] for e in pitch_subs),
            "pred_position_band": Counter(e["pitch"]["pred_band"] for e in pitch_subs),
            "true_outside_staff": len(outside),
            "ledger_miscount": sum(e["pitch"]["ledger_miscount"] for e in pitch_subs),
            "ledger_miscount_share_of_outside": round(sum(e["pitch"]["ledger_miscount"] for e in outside) / max(len(outside), 1), 4),
            "accidental_change": Counter(e["pitch"]["accidental_change"] for e in pitch_subs),
            "rare_spelling_true": sum(e["pitch"]["rare_spelling"] for e in pitch_subs),
            "true_at_or_beyond_second_ledger_line": sum(e["pitch"]["ledger2_plus"] for e in pitch_subs),
            "true_at_or_beyond_second_ledger_line_third_off": sum(e["pitch"]["ledger2_plus"] and e["pitch"]["shape"] == "third" for e in pitch_subs),
            "population": population,
            "wrong_share_of_population": {
                "all_notes": round(len(pitch_subs) / max(population["notes"], 1), 5),
                "with_accidental": round(sum(e["pitch"]["accidental_true"] for e in pitch_subs) / max(population["with_accidental"], 1), 5),
                "rare_spelling": round(sum(e["pitch"]["rare_spelling"] for e in pitch_subs) / max(population["rare_spelling"], 1), 5),
                "at_or_beyond_second_ledger_line": round(sum(e["pitch"]["ledger2_plus"] for e in pitch_subs) / max(population["at_or_beyond_second_ledger_line"], 1), 5),
                "outside_staff": round(len(outside) / max(population["outside_staff"], 1), 5)},
            "shape_by_band": {b: Counter(e["pitch"]["shape"] for e in pitch_subs if e["pitch"]["true_band"] == b)
                              for b in sorted({e["pitch"]["true_band"] for e in pitch_subs})},
            "top_pairs": top_pairs(Counter(e["pitch"]["pair"] for e in pitch_subs)),
            "accidental_mechanism": accidental_mechanism(rows, pitch_subs),
        },
        "duration_errors": {
            "n": len(dur_subs),
            "subkind": Counter(e["duration"]["subkind"] for e in dur_subs),
            "direction": Counter(e["duration"]["direction"] or "none" for e in dur_subs),
            "level_delta": OrderedDict(sorted(Counter(e["duration"]["level_delta"] for e in dur_subs).items(), key=lambda x: (x[0] is None, x[0]))),
            "dot_delta": Counter(e["duration"]["dot_delta"] for e in dur_subs),
            "fermata_delta": Counter(e["duration"]["fermata_delta"] for e in dur_subs),
            "top_pairs": top_pairs(Counter(e["duration"]["pair"] for e in dur_subs), 20),
        },
        "deletions": {"n": sum(e["type"] == "del" for e in note_errs),
                      "position": Counter(f for e in note_errs if e["type"] == "del" for f in e["position"]),
                      "duration": Counter(note_parts(e["gt"])[1] for e in note_errs if e["type"] == "del")},
        "insertions": {"n": sum(e["type"] == "ins" for e in note_errs),
                       "position": Counter(f for e in note_errs if e["type"] == "ins" for f in e["position"]),
                       "duration": Counter(note_parts(e["pred"])[1] for e in note_errs if e["type"] == "ins")},
    }
    g_errs = [e for e in all_errs if e["cat"] == "gracenote" or (e["type"] == "ins" and cls(e["pred"]) == "gracenote")]
    g_subs = [e for e in g_errs if e["type"] == "sub"]
    g_same = [e for e in g_subs if e.get("sub_kind") != "class"]
    grace_detail = {
        "official_errors": len(g_errs), "order_free_errors": of["errors"], "order_only": order_only,
        "official_sub_kind": Counter(e.get("sub_kind") for e in g_subs),
        "official_in_run": Counter(("run" if e.get("grace_in_run") else "single") + "/" + e["type"] for e in g_errs),
        "official_pitch_shape": Counter(e["pitch"]["shape"] for e in g_same if "pitch" in e),
        "official_pitch_diatonic": OrderedDict(sorted(Counter(e["pitch"]["diatonic"] for e in g_same if "pitch" in e).items())),
        "official_duration_pairs": top_pairs(Counter(e["duration"]["pair"] for e in g_same if "duration" in e)),
        "class_change": Counter(e.get("class_pair") for e in g_subs if e.get("sub_kind") == "class"),
        "score": grace,
    }
    t_errs = [e for e in all_errs if e["cat"] == "tie"]
    tie_sa = TLA.score_rows([(r["id"], r["pred"], r["gt"], None) for r in rows])
    ties = {"errors": len(t_errs), "by_type": Counter(e["type"] for e in t_errs),
            "by_type_and_context": Counter(f"{e['type']}/{e['tie_context']}" for e in t_errs),
            "set_aside_class": Counter(f"{e['type']}/set-aside" for e in t_errs if e["tie_set_aside"]),
            "official_row": tie_sa["official"], "set_aside_row": tie_sa["setaside"], "set_aside_detail": tie_sa["setaside_class"]}
    b_errs = [e for e in all_errs if e["cat"] == "barline"]
    barlines = {"errors": len(b_errs), "by_type": Counter(e["type"] for e in b_errs),
                "by_type_and_where": Counter(f"{e['type']}/{e['barline']['where']}" for e in b_errs),
                "doubled_barline": Counter(e["type"] for e in b_errs if e["barline"]["doubled"]),
                "after_multirest": Counter(e["type"] for e in b_errs if e["barline"]["after_multirest"]),
                "next_to_special_barline": Counter(e["type"] for e in b_errs if e["barline"]["next_to_special_barline"]),
                "variant": Counter(e["barline"]["variant"] for e in b_errs),
                "neighbour_classes": top_pairs(Counter(f"{e['type']}: {e['barline']['prev_class']}|{e['barline']['next_class']}" for e in b_errs), 12),
                "substitution_pairs": top_pairs(Counter(f"{e['gt']}->{e['pred']}" for e in b_errs if e["type"] == "sub"))}
    def small(cat: str) -> dict:
        es = [e for e in all_errs if e["cat"] == cat or (e["type"] == "ins" and cls(e["pred"]) == cat)]
        d = {"errors": len(es), "by_type": Counter(e["type"] for e in es),
             "substitution_pairs": top_pairs(Counter(f"{e['gt']}->{e['pred']}" for e in es if e["type"] == "sub")),
             "deleted": top_pairs(Counter(e["gt"] for e in es if e["type"] == "del"), 8),
             "inserted": top_pairs(Counter(e["pred"] for e in es if e["type"] == "ins"), 8)}
        if cat == "multirest":
            d["multirest_delta"] = Counter(e.get("multirest_delta") for e in es if e["type"] == "sub")
            d["multirest_digits"] = Counter(e.get("multirest_digits") for e in es if e["type"] == "sub")
        if cat == "rest":
            d["duration_subkind"] = Counter(e["duration"]["subkind"] for e in es if "duration" in e)
        return d
    hist = Counter(min(r["n_errors"], 3) for r in rows)
    aud_rows = [r for r in rows if r["n_audible_errors"] > 0]
    dominant: Counter = Counter()
    pure: Counter = Counter()
    for r in aud_rows:
        of_kinds = error_kinds(GRO.sort_runs(r["pred"]), GRO.sort_runs(r["gt"]))
        if not (of_kinds & set(AUDIBLE_KINDS)):
            r["audible_class"] = "grace order"
            dominant["grace order"] += 1
            pure["grace order"] += 1
            continue
        c = Counter(audible_staff_class(e) for e in r["errors"] if e["audible"])
        best = max(c.items(), key=lambda kv: (kv[1], -AUDIBLE_STAFF_CLASSES.index(kv[0])))[0]
        r["audible_class"] = best
        dominant[best] += 1
        if len(c) == 1:
            pure[best] += 1
        else:
            pure["mixed"] += 1
    exact_rows = [r for r in rows if r["n_errors"] == 0]
    wrong_rows = [r for r in rows if r["n_errors"] > 0]
    bins = [(0, 800), (800, 1200), (1200, 1600), (1600, 2000), (2000, 10 ** 9)]
    by_width = []
    if any(r.get("width") for r in rows):
        for lo, hi in bins:
            rs = [r for r in rows if r.get("width") and lo <= r["width"] < hi]
            if not rs:
                continue
            by_width.append({"width_px": f"{lo}-{hi if hi < 10 ** 9 else 'max'}", "staves": len(rs),
                             "wrong_share": round(sum(r["n_errors"] > 0 for r in rs) / len(rs), 4),
                             "audible_share": round(sum(r["n_audible_errors"] > 0 for r in rs) / len(rs), 4),
                             "errors_per_1000_tokens": round(1000.0 * sum(r["n_errors"] for r in rs) / max(sum(r["n_tokens"] for r in rs), 1), 2)})
    by_len = []
    for lo, hi in ((0, 15), (15, 25), (25, 35), (35, 50), (50, 10 ** 9)):
        rs = [r for r in rows if lo <= r["n_tokens"] < hi]
        if rs:
            by_len.append({"tokens": f"{lo}-{hi if hi < 10 ** 9 else 'max'}", "staves": len(rs),
                           "wrong_share": round(sum(r["n_errors"] > 0 for r in rs) / len(rs), 4),
                           "audible_share": round(sum(r["n_audible_errors"] > 0 for r in rs) / len(rs), 4),
                           "errors_per_1000_tokens": round(1000.0 * sum(r["n_errors"] for r in rs) / max(sum(r["n_tokens"] for r in rs), 1), 2)})
    top20 = sorted(rows, key=lambda r: (-r["n_errors"], -r["n_audible_errors"], r["id"]))[:20]
    staff_level = {
        "staves": len(rows), "exact": staff["exact"], "wrong": staff["wrong"], "audible": staff["audible"],
        "tie_only": staff["tie_only"], "notation_only": staff["notation_only"], "tie_notation": staff["tie_notation"],
        "errors_per_staff": {"0": hist.get(0, 0), "1": hist.get(1, 0), "2": hist.get(2, 0), "3+": hist.get(3, 0)},
        "audible_staves_with_one_error": sum(1 for r in aud_rows if r["n_errors"] == 1),
        "audible_staves_with_one_audible_error": sum(1 for r in aud_rows if r["n_audible_errors"] == 1),
        "audible_staves_single_class_dominant": dominant, "audible_staves_single_class_pure": pure,
        "size": {"exact": size_stats(exact_rows), "wrong": size_stats(wrong_rows), "audibly_wrong": size_stats(aud_rows)},
        "by_width": by_width, "by_length": by_len,
        "top20": [{"id": r["id"], "errors": r["n_errors"], "audible_errors": r["n_audible_errors"], "tokens": r["n_tokens"],
                   "classes": Counter(fine_class(e) for e in r["errors"]), "audible_class": r.get("audible_class")} for r in top20],
    }
    out = OrderedDict([
        ("benchmark", name), ("record", RECORD),
        ("totals", {"staves": len(rows), "tokens": n_tokens, "errors": len(all_errs), "audible_errors": audible_total,
                    "SER": metrics["SER"], "SER_pct": round(100 * metrics["SER"], 4), "SeqER": metrics["SeqER"],
                    "SER_final_barline_set_aside": evaluate_sequences([strip(p) for p in preds], [strip(g) for g in gts])["SER"],
                    "PA": metrics["PA"], "RA": metrics["RA"], "NLA": metrics["NLA"],
                    "staves_exact": staff["exact"], "staves_audible": staff["audible"]}),
        ("categories", {c: dict(v, errors=v["sub"] + v["del"] + v["ins"], rate=round((v["sub"] + v["del"] + v["ins"]) / max(v["total"], 1), 5))
                        for c, v in sorted(cats.items(), key=lambda kv: -(kv[1]["sub"] + kv[1]["del"] + kv[1]["ins"]))}),
        ("ranked_classes", ranked(classes, len(all_errs), classes_aud)),
        ("audible_classes", ranked(classes_aud, audible_total)),
        ("notes", notes), ("grace", grace_detail), ("ties", ties), ("barlines", barlines),
        ("rests", small("rest")), ("multirests", small("multirest")), ("clefs", small("clef")),
        ("keySignatures", small("keySignature")), ("timeSignatures", small("timeSignature")),
        ("staff_level", staff_level),
    ])
    print(f"  classified in {time.time() - t0:.1f} s")
    if any(r.get("conf") for r in rows):
        out["confidence"] = confidence_analysis(rows)
    return out


def confidence_analysis(rows: Sequence[dict]) -> dict:
    wrong_c, around_c, correct_c, del_around = [], [], [], []
    lowest = second = 0
    n_with_tok = 0
    by_class: Dict[str, List[float]] = defaultdict(list)
    staff_min_below_09 = staff_min_aud = 0
    for r in rows:
        conf = r.get("conf") or []
        pred, gt = r["pred"], r["gt"]
        if not conf:
            continue
        pairs = align(pred, gt)
        mg = {j: i for i, j in pairs}
        wrong_idx = set()
        valid = [c for c in conf if c is not None]
        mn = min(valid) if valid else None
        order = sorted(range(len(conf)), key=lambda i: (conf[i] if conf[i] is not None else 2.0))
        rank = {i: k for k, i in enumerate(order)}
        for e in r["errors"]:
            if e["type"] in ("sub", "ins"):
                i = e["i"]
                c = conf[i] if i < len(conf) else None
                e["conf"] = c
                wrong_idx.add(i)
                nb = [conf[k] for k in (i - 1, i + 1) if 0 <= k < len(conf) and conf[k] is not None]
                e["conf_around"] = nb
                around_c.extend(nb)
                if c is not None:
                    n_with_tok += 1
                    wrong_c.append(c)
                    by_class[fine_class(e)].append(c)
                    if mn is not None and c <= mn:
                        lowest += 1
                    if rank.get(i, 99) <= 1:
                        second += 1
            else:
                j = e["j"]
                left = next((mg[a] for a in range(j - 1, -1, -1) if a in mg), None)
                right = next((mg[a] for a in range(j + 1, len(gt)) if a in mg), None)
                nb = [conf[k] for k in (left, right) if k is not None and k < len(conf) and conf[k] is not None]
                e["conf_around"] = nb
                del_around.extend(nb)
                around_c.extend(nb)
        correct_c.extend(c for i, c in enumerate(conf) if i not in wrong_idx and c is not None)
        if r["n_audible_errors"] and mn is not None:
            staff_min_aud += 1
            staff_min_below_09 += mn < 0.9
    return {
        "wrong_tokens": dist(wrong_c), "tokens_around_wrong": dist(around_c), "tokens_around_deletions": dist(del_around),
        "correct_tokens": dist(correct_c),
        "wrong_token_is_staff_minimum": lowest, "wrong_token_in_staff_two_lowest": second, "wrong_tokens_with_confidence": n_with_tok,
        "share_wrong_is_staff_minimum": round(lowest / max(n_with_tok, 1), 4),
        "audibly_wrong_staves_with_min_conf_below_0.9": staff_min_below_09, "audibly_wrong_staves": staff_min_aud,
        "by_class": {k: dist(v) for k, v in sorted(by_class.items(), key=lambda kv: -len(kv[1]))},
    }


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def inserted_tie_prob(toks: Sequence[str], tie_gap: Sequence[float], i: int) -> Optional[float]:
    n = len(toks)
    j = i + 1
    if j < n and toks[j] == "barline" and j + 1 < n:
        j += 1
    gaps = tie_gap[i + 1: j + 1] if i + 1 < len(tie_gap) else []
    return float(max(gaps)) if gaps else None


def load_staff_rows(name: str, cfg: dict) -> Tuple[List[dict], Optional[List[tuple]], dict]:
    d = load_json(cfg["dump"])
    items = d["items"]
    ignore = set(d.get("ignore") or [])
    params = load_tie_params(TIE_PARAMS_V7) if name == "s1_val" else None
    if name == "s1_val" and (params is None or not items or "conf" not in items[0]):
        raise SystemExit("s1_val needs the tie-score dump and assets/recognizer/tie_rescoring_v7.json")
    rows, greedy = [], ([] if params else None)
    for it in items:
        pred, gt = list(it["pred"]), list(it["gt"])
        conf = None
        if params:
            greedy.append((list(pred), list(gt)))
            out, origin = rescore_ties(pred, it["conf"], it["tie_gap"], return_index=True, **params)
            conf = []
            for q, k in enumerate(origin):
                if k >= 0:
                    conf.append(float(it["conf"][k]) if k < len(it["conf"]) else None)
                else:
                    src = origin[q - 1] if q > 0 else -1
                    conf.append(inserted_tie_prob(pred, it["tie_gap"], src) if src >= 0 else None)
            pred = out
        if ignore:
            keep = [k for k, t in enumerate(pred) if t not in ignore]
            pred = [pred[k] for k in keep]
            conf = [conf[k] for k in keep] if conf is not None else None
            gt = [t for t in gt if t not in ignore]
        rows.append({"id": it["id"], "pred": pred, "gt": gt, "n_tokens": len(gt), "conf": conf})
    return rows, greedy, d


def index_fields(path: str, wanted: set, with_agnostic: set) -> Dict[str, dict]:
    out = {}
    for e in GRO.iter_index(path):
        i = e.get("id")
        if i in wanted:
            out[i] = {"width": e.get("width"), "height": e.get("height"),
                      "agnostic": e.get("agnostic") if i in with_agnostic else None,
                      "semantic": e.get("semantic") if i in with_agnostic else None}
    return out


def verify_positions(rows: Sequence[dict], fields: Dict[str, dict]) -> dict:
    n_staves = n_notes = n_match = 0
    mism: List[dict] = []
    by_clef_mism: Counter = Counter()
    for r in rows:
        agn = (fields.get(r["id"]) or {}).get("agnostic")
        if not agn:
            continue
        sem = r["gt"]
        sem_notes = [(k, t) for k, t in enumerate(sem) if cls(t) in NOTE_LIKE]
        agn_notes = [t for t in agn if t.startswith(("note.", "gracenote."))]
        if len(sem_notes) != len(agn_notes):
            continue
        n_staves += 1
        for (k, t), a in zip(sem_notes, agn_notes):
            clef = clef_in_force(sem, k)
            pos, ap = staff_pos(note_parts(t)[0], clef), GRO.agnostic_position(a)
            if pos is None or ap is None:
                continue
            n_notes += 1
            if pos == ap:
                n_match += 1
            else:
                by_clef_mism[clef] += 1
                if len(mism) < 8:
                    mism.append({"id": r["id"], "token": t, "agnostic": a, "computed": pos, "clef": clef})
    return {"staves_checked": n_staves, "notes_checked": n_notes, "notes_matching": n_match,
            "mismatches": n_notes - n_match, "mismatch_examples": mism, "mismatches_by_clef": by_clef_mism}


def run_page_analysis(meta_path: str, n_pages: int, cache: str, force: bool = False) -> Optional[dict]:
    if os.path.exists(cache) and not force:
        return load_json(cache)
    try:
        import cv2
        import numpy as np
        from omr.inference.page import PagePipeline, set_page_ablation
    except Exception as exc:  # pragma: no cover
        print(f"  page analysis unavailable ({type(exc).__name__}: {exc}); falling back to token matching")
        return None
    set_page_ablation([])
    pipe = PagePipeline(None)
    meta = load_json(meta_path)
    base = os.path.dirname(meta_path)
    pages = []
    t0 = time.time()
    for mi, item in enumerate(meta[:n_pages]):
        img = cv2.imread(os.path.join(base, item["file"]), cv2.IMREAD_GRAYSCALE)
        gt_staves = item["staves"]
        if img is None or not gt_staves:
            continue
        page = pipe.analyze(img, deskew=True)
        sc = page.scale
        matched = set()
        recs = []
        for si, s in enumerate(page.staves):
            best, best_d = None, 1e9
            for gi, g in enumerate(gt_staves):
                if gi in matched:
                    continue
                dd = float(np.mean(np.abs(np.array(s.lines) / sc - np.array(g["lines"]))))
                if dd < best_d:
                    best, best_d = gi, dd
            if best is not None and best_d < 0.5 * gt_staves[best]["spacing"]:
                matched.add(best)
                recs.append({"det_index": si, "gt_index": best, "line_dist": round(best_d, 2), "system": s.system,
                             "crop_box": [round(v / sc, 1) for v in s.crop_box], "lines": [round(v / sc, 1) for v in s.lines],
                             "spacing": round(s.spacing / sc, 2), "x0": round(s.x0 / sc, 1), "x1": round(s.x1 / sc, 1)})
        pages.append({"meta_index": mi, "file": item["file"], "source": item.get("source"), "page_w": int(img.shape[1]), "page_h": int(img.shape[0]),
                      "angle": float(page.angle), "scale": sc, "n_detected": len(page.staves), "n_gt": len(gt_staves),
                      "n_systems": page.n_systems, "matched": recs,
                      "all_boxes": [[round(v / sc, 1) for v in s.crop_box] for s in page.staves]})
    out = {"record": RECORD, "meta": meta_path, "n_pages": len(pages), "what": "PagePipeline(None).analyze(img, deskew=True): classical staff "
           "detection and crop boxes only, no recognizer; matched to the true staves as evaluate_pages does on clean pages",
           "seconds": round(time.time() - t0, 1), "pages": pages}
    os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
    with open(cache, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(f"  page analysis: {len(pages)} pages in {out['seconds']} s -> {cache}")
    return out


def box_flags(box: Sequence[float], med_w: float, med_h: float) -> dict:
    w, h = box[2] - box[0], box[3] - box[1]
    rw, rh = (w / med_w if med_w else 1.0), (h / med_h if med_h else 1.0)
    flags = []
    if rw > BOX_WIDE:
        flags.append("wide")
    if rw < BOX_NARROW:
        flags.append("narrow")
    if rh > BOX_TALL:
        flags.append("tall")
    if rh < BOX_SHORT:
        flags.append("short")
    return {"w": round(w, 1), "h": round(h, 1), "ratio_w": round(rw, 3), "ratio_h": round(rh, 3), "flags": flags, "unusual": bool(flags)}


def load_page_rows(name: str, cfg: dict, analysis: Optional[dict], n_pages: int) -> Tuple[List[dict], dict]:
    d = load_json(cfg["dump"])
    items = d["items"]
    meta = load_json(cfg["meta"])[:n_pages]
    strip = lambda toks: [t for t in toks if t not in PAGE_IGNORE]
    names = Counter(m["file"] for m in meta)
    page_key = lambda mi: meta[mi]["file"] if names[meta[mi]["file"]] == 1 else f"{meta[mi]['file']}@{mi}"
    assign: List[Optional[Tuple[int, int]]] = []
    pi, used = 0, set()
    for dump_it in items:
        gt = list(dump_it["gt"])
        found = None
        while pi < len(meta) and found is None:
            for gi, g in enumerate(meta[pi]["staves"]):
                if (pi, gi) not in used and strip(g["tokens"]) == gt:
                    found = (pi, gi)
                    break
            if found is None:
                pi += 1
        if found is not None:
            used.add(found)
        assign.append(found)
    det: Dict[Tuple[int, int], dict] = {}
    medians: Dict[int, Tuple[float, float]] = {}
    analysis_counts: Dict[int, int] = {}
    if analysis is not None:
        for pg in analysis["pages"]:
            mi = pg.get("meta_index")
            if mi is None:
                continue
            boxes = pg["all_boxes"]
            medians[mi] = (statistics.median([b[2] - b[0] for b in boxes]) if boxes else 0.0,
                           statistics.median([b[3] - b[1] for b in boxes]) if boxes else 0.0)
            analysis_counts[mi] = len(pg["matched"])
            for rec in pg["matched"]:
                det[(mi, rec["gt_index"])] = rec
    rows: List[dict] = []
    src: Counter = Counter()
    for k, (dump_it, found) in enumerate(zip(items, assign)):
        gt = list(dump_it["gt"])
        base = {"pred": list(dump_it["pred"]), "gt": gt, "n_tokens": len(gt), "conf": None,
                "clef": next((t for t in gt if t.startswith("clef-")), "none")}
        if found is None:
            src["unmapped"] += 1
            rows.append(dict(base, id=f"unmapped#{k}", width=None, height=None, page="unmapped", source="unmapped", composer="unmapped",
                             part=None, part_name=None, system=None, gt_index=None,
                             box={"flags": [], "unusual": False, "ratio_w": None, "ratio_h": None, "source": "none"}))
            continue
        mi, gi = found
        item, g = meta[mi], meta[mi]["staves"][gi]
        part = item["parts"][g["part"]] if g["part"] < len(item.get("parts", [])) else {}
        rec = det.get((mi, gi))
        if rec is not None:
            box = box_flags(rec["crop_box"], *medians[mi])
            box["source"] = "page_analysis"
            width, height = box["w"], box["h"]
        else:
            widths = [s["x1"] - s["x0"] for s in item["staves"]]
            box = box_flags([g["x0"], g["lines"][0], g["x1"], g["lines"][-1]], statistics.median(widths) if widths else 0.0, 0.0)
            box["source"] = "true_extent"
            width, height = box["w"], None
        src[box["source"]] += 1
        rows.append(dict(base, id=f"{page_key(mi)}#s{gi}", width=width, height=height, page=page_key(mi),
                         source=item.get("source") or item["file"], composer=item["file"].split("_")[0],
                         part=g["part"], part_name=(part.get("name") or "").replace("\r", " / ").replace("\n", " ").strip() or None,
                         system=g["system"], gt_index=gi, box=box, gt_lines=g["lines"]))
    walk_counts = Counter(f[0] for f in assign if f is not None)
    differing = []
    if analysis is not None:
        for mi in sorted(set(walk_counts) | set(analysis_counts)):
            if walk_counts.get(mi, 0) != analysis_counts.get(mi, 0):
                differing.append({"page": page_key(mi), "archived_matched": walk_counts.get(mi, 0), "reanalysis_matched": analysis_counts.get(mi, 0),
                                  "true_staves": len(meta[mi]["staves"])})
    info = {"mapping": "token walk over the pages in meta order (the dump carries no ids)", "staves": len(rows), "unmapped": src["unmapped"],
            "pages_with_staves": len(walk_counts), "box_source": dict(src), "duplicate_page_names": [f for f, c in names.items() if c > 1]}
    if analysis is not None:
        info.update({"reanalysis": analysis.get("what"), "detected_staves": sum(p["n_detected"] for p in analysis["pages"]),
                     "true_staves": sum(p["n_gt"] for p in analysis["pages"]), "reanalysis_matched_staves": sum(analysis_counts.values()),
                     "reanalysis_reproduces_archived_matching": not differing, "pages_where_matching_differs": differing})
    return rows, info


def group_rows(rows: Sequence[dict], key: str, top: Optional[int] = None) -> List[dict]:
    g: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        g[str(r.get(key))].append(r)
    out = []
    for k, rs in g.items():
        toks = sum(r["n_tokens"] for r in rs)
        errs = sum(r["n_errors"] for r in rs)
        pitch = [e for r in rs for e in r["errors"] if e["type"] == "sub" and e["cat"] == "note" and e.get("sub_kind") in ("pitch", "both")]
        dur = sum(1 for r in rs for e in r["errors"] if e["type"] == "sub" and e["cat"] == "note" and e.get("sub_kind") in ("duration", "both"))
        pop = note_population([r["gt"] for r in rs])
        out.append({key: k, "staves": len(rs), "tokens": toks, "errors": errs, "audible_errors": sum(r["n_audible_errors"] for r in rs),
                    "note_pitch_errors": len(pitch), "note_duration_errors": dur,
                    "pitch_errors_accidental_only": sum(e["pitch"]["shape"] == "accidental_only" for e in pitch),
                    "pitch_errors_second_ledger": sum(e["pitch"]["ledger2_plus"] for e in pitch),
                    "notes": pop["notes"], "notes_second_ledger": pop["at_or_beyond_second_ledger_line"],
                    "staves_exact": sum(r["n_errors"] == 0 for r in rs),
                    "errors_per_1000_tokens": round(1000.0 * errs / max(toks, 1), 2)})
    out.sort(key=lambda x: (-x["errors"], x[key]))
    return out[:top] if top else out


def page_extras(rows: Sequence[dict], info: dict) -> dict:
    total_err = sum(r["n_errors"] for r in rows)
    unusual = [r for r in rows if r["box"]["unusual"]]
    regular = [r for r in rows if not r["box"]["unusual"]]
    err_u = sum(r["n_errors"] for r in unusual)
    flags = Counter(f for r in rows for f in r["box"]["flags"])
    err_flags = Counter()
    for r in rows:
        for f in r["box"]["flags"]:
            err_flags[f] += r["n_errors"]
    pieces: Dict[str, set] = defaultdict(set)
    pages: Dict[str, set] = defaultdict(set)
    for r in rows:
        pieces[r.get("composer")].add(r.get("source"))
        pages[r.get("composer")].add(r.get("page"))
    return {
        "mapping": info,
        "pieces_by_composer": {k: len(v) for k, v in sorted(pieces.items(), key=lambda kv: str(kv[0]))},
        "pages_by_composer": {k: len(v) for k, v in sorted(pages.items(), key=lambda kv: str(kv[0]))},
        "by_page": group_rows(rows, "page"),
        "by_piece": group_rows(rows, "source"),
        "by_composer": group_rows(rows, "composer"),
        "by_clef": group_rows(rows, "clef"),
        "by_part_name": group_rows(rows, "part_name"),
        "by_system": group_rows(rows, "system"),
        "detected_box": {
            "definition": f"crop box vs the page's median over its detected staves: wide > {BOX_WIDE}x, narrow < {BOX_NARROW}x, "
                          f"tall > {BOX_TALL}x, short < {BOX_SHORT}x (height only known from the page analysis)",
            "staves_unusual": len(unusual), "share_staves_unusual": round(len(unusual) / max(len(rows), 1), 4),
            "errors_on_unusual": err_u, "share_errors_on_unusual": round(err_u / max(total_err, 1), 4),
            "errors_per_1000_tokens_unusual": round(1000.0 * err_u / max(sum(r["n_tokens"] for r in unusual), 1), 2),
            "errors_per_1000_tokens_regular": round(1000.0 * sum(r["n_errors"] for r in regular) / max(sum(r["n_tokens"] for r in regular), 1), 2),
            "staves_by_flag": flags, "errors_by_flag": err_flags,
            "ratio_w_distribution": dist([r["box"]["ratio_w"] for r in rows if r["box"].get("ratio_w") is not None]),
            "unusual_ids": [r["id"] for r in unusual][:40],
        },
    }


def row_of(cats: dict, key: str) -> dict:
    c = cats.get(key) or {"total": 0, "sub": 0, "del": 0, "ins": 0}
    return {"total": c["total"], "sub": c["sub"], "del": c["del"], "ins": c["ins"], "errors": c["sub"] + c["del"] + c["ins"]}


def check_s1_anchor(res: dict) -> dict:
    v = load_json(VERDICT)["S1"]["v7"]
    cats = res["categories"]
    checks = OrderedDict()
    for key, vkey in (("note", "note"), ("gracenote", "grace_official"), ("tie", "tie"), ("barline", "barline")):
        mine, ref = row_of(cats, key), v[vkey]
        checks[key] = {"mine": mine, "verdict": {k: ref[k] for k in ("total", "sub", "del", "ins", "errors")},
                       "ok": all(mine[k] == ref[k] for k in ("total", "sub", "del", "ins", "errors"))}
    t = res["totals"]
    for key, mine, ref in (("SER", t["SER"], v["SER"]), ("SER_final_barline_set_aside", t["SER_final_barline_set_aside"], v["SER_final_barline_set_aside"])):
        checks[key] = {"mine": mine, "verdict": ref, "ok": abs(mine - ref) < 1e-12}
    for key in ("staves_exact", "staves_audible"):
        checks[key] = {"mine": t[key], "verdict": v[key], "ok": t[key] == v[key]}
    checks["n"] = {"mine": t["staves"], "verdict": v["n"], "ok": t["staves"] == v["n"]}
    return {"source": VERDICT + " S1.v7", "ok": all(c["ok"] for c in checks.values()), "checks": checks}


def check_archive(name: str, res: dict, cfg: dict, greedy: Optional[List[tuple]] = None) -> dict:
    a = load_json(cfg["archived"])
    out = OrderedDict([("file", cfg["archived"])])
    if cfg["kind"] == "page":
        cats, ser = a["staff_categories"], a["staff_level"]["SER"]
        out["SER_ok"] = abs(ser - res["totals"]["SER"]) < 1e-12
        out["categories_ok"] = all(row_of(cats, k) == row_of(res["categories"], k) for k in set(cats) | set(res["categories"]))
        out["staff_recall"] = a.get("staff_recall")
        out["staves_audible_ok"] = a["staff_kinds"]["audible"] == res["totals"]["staves_audible"]
    elif greedy is not None:
        cats = per_category_errors([p for p, _ in greedy], [g for _, g in greedy])
        out["what"] = "the greedy dump against primus_val.json (greedy); the analysed rows are the greedy dump with v7's tie thresholds"
        out["greedy_categories_ok"] = all(row_of(cats, k) == row_of(a["categories"], k) for k in set(cats) | set(a["categories"]))
        out["greedy_SER_ok"] = abs(evaluate_sequences([p for p, _ in greedy], [g for _, g in greedy])["SER"] - a["metrics"]["SER"]) < 1e-12
        tune = load_json(os.path.join("output", "eval_v7", "tie_tuning_report.json"))
        shipped = load_json(TIE_PARAMS_V7)
        after = (tune.get("validation_after") or {}).get("tie_errors", (shipped.get("validation_tie_errors") or [None, None])[1])
        out["rescored_tie_errors"] = row_of(res["categories"], "tie")["errors"]
        out["tie_tuning_report_validation_after_tie_errors"] = after
        out["rescored_tie_ok"] = out["rescored_tie_errors"] == after
    else:
        out["SER_ok"] = abs(a["metrics"]["SER"] - res["totals"]["SER"]) < 1e-12
        out["categories_ok"] = all(row_of(a["categories"], k) == row_of(res["categories"], k) for k in set(a["categories"]) | set(res["categories"]))
        out["staves_audible_ok"] = a["staff_level"]["audible"] == res["totals"]["staves_audible"]
    out["ok"] = all(v for k, v in out.items() if k.endswith("_ok"))
    return out


LABEL_NOISE = ("grace: order only", "set-aside class", "final position")


def is_real(class_name: str) -> bool:
    return not any(k in class_name for k in LABEL_NOISE)


def pct(x: float, nd: int = 1) -> str:
    return f"{100.0 * x:.{nd}f} %"


def md_table(header: Sequence[str], rows: Sequence[Sequence]) -> List[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return out


def counter_str(c: dict, n: int = 8) -> str:
    items = sorted(c.items(), key=lambda kv: -kv[1])[:n]
    return ", ".join(f"{k} {v}" for k, v in items) if items else "-"


def write_md(path: str, results: Dict[str, dict], anchors: dict, extras: Dict[str, dict], summary: dict) -> None:
    L: List[str] = []
    L.append("# D32 - error analysis of reader v7: every remaining error, classified (generated by scripts/error_analysis_v7.py)")
    L.append("")
    L.append("A measurement iteration: nothing trained or inferred; every number comes from the archived dumps (`output/eval_v7/*_preds.json`, "
             "`output/eval_v7/*_staves.json`, `output/postproc/v7_primus_val_ties.json`) aligned with the evaluator's own alignment "
             "(`omr.eval.metrics.align`, as `per_category_errors` uses it), the ORDER-FREE grace row of `scripts/grace_run_order.py` and the tie "
             "contexts of `scripts/tie_label_audit.py`.  The JSON next to this file holds every table in full.")
    L.append("")
    L.append("## 0. Sanity anchor (reproduced before anything else)")
    L.append("")
    a = anchors["s1_test"]
    rows = []
    for k, c in a["checks"].items():
        mine, ref = c["mine"], c["verdict"]
        if isinstance(mine, dict):
            rows.append([k, f"{mine['errors']} = {mine['sub']} sub / {mine['del']} del / {mine['ins']} ins of {mine['total']}",
                         f"{ref['errors']} = {ref['sub']} / {ref['del']} / {ref['ins']} of {ref['total']}", "yes" if c["ok"] else "NO"])
        else:
            rows.append([k, mine, ref, "yes" if c["ok"] else "NO"])
    L += md_table(["S1 test row", "this script", "verdict.json S1.v7", "equal"], rows)
    L.append("")
    L.append(f"Verdict block reproduced exactly: **{'yes' if a['ok'] else 'NO'}**.  Archived metrics files of the other benchmarks: " +
             "; ".join(f"{n}: {'consistent' if anchors[n]['ok'] else 'DIFFERS'}" for n in results if n != "s1_test") + ".")
    pv = results["s1_test"].get("position_check")
    if pv:
        L.append(f"Staff-position formula (pitch + clef in force) against the agnostic labels of the S1 test staves: {pv['notes_matching']:,} of "
                 f"{pv['notes_checked']:,} notes agree ({pv['mismatches']} mismatches, {pv['staves_checked']:,} staves checked).")
    L.append("")
    L.append("**How the classes are defined.** Every error is one cell of the evaluator's alignment: a substitution (a truth token aligned to a different "
             "predicted token), a deletion (a truth token with no partner) or an insertion (a predicted token with no partner), charged to the truth token's "
             "class (insertions: the predicted token's), exactly as `per_category_errors` charges them.  *note substitution: pitch only* - a main note "
             "aligned to a main note of the same duration and another pitch; *duration only* - same pitch, other duration; *pitch+duration* - both differ; "
             "*note read as X* - a main note aligned to a token of another class.  Pitch errors carry the signed diatonic and semitone distance, whether an "
             "accidental is involved and how (dropped / added / changed), the clef in force, the TRUE note's staff position (inside the five lines, the space "
             "just outside, first or second ledger line, beyond), whether the predicted pitch is exactly one or two ledger lines off (a third or a fifth, with the "
             "true or predicted note outside the staff: *ledger-line miscount*), and whether the true spelling is one of E#, B#, Cb, Fb or a double accidental "
             "(*rare spelling*).  Duration errors carry the true -> predicted pair and whether a dot, a fermata, one flag / beam level or more than one "
             "separates them.  *grace: order only* is the official grace error minus the order-free one (every run of >= 2 grace notes sorted by pitch in "
             "prediction and truth before aligning, `grace_run_order.py score`); the *residual* grace rows are the order-free sub / del / ins.  Tie errors carry "
             "the context of the two notes they would join (adjacent or across one barline, same or different pitch); the *set-aside class* is a tie between "
             "two same-pitch notes across exactly one barline (`tie_label_audit.py`).  Barline errors are split by position (the staff's final token or "
             "internal).  Deletions and insertions carry where they sit (first / last token, after or before a barline, inside a run of equal durations).  "
             "The pitch and duration breakdowns count note -> note substitutions only; a main note read as a grace note is the class change *note read as "
             "gracenote*.  For S1 and S2 the agnostic labels, which hold the drawn glyphs, say for every pitch error involving an accidental whether that "
             "accidental was DRAWN before the note or is the key signature's with no glyph on the page (*accidental mechanism*): a reader that misses a drawn "
             "sharp and a reader that fails to apply the key signature in force need different data.")
    L.append("")
    sec = 1
    for name, res in results.items():
        cfg = BENCH[name]
        t = res["totals"]
        L.append(f"## {sec}. {name} - {cfg['label']}")
        sec += 1
        L.append("")
        L.append(f"{t['staves']:,} staves, {t['tokens']:,} truth tokens, **{t['errors']:,} errors** (SER {pct(t['SER'], 3)}; final barline set aside "
                 f"{pct(t['SER_final_barline_set_aside'], 3)}), of which **{t['audible_errors']:,} audible** (pitch / rhythm kinds of the evaluator); "
                 f"staves exact {t['staves_exact']:,}, audibly wrong {t['staves_audible']:,}.")
        L.append("")
        L.append("Ranked error classes (share of all errors; 'audible' = errors the evaluator counts as pitch or rhythm):")
        L.append("")
        L += md_table(["#", "class", "count", "share", "audible"],
                      [[i + 1, r["class"], r["count"], pct(r["share_of_all_errors"]), r.get("audible_count", "")] for i, r in enumerate(res["ranked_classes"][:16])])
        L.append("")
        n = res["notes"]
        pe, de = n["pitch_errors"], n["duration_errors"]
        L.append(f"**Notes.** substitutions {n['substitutions']['total']}: pitch only {n['substitutions']['pitch_only']}, duration only "
                 f"{n['substitutions']['duration_only']}, both {n['substitutions']['pitch_and_duration']}, class change {counter_str(n['substitutions']['class_change'])}; "
                 f"deletions {n['deletions']['n']} (position: {counter_str(n['deletions']['position'])}), insertions {n['insertions']['n']} "
                 f"(position: {counter_str(n['insertions']['position'])}).")
        L.append(f"- pitch errors {pe['n']}: shape {counter_str(pe['shape'])}; diatonic distance {counter_str(pe['diatonic_distance_signed'], 9)}; "
                 f"accidental involved {pe['accidental_involved']} (true {pe['accidental_true']}, predicted {pe['accidental_pred']}); "
                 f"by clef {counter_str(pe['by_clef'])}; true position {counter_str(pe['true_position_band'])}; "
                 f"true note outside the staff {pe['true_outside_staff']}, of which a ledger-line miscount (a third or a fifth off) {pe['ledger_miscount']} "
                 f"({pct(pe['ledger_miscount_share_of_outside'])} of the outside ones); top pairs {', '.join(f'{k} {v}' for k, v in pe['top_pairs'][:6])}.")
        pop, ws = pe["population"], pe["wrong_share_of_population"]
        L.append(f"- accidental change in the pitch errors: {counter_str(pe['accidental_change'])}; true note with a rare spelling (E#, B#, Cb, Fb, double accidental) "
                 f"{pe['rare_spelling_true']}; true note at or beyond the second ledger line {pe['true_at_or_beyond_second_ledger_line']}, of which a third off "
                 f"{pe['true_at_or_beyond_second_ledger_line_third_off']}.  Population of true main notes: {pop['notes']:,}; with an accidental {pop['with_accidental']:,} "
                 f"({pct(ws['with_accidental'], 2)} read at the wrong pitch), rare spelling {pop['rare_spelling']} ({pct(ws['rare_spelling'])} wrong), outside the staff "
                 f"{pop['outside_staff']:,} ({pct(ws['outside_staff'], 2)} wrong), at or beyond the second ledger line {pop['at_or_beyond_second_ledger_line']:,} "
                 f"({pct(ws['at_or_beyond_second_ledger_line'], 2)} wrong), all notes {pct(ws['all_notes'], 2)} wrong.")
        am = pe.get("accidental_mechanism")
        if am:
            ta, dr, pop_m, ws_m = am["true_accidental_by_mechanism"], am["dropped_by_mechanism"], am["population_by_mechanism"], am["wrong_share_by_mechanism"]
            ad = am["added_by_glyph"]
            L.append(f"- what the page showed (agnostic labels, {am['staves_with_agnostic']:,} of {am['staves']:,} staves): of the {sum(ta.values())} pitch errors whose true note "
                     f"carries an accidental, a glyph was DRAWN before the note in {ta.get('drawn', 0)} and the alteration is the key signature's with no glyph in "
                     f"{ta.get('key_signature', 0)}" + (f", carried from earlier in the bar in {ta['carried_in_bar']}" if ta.get("carried_in_bar") else "") +
                     f"; of the DROPPED accidentals: key signature {dr.get('key_signature', 0)} (by key {counter_str(am['dropped_key_signature_by_key'], 6)}), drawn glyph "
                     f"{dr.get('drawn', 0)}; accidentals ADDED where the page draws a natural {ad.get('natural_drawn', 0)}, with no glyph {ad.get('no_glyph', 0)}.  Population: "
                     f"{pop_m.get('key_signature', 0):,} notes take their accidental from the key signature ({pct(ws_m.get('key_signature', 0), 2)} read at the wrong pitch), "
                     f"{pop_m.get('drawn', 0):,} carry a drawn glyph ({pct(ws_m.get('drawn', 0), 2)} wrong); rare spellings in the population: {counter_str(am['population_rare_spelling_by_mechanism'])}, "
                     f"among the errors: {counter_str(am['rare_spelling_errors_by_mechanism'])}.")
        L.append(f"- duration errors {de['n']}: {counter_str(de['subkind'])}; direction {counter_str(de['direction'])}; "
                 f"top pairs {', '.join(f'{k} {v}' for k, v in de['top_pairs'][:8])}.")
        g = res["grace"]
        sc = g["score"]
        gp = lambda r: f"{r['error_pct']} %" if r["total"] else "no true grace notes"
        L.append(f"**Grace notes.** official {sc['official']['errors']} of {sc['official']['total']} ({gp(sc['official'])}: sub {sc['official']['sub']} / "
                 f"del {sc['official']['del']} / ins {sc['official']['ins']}), order-free {sc['order_free']['errors']} ({gp(sc['order_free'])}: sub "
                 f"{sc['order_free']['sub']} / del {sc['order_free']['del']} / ins {sc['order_free']['ins']}); order only {g['order_only']}; "
                 f"official substitutions by kind {counter_str(g['official_sub_kind'])}; singles vs runs {counter_str(g['official_in_run'])}; "
                 f"official pitch shape {counter_str(g['official_pitch_shape'])}.")
        ti = res["ties"]
        L.append(f"**Ties.** {ti['errors']} errors: {counter_str(ti['by_type_and_context'], 12)}; set-aside class (same pitch across one barline) "
                 f"{counter_str(ti['set_aside_class'])}; set-aside row {ti['set_aside_row']['errors']} of {ti['set_aside_row']['total']}.")
        b = res["barlines"]
        L.append(f"**Barlines.** {b['errors']} errors: {counter_str(b['by_type_and_where'])}; doubled {counter_str(b['doubled_barline'])}; after a multirest "
                 f"{counter_str(b['after_multirest'])}; next to a special barline {counter_str(b['next_to_special_barline'])}; neighbours "
                 f"{', '.join(f'{k} {v}' for k, v in b['neighbour_classes'][:6])}.")
        L.append(f"**Rests / multirests / clefs / keys / time signatures.** rests {res['rests']['errors']} ({counter_str(res['rests']['by_type'])}; "
                 f"{', '.join(f'{k} {v}' for k, v in res['rests']['substitution_pairs'][:4])}); multirests {res['multirests']['errors']} "
                 f"({', '.join(f'{k} {v}' for k, v in res['multirests']['substitution_pairs'][:5])}); clefs {res['clefs']['errors']} "
                 f"({', '.join(f'{k} {v}' for k, v in res['clefs']['substitution_pairs'][:4])}); keys {res['keySignatures']['errors']} "
                 f"({', '.join(f'{k} {v}' for k, v in res['keySignatures']['substitution_pairs'][:4])}); time signatures {res['timeSignatures']['errors']} "
                 f"({', '.join(f'{k} {v}' for k, v in res['timeSignatures']['substitution_pairs'][:4])}).")
        s = res["staff_level"]
        L.append(f"**Staff level.** errors per staff: 1 error {s['errors_per_staff']['1']:,} staves, 2 errors {s['errors_per_staff']['2']:,}, 3+ "
                 f"{s['errors_per_staff']['3+']:,} (exact {s['errors_per_staff']['0']:,}); audibly wrong staves with exactly one error "
                 f"{s['audible_staves_with_one_error']} (with exactly one audible error {s['audible_staves_with_one_audible_error']}); the {s['audible']} audibly wrong staves by the single class that "
                 f"explains them (dominant): {counter_str(s['audible_staves_single_class_dominant'])}; staves whose audible errors are all of one class: "
                 f"{counter_str(s['audible_staves_single_class_pure'])}.")
        sz = s["size"]
        L.append(f"- length / width: exact staves median {sz['exact'].get('tokens_median')} tokens / {sz['exact'].get('width_px_median')} px, wrong staves "
                 f"{sz['wrong'].get('tokens_median')} tokens / {sz['wrong'].get('width_px_median')} px, audibly wrong {sz['audibly_wrong'].get('tokens_median')} tokens / "
                 f"{sz['audibly_wrong'].get('width_px_median')} px; by width: " +
                 "; ".join(f"{w['width_px']} px: {w['staves']} staves, wrong {pct(w['wrong_share'])}, {w['errors_per_1000_tokens']} err/1000 tok" for w in s["by_width"]) + ".")
        L.append("- the 20 staves with the most errors: " + ", ".join(f"{x['id']} ({x['errors']})" for x in s["top20"]) + ".")
        if "confidence" in res:
            c = res["confidence"]
            L.append(f"**Confidences (greedy tokens, rescored sequence).** wrong tokens (substituted or inserted, n={c['wrong_tokens']['n']}): median "
                     f"{c['wrong_tokens']['median']}, below 0.9 {pct(c['wrong_tokens']['share_below_0.9'])}, below 0.6 {pct(c['wrong_tokens']['share_below_0.6'])}; "
                     f"tokens around a wrong token (n={c['tokens_around_wrong']['n']}): median {c['tokens_around_wrong']['median']}, below 0.9 "
                     f"{pct(c['tokens_around_wrong']['share_below_0.9'])}; correct tokens: median {c['correct_tokens']['median']}, below 0.9 "
                     f"{pct(c['correct_tokens']['share_below_0.9'])}; the wrong token is its staff's least confident token in {c['wrong_token_is_staff_minimum']} of "
                     f"{c['wrong_tokens_with_confidence']} cases ({pct(c['share_wrong_is_staff_minimum'])}), among the two least confident in "
                     f"{c['wrong_token_in_staff_two_lowest']}; {c['audibly_wrong_staves_with_min_conf_below_0.9']} of {c['audibly_wrong_staves']} audibly wrong staves have a token below 0.9.")
            L.append("- by class: " + "; ".join(f"{k}: n {v['n']}, median {v['median']}, <0.9 {pct(v['share_below_0.9'])}" for k, v in list(c["by_class"].items())[:8]) + ".")
        if name in extras:
            x = extras[name]
            bx = x["detected_box"]
            mp = x["mapping"]
            L.append(f"**Pages.** mapping: {mp['mapping']}; {mp['staves']} staves ({mp['unmapped']} unmapped); detected boxes from {mp.get('box_source')}; the classical "
                     f"re-analysis matched {mp.get('reanalysis_matched_staves', '?')} of {mp.get('true_staves', '?')} true staves ({mp.get('detected_staves', '?')} detected) and "
                     f"reproduces the archived matching: {mp.get('reanalysis_reproduces_archived_matching', 'n/a')}"
                     + (f" (differs on {', '.join(f'{p['page']}: archived {p['archived_matched']} vs {p['reanalysis_matched']} of {p['true_staves']}' for p in mp.get('pages_where_matching_differs', []))})" if mp.get("pages_where_matching_differs") else "")
                     + (f"; duplicate page names in the meta: {mp['duplicate_page_names']}" if mp.get("duplicate_page_names") else "") + ".")
            L.append("- by clef: " + "; ".join(f"{r['clef']}: {r['staves']} staves, {r['errors']} errors ({r['errors_per_1000_tokens']} /1000 tok; pitch {r['note_pitch_errors']}, duration {r['note_duration_errors']})" for r in x["by_clef"]) + ".")
            L.append("- by composer: " + "; ".join(f"{r['composer']}: {r['staves']} staves, {r['errors']} errors ({r['errors_per_1000_tokens']} /1000 tok)" for r in x["by_composer"]) + ".")
            L.append("- by part: " + "; ".join(f"{r['part_name']}: {r['errors']} errors ({r['errors_per_1000_tokens']} /1000 tok)" for r in x["by_part_name"][:8]) + ".")
            L.append("- the 10 pages with the most errors: " + ", ".join(f"{r['page']} ({r['errors']}, {r['errors_per_1000_tokens']} /1000 tok)" for r in x["by_page"][:10]) + ".")
            L.append("- the 10 pieces with the most errors: " + ", ".join(f"{r['source']} ({r['errors']})" for r in x["by_piece"][:10]) + ".")
            L.append(f"- detected crop box unusual ({bx['definition']}): {bx['staves_unusual']} staves ({pct(bx['share_staves_unusual'])}) carry {bx['errors_on_unusual']} errors "
                     f"({pct(bx['share_errors_on_unusual'])} of the errors): {bx['errors_per_1000_tokens_unusual']} vs {bx['errors_per_1000_tokens_regular']} errors per 1000 tokens "
                     f"on regular boxes; by flag staves {counter_str(bx['staves_by_flag'])}, errors {counter_str(bx['errors_by_flag'])}.")
        L.append("")
    L.append(f"## {sec}. The three largest real error classes across S1 / S2 / P2, and the next data iteration (v8) for each")
    L.append("")
    bw_ = results["s1_test"]["barlines"]["by_type_and_where"]
    res_fb = bw_.get("ins/final", 0) + bw_.get("del/final", 0) + bw_.get("sub/final", 0)
    fb_note = "report 2 s4: the labels are inconsistent about the closing barline"
    fb_path = os.path.join("output", "final_barline", "test.json")
    if os.path.exists(fb_path):
        last = load_json(fb_path)["versions"][-1]
        f = last["final_barline_disagreements"]
        fb_note = (f"mostly, not wholly, the label's: output/final_barline/test.json classed {f['label_noise']} of the {sum(f.values())} final-barline disagreements of "
                   f"{last['version']} as label noise and {f['reading_error']} as reading errors; v7's {res_fb} final-position errors are not re-classified here and the "
                   f"class is inaudible either way, so it is set aside as one block")
    L.append("'Real' excludes the classes the record already attributes to the labels rather than the reader: grace tokens whose only fault is the label "
             "order against the drawing (D29 / D30), tie insertions of the set-aside class (D28: 40 of 40 audited are arcs the labels omit) and barline "
             f"errors at the final position ({fb_note}).  'Remaining audible errors' are the "
             "errors the evaluator counts as pitch or rhythm, with the grace order-only tokens taken out.")
    L.append("")
    L += md_table(["benchmark", "largest real class", "count", "share of all errors", "share of remaining audible errors", "real audible errors remaining"],
                  [[r["benchmark"], r["class"], r["count"], pct(r["share_of_all_errors"]), pct(r["share_of_remaining_audible"]), r["remaining_audible"]]
                   for r in summary["largest_real_classes"]])
    L.append("")
    L.append(f"The same class, a main note read at the wrong pitch with the right duration, is the largest real class on all three benchmarks, but its "
             f"make-up differs (accidentals on S1, accidentals and one-step slips on S2's photos, second-ledger-line thirds on P2), so the three candidates below "
             f"are three different data changes.  The five largest real AUDIBLE classes when the three benchmarks are pooled ({summary['pooled_remaining_audible']:,} "
             f"remaining audible errors in all; the inaudible real classes - tie deletion, tie insertion: other, time-signature substitution - are in summary.json): " +
             "; ".join(f"{r['class']} {r['count']} = {pct(r['share_of_pooled_remaining_audible'])} ({', '.join(f'{b} {c}' for b, c in r['by_benchmark'].items())})"
                       for r in [q for q in summary["pooled_real_classes"] if q["audible_count"]][:5]) + ".")
    L.append("")
    for rec in summary["recommendations"]:
        L.append(f"### v8 candidate for {rec['benchmark']}: {rec['class']} ({rec['count']} errors, {pct(rec['share_of_remaining_audible'])} of the remaining audible errors)")
        L.append("")
        L.append(f"**What the class is.** {rec['definition']}")
        L.append("")
        L.append(f"**Data change.** {rec['data_change']}")
        L.append("")
        L.append(f"**Pre-declared measurement (rule 8, in the style of scripts/d30_verdict.py).** {rec['measurement']}")
        L.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def build_summary(results: Dict[str, dict], anchors: dict, extras: Dict[str, dict]) -> dict:
    per = OrderedDict()
    for name, res in results.items():
        t = res["totals"]
        order_only = res["grace"]["order_only"]
        remaining_aud = t["audible_errors"] - order_only
        per[name] = {"label": BENCH[name]["label"], "staves": t["staves"], "tokens": t["tokens"], "errors": t["errors"], "SER_pct": t["SER_pct"],
                     "audible_errors": t["audible_errors"], "grace_order_only": order_only, "remaining_audible_errors": remaining_aud,
                     "staves_exact": t["staves_exact"], "staves_audible": t["staves_audible"],
                     "ranked_classes": res["ranked_classes"], "top20_ids": [x["id"] for x in res["staff_level"]["top20"]],
                     "audible_staves_dominant_class": res["staff_level"]["audible_staves_single_class_dominant"],
                     "errors_per_staff": res["staff_level"]["errors_per_staff"]}
    largest = []
    for name in ("s1_test", "s2_camera", "p2_pages"):
        res = results[name]
        remaining = per[name]["remaining_audible_errors"]
        real = [r for r in res["ranked_classes"] if is_real(r["class"])]
        top = real[0]
        largest.append({"benchmark": name, "class": top["class"], "count": top["count"], "share_of_all_errors": top["share_of_all_errors"],
                        "audible_count": top.get("audible_count", 0), "remaining_audible": remaining,
                        "share_of_remaining_audible": round(top.get("audible_count", 0) / max(remaining, 1), 4),
                        "next_real_classes": [{"class": r["class"], "count": r["count"]} for r in real[1:4]]})
    pooled: Dict[str, dict] = {}
    for name in ("s1_test", "s2_camera", "p2_pages"):
        for r in results[name]["ranked_classes"]:
            if is_real(r["class"]):
                d = pooled.setdefault(r["class"], {"class": r["class"], "count": 0, "by_benchmark": OrderedDict()})
                d["count"] += r["count"]
                d["by_benchmark"][name] = r["count"]
    pooled_rows = sorted(pooled.values(), key=lambda d: -d["count"])
    pooled_remaining = sum(per[n]["remaining_audible_errors"] for n in ("s1_test", "s2_camera", "p2_pages"))
    for d in pooled_rows:
        aud = sum(r.get("audible_count", 0) for n in ("s1_test", "s2_camera", "p2_pages") for r in results[n]["ranked_classes"] if r["class"] == d["class"])
        d["audible_count"] = aud
        d["share_of_pooled_remaining_audible"] = round(aud / max(pooled_remaining, 1), 4)
    return {"record": RECORD, "generated_by": "scripts/error_analysis_v7.py", "anchors": anchors, "per_benchmark": per,
            "largest_real_classes": largest, "pooled_remaining_audible": pooled_remaining, "pooled_real_classes": pooled_rows[:12],
            "recommendations": recommendations(results, largest, extras)}


def recommendations(results: Dict[str, dict], largest: List[dict], extras: Dict[str, dict]) -> List[dict]:
    out = []
    for top in largest:
        name = top["benchmark"]
        rec = {"benchmark": name, "class": top["class"], "count": top["count"], "share_of_remaining_audible": top["share_of_remaining_audible"]}
        rec.update(RECOMMENDATION_TEXT[name](results[name], top, extras.get(name), results))
        out.append(rec)
    return out


def _guards() -> str:
    return ("Guards, every one read once on the held-out sets and all required: S1 SER with the final barline set aside rises by at most 0.005 points and "
            "S1 staves with an audible error by at most 5 (D30 clause c); the S1 ORDER-FREE grace row rises by at most 3 tokens (33 -> at most 36 of 2,478) "
            "and the official grace row by at most 5 % relative; S3 / S4 grace substitutions rise by at most 4 / 3 (D30 clause d); P1 and P2 clean staff-level SER "
            "within +0.2 points unless named as the target; E1 keeps 48 of 48 parts on time and its onset F1 is at least the base's - 0.01.  Every choice "
            "(epochs, mix, tie thresholds) on PRIMUS validation only; the rule is committed before the run.")


def _pairs(pairs: Sequence[Sequence], n: int) -> str:
    return ", ".join(f"{k} {v}" for k, v in pairs[:n])


def _mechanism(pe: dict) -> dict:
    am = pe.get("accidental_mechanism") or {}
    dm, pm, wm = am.get("dropped_by_mechanism", {}), am.get("population_by_mechanism", {}), am.get("wrong_share_by_mechanism", {})
    return {"ok": bool(am), "d_key": dm.get("key_signature", 0), "d_drawn": dm.get("drawn", 0), "p_key": pm.get("key_signature", 0), "p_drawn": pm.get("drawn", 0),
            "w_key": wm.get("key_signature", 0.0), "w_drawn": wm.get("drawn", 0.0), "keys": am.get("dropped_key_signature_by_key", {}),
            "rare_pop": am.get("population_rare_spelling_by_mechanism", {}), "rare_err": am.get("rare_spelling_errors_by_mechanism", {}),
            "added": am.get("added_by_glyph", {})}


def _rec_s1(res: dict, top: dict, _x, _all) -> dict:
    pe, de = res["notes"]["pitch_errors"], res["notes"]["duration_errors"]
    ch, pop, ws, sh = pe["accidental_change"], pe["population"], pe["wrong_share_of_population"], pe["shape"]
    dropped, added = ch.get("dropped", 0), ch.get("added", 0)
    m = _mechanism(pe)
    mech_txt = (f"  The agnostic labels say what the page showed at those notes: of the {dropped} dropped accidentals, {m['d_key']} were NOT drawn - the alteration "
                f"is the key signature's (keys {counter_str(m['keys'], 5)}) and the reader failed to apply it - and {m['d_drawn']} were drawn glyphs it missed; of S1's "
                f"{pop['with_accidental']:,} accidental-carrying notes, {m['p_key']:,} take theirs from the key signature ({pct(m['w_key'], 2)} read at the wrong pitch) and "
                f"{m['p_drawn']:,} carry a drawn glyph ({pct(m['w_drawn'], 2)} wrong, {m['w_drawn'] / max(ws['all_notes'], 1e-9):.0f} times the all-note rate); of the "
                f"{pop['rare_spelling']} rare spellings {m['rare_pop'].get('drawn', 0)} are drawn glyphs and {m['rare_pop'].get('key_signature', 0)} key-signature notes "
                f"(F#M, C#M, GbM, CbM), wrong in {m['rare_err'].get('drawn', 0)} and {m['rare_err'].get('key_signature', 0)}; of the {added} ADDED accidentals "
                f"{m['added'].get('natural_drawn', 0)} {'stands' if m['added'].get('natural_drawn', 0) == 1 else 'stand'} where the page draws a natural.  Two mechanisms, then, and the larger one is the key signature, not a glyph.") if m["ok"] else ""
    return {
        "definition": (f"a main note read at the wrong pitch with the right duration: {top['count']} of S1's {res['totals']['errors']:,} errors "
                       f"({pe['n']} pitch errors in all once the {res['notes']['substitutions']['pitch_and_duration']} pitch+duration ones are added).  The predicted "
                       f"pitch differs from the true one only by its ACCIDENTAL in {sh.get('accidental_only', 0)} of the {pe['n']}; over all {pe['n']} the reader drops "
                       f"the true accidental in {dropped}, adds one in {added}, changes it in {ch.get('changed', 0)}; and the true note carries one of the rare spellings E#, B#, Cb, Fb or a "
                       f"double accidental in {pe['rare_spelling_true']}: those spellings are {pop['rare_spelling']} of S1's {pop['notes']:,} notes "
                       f"({pct(pop['rare_spelling'] / max(pop['notes'], 1), 2)}) and {pct(ws['rare_spelling'])} of them are read wrong, against "
                       f"{pct(ws['all_notes'], 2)} of all notes.  The rest: a third off {sh.get('third', 0)} (ledger-line miscounts {pe['ledger_miscount']}; the true note "
                       f"outside the staff in {pe['true_outside_staff']}, {pct(ws['outside_staff'], 2)} of such notes wrong), one step {sh.get('one_step', 0)}, other "
                       f"{sh.get('other', 0)}; by clef {counter_str(pe['by_clef'], 4)}; top pairs {_pairs(pe['top_pairs'], 6)}.{mech_txt}  The complementary duration-only class "
                       f"({res['notes']['substitutions']['duration_only']}) is {counter_str(de['subkind'], 3)} - {_pairs(de['top_pairs'], 4)}."),
        "data_change": (f"synthetic incipits from the S3 / S4 generator (omr/data/synth.py random_piece, data/synth_incipits_v4's recipe, PRIMUS staff scale) changed "
                        f"where the two mechanisms are.  (i) Key signatures: the generator draws `fifths` from a list that stops at 5 sharps / flats, so F#M, C#M, GbM and "
                        f"CbM - the keys in which E#, B#, Cb and Fb are key-signature notes - never occur in S3 / S4; extend the draw to 6 and 7 and re-weight it so that "
                        f"half the staves carry 3 or more (the random walk already lands on the altered degrees, so most notes of such a staff need the key signature "
                        f"applied, the mechanism behind {m['d_key']} of the {dropped} dropped accidentals).  (ii) Drawn glyphs: raise `p_accidental` from 0.12 to 0.25 and "
                        f"lift the generator's rule that never draws a sharp on E or B or a flat on F or C, adding double sharps / flats, so that E#, B#, Cb, Fb and doubles "
                        f"make 10 % of the drawn glyphs (PRIMUS: {m['rare_pop'].get('drawn', 0)} of {m['p_drawn']:,} drawn glyphs - {pct(m['p_drawn'] / max(pop['notes'], 1))} of its notes carry a glyph, "
                        f"{pct(pop['with_accidental'] / max(pop['notes'], 1))} an alteration in the semantic label), one third of the glyph-carrying notes on or beyond the "
                        f"first ledger line; 20,000 staves mixed into v7's training mix at the v5 chain's extra_frac; fine-tune from v7 for two epochs at 1e-4 (the D30 recipe)."),
        "measurement": (f"adopt v8 only if, on S1 test (output/eval_v8/primus_test_preds.json scored by this script with v8's validation-tuned tie thresholds), the class "
                        f"'note substitution: pitch only' (ranked_classes in s1_test.json) falls by at least 20 % relative ({top['count']} -> at most {int(0.8 * top['count'])}) AND its "
                        f"accidental-dropped subclass (notes.pitch_errors.accidental_change.dropped) by at least 30 % ({dropped} -> at most {int(0.7 * dropped)}), the fall "
                        f"reported split by mechanism (notes.pitch_errors.accidental_mechanism.dropped_by_mechanism: key signature {m['d_key']}, drawn glyph {m['d_drawn']}) so the "
                        f"record says which mechanism moved; the accidental-ADDED subclass may rise by at most {max(3, added // 2)} (the over-correction risk) and S2's "
                        f"pitch-only class by at most 5 %.  " + _guards()),
    }


def _rec_s2(res: dict, top: dict, _x, _all) -> dict:
    pe, de = res["notes"]["pitch_errors"], res["notes"]["duration_errors"]
    ch, ws, sh = pe["accidental_change"], pe["wrong_share_of_population"], pe["shape"]
    dur_only = res["notes"]["substitutions"]["duration_only"]
    m = _mechanism(pe)
    mech_txt = (f"  The agnostic labels (the S1 labels, same staves) say what the page showed: of the {ch.get('dropped', 0)} dropped accidentals, {m['d_key']} are "
                f"key-signature notes with no glyph on the page (keys {counter_str(m['keys'], 6)} - the common keys, so under a camera the reader loses the key signature "
                f"itself, not a rare glyph) and {m['d_drawn']} drawn glyphs it missed; key-signature notes are read wrong at {pct(m['w_key'], 2)}, glyph-carrying ones at "
                f"{pct(m['w_drawn'], 2)}.") if m["ok"] else ""
    aud = res["totals"]["staves_audible"]
    bw = res["staff_level"]["by_width"]
    width_note = (f"the error rate rises with staff width ({bw[0]['errors_per_1000_tokens']} errors per 1,000 tokens under {bw[0]['width_px'].split('-')[1]} px, "
                  f"{bw[-1]['errors_per_1000_tokens']} above 2,000 px)") if len(bw) >= 2 else ""
    return {
        "definition": (f"a photographed main note read at the wrong pitch with the right duration: {top['count']} on S2 (the S1 staves under one camera; S1 has "
                       f"{_all['s1_test']['notes']['substitutions']['pitch_only']}).  Of the {pe['n']} pitch errors, accidental-only confusions {sh.get('accidental_only', 0)} "
                       f"(over all {pe['n']}: the true accidental dropped in {ch.get('dropped', 0)}, one added in {ch.get('added', 0)}, changed in {ch.get('changed', 0)}), "
                       f"one step {sh.get('one_step', 0)}, a third {sh.get('third', 0)}, other "
                       f"{sh.get('other', 0)}; the true note outside the staff in {pe['true_outside_staff']} ({pct(ws['outside_staff'], 2)} of such notes wrong against "
                       f"{pct(ws['all_notes'], 2)} of all); ledger-line miscounts {pe['ledger_miscount']}; by clef {counter_str(pe['by_clef'], 4)}; top pairs "
                       f"{_pairs(pe['top_pairs'], 6)}.{mech_txt}  Beside it the duration-only class ({dur_only}): {counter_str(de['subkind'], 3)} - {_pairs(de['top_pairs'], 5)}; "
                       f"{width_note}."),
        "data_change": ("photo degradation on the page crops and the synthetic incipits: the evaluator's seeded PhotoAugment (omr.data.augment - blur, uneven lighting, "
                        "noise, JPEG, tilt and perspective at strengths 0.6-0.9) rendered ONCE per staff into copies of data/page_crops_v5 and data/synth_incipits_v4 "
                        "(about 8,000 staves) so the training mix holds photographed key signatures, beams, flags, accidentals and ledger lines at page scale beside "
                        "Camera-PrIMuS's single camera; the incipit copies take the key-signature and drawn-glyph re-weighting of the S1 candidate; fine-tune from v7 "
                        "for two epochs."),
        "measurement": (f"adopt v8 only if, on S2 (output/eval_v8/camera_test_preds.json scored by this script), the pitch-only class falls by at least 20 % relative "
                        f"({top['count']} -> at most {int(0.8 * top['count'])}) AND S2 staves with an audible error fall by at least 50 ({aud} -> at most {aud - 50}), the "
                        f"pitch-only fall reported split by accidental mechanism (key signature {m['d_key']}, drawn glyph {m['d_drawn']} dropped today); the "
                        f"S2 duration-only class ({dur_only}) must not rise, and the P2 photo row (corpus_photo, seed 0) by at most 0.2 points.  " + _guards()),
    }


def _rec_p2(res: dict, top: dict, x: Optional[dict], _all) -> dict:
    pe, de = res["notes"]["pitch_errors"], res["notes"]["duration_errors"]
    ch, pop, ws, sh = pe["accidental_change"], pe["population"], pe["wrong_share_of_population"], pe["shape"]
    l2, l2_third = pe["true_at_or_beyond_second_ledger_line"], pe["true_at_or_beyond_second_ledger_line_third_off"]
    s1pop = _all["s1_test"]["notes"]["pitch_errors"]["population"]
    clef = {r["clef"]: r for r in (x or {}).get("by_clef", [])}
    bx = (x or {}).get("detected_box", {})
    by_clef = "; ".join(f"{k}: {v['errors']} errors in {v['staves']} staves ({v['errors_per_1000_tokens']} per 1,000 tokens; pitch {v['note_pitch_errors']})" for k, v in clef.items())
    parts = {r["part_name"]: r for r in (x or {}).get("by_part_name", [])}
    tenor = parts.get("Tenor", {})
    piece_top = max((x or {}).get("by_piece", []), key=lambda r: r.get("pitch_errors_second_ledger", 0), default={})
    where = (f"  Where they sit: {tenor.get('pitch_errors_second_ledger', 0)} of the {l2} on Tenor staves - the chorale tenor is engraved in the bass clef and its "
             f"range lies above the staff ({tenor.get('notes_second_ledger', 0)} of P2's {pop['at_or_beyond_second_ledger_line']} second-ledger-line notes are the "
             f"tenor's) - and {piece_top.get('pitch_errors_second_ledger', 0)} on {piece_top.get('source')} (keyboard writing on two pages).")
    ser = 100 * res["totals"]["SER"]
    return {
        "definition": (f"a main note on a real engraved page read at the wrong pitch with the right duration: {top['count']} on P2 ({pe['n']} pitch errors in all).  "
                       f"The true note sits at or beyond the SECOND ledger line in {l2} of the {pe['n']}, and {l2_third} of those are exactly a third off - one ledger line "
                       f"miscounted (top pairs {_pairs(pe['top_pairs'], 6)}; a third is {sh.get('third', 0)} of all P2 pitch errors).  Such notes are "
                       f"{pop['at_or_beyond_second_ledger_line']} of P2's {pop['notes']:,} notes ({pct(pop['at_or_beyond_second_ledger_line'] / max(pop['notes'], 1))}, against "
                       f"{pct(s1pop['at_or_beyond_second_ledger_line'] / max(s1pop['notes'], 1))} on PRIMUS) and {pct(ws['at_or_beyond_second_ledger_line'])} of them are read "
                       f"wrong, against {pct(ws['all_notes'])} of all P2 notes.{where}  Accidental-only confusions {sh.get('accidental_only', 0)} (over all {pe['n']}: "
                       f"the true accidental dropped in {ch.get('dropped', 0)}, one added in {ch.get('added', 0)}).  By staff clef: {by_clef}.  Staves whose detected "
                       f"crop box is unusual ({bx.get('definition')}) carry "
                       f"{bx.get('errors_on_unusual')} of the errors ({pct(bx.get('share_errors_on_unusual', 0))}) on {pct(bx.get('share_staves_unusual', 0))} of the staves "
                       f"({bx.get('errors_per_1000_tokens_unusual')} vs {bx.get('errors_per_1000_tokens_regular')} per 1,000 tokens), so page analysis owns at most that share.  "
                       f"Beside it the duration-only class ({res['notes']['substitutions']['duration_only']}): {counter_str(de['subkind'], 3)} - {_pairs(de['top_pairs'], 5)}."),
        "data_change": (f"page crops from real-music renders of music21 corpus pieces OUTSIDE P2's 80 pages: the Bach chorales P2 does not use (the corpus holds over "
                        f"300; P2 draws {(x or {}).get('pieces_by_composer', {}).get('bach', '?')} on {(x or {}).get('pages_by_composer', {}).get('bach', '?')} pages), rendered as P2's are (music21's default layout, the tenor in the bass clef, so the crops carry the tenor's second-ledger-line "
                        "notes at P2's density - 6 % of notes against 1.8 % in PRIMUS, the gap the breakdown shows), plus the Well-Tempered Clavier preludes other than "
                        "bwv846 for two-handed keyboard writing and the Monteverdi madrigals outside P2; rendered by scripts/render_corpus.py and cut by the page pipeline "
                        "exactly as scripts/make_page_crops.py cuts them (matched by mean line distance, keySignature-CM dropped), about 5,000 staves, three times over in "
                        "v7's mix; fine-tune from v7 for two epochs."),
        "measurement": (f"adopt v8 only if P2 clean staff-level SER falls by at least 0.3 points (v5's rule: {ser:.2f} % -> at most {ser - 0.3:.2f} %) AND the P2 class "
                        f"'note substitution: pitch only' falls by at least 20 % relative ({top['count']} -> at most {int(0.8 * top['count'])}) with its second-ledger-line "
                        f"subclass falling by at least 30 % ({l2} -> at most {int(0.7 * l2)}), all on output/eval_v8/corpus_clean_staves.json scored by this script; P1 clean "
                        f"within +0.2 points (its generator is not the new data's) and the P2 photo row (corpus_photo, seed 0) not up by more than 0.2 points.  " + _guards()),
    }


RECOMMENDATION_TEXT = {"s1_test": _rec_s1, "s2_camera": _rec_s2, "p2_pages": _rec_p2}


def dump_json(path: str, obj) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, default=lambda o: dict(o) if isinstance(o, Counter) else str(o))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-page-analysis", action="store_true", help="do not re-run the classical page analysis (token-sequence fallback)")
    ap.add_argument("--force-page-analysis", action="store_true", help="re-run the page analysis even if its cache exists")
    ap.add_argument("--n-pages", type=int, default=80)
    ap.add_argument("--only", default="", help="comma-separated benchmark names (development)")
    ap.add_argument("--reader", default="v7", help="score another reader's dumps (e.g. v8): output/eval_<reader>/, output/postproc/<reader>_primus_val_ties.json, assets/recognizer/tie_rescoring_<reader>.json; the S1 anchor is checked only when that reader's verdict carries an S1 block")
    args = ap.parse_args(argv)
    global VERDICT, TIE_PARAMS_V7
    if args.reader != "v7":
        for cfg in BENCH.values():
            for key in ("dump", "archived"):
                cfg[key] = cfg[key].replace("eval_v7", f"eval_{args.reader}").replace("v7_primus_val_ties", f"{args.reader}_primus_val_ties")
        VERDICT = os.path.join("output", f"eval_{args.reader}", "verdict.json")
        TIE_PARAMS_V7 = os.path.join("assets", "recognizer", f"tie_rescoring_{args.reader}.json")
        if args.out == OUT_DEFAULT:
            args.out = os.path.join("output", f"error_analysis_{args.reader}")
    os.makedirs(args.out, exist_ok=True)
    only = {s for s in args.only.split(",") if s}
    names = [n for n in BENCH if not only or n in only]
    split = {k: set(v) for k, v in load_json(SPLIT).items()}
    results: Dict[str, dict] = OrderedDict()
    anchors: Dict[str, dict] = OrderedDict()
    extras: Dict[str, dict] = OrderedDict()
    fields_cache: Dict[str, Dict[str, dict]] = {}
    for name in names:
        cfg = BENCH[name]
        t0 = time.time()
        print(f"[{name}] {cfg['dump']}")
        if cfg["kind"] == "staff":
            rows, greedy, dump = load_staff_rows(name, cfg)
            wanted = split["val"] | split["test"]
            if INDEX not in fields_cache:
                fields_cache[INDEX] = index_fields(INDEX, wanted, wanted)
            if cfg["index"] not in fields_cache:
                fields_cache[cfg["index"]] = index_fields(cfg["index"], wanted, set())
            fields = fields_cache[cfg["index"]]
            agn_fields = fields_cache[INDEX]              # S2's staves are S1's test staves (same ids)
            for r in rows:
                f = fields.get(r["id"]) or {}
                r["width"], r["height"] = f.get("width"), f.get("height")
                fa = agn_fields.get(r["id"]) or {}
                r["agnostic"] = fa.get("agnostic") if fa.get("semantic") == r["gt"] else None
            res = analyze_set(name, rows)
            res["dump"] = cfg["dump"]
            res["ckpt"] = dump.get("ckpt")
            if name == "s1_val":
                res["tie_params"] = load_tie_params(TIE_PARAMS_V7)
            if name == "s1_test":
                res["position_check"] = verify_positions(rows, fields)
                verdict_doc = load_json(VERDICT) if os.path.exists(VERDICT) else None
                if verdict_doc is not None and "S1" in verdict_doc and "v7" in verdict_doc["S1"]:
                    anchors[name] = check_s1_anchor(res)
                    ok = anchors[name]["ok"]
                    print("  sanity anchor (verdict S1.v7):", "REPRODUCED" if ok else "NOT REPRODUCED")
                    for k, c in anchors[name]["checks"].items():
                        print(f"    {k:28s} {'ok ' if c['ok'] else 'NO '} mine={c['mine']} verdict={c['verdict']}")
                    if not ok:
                        sys.exit("the alignment does not reproduce the verdict's S1.v7 block - fix it before reporting anything")
                else:
                    anchors[name] = {"ok": None, "note": f"no S1.v7 block in {VERDICT} (another reader): anchor not checked; archived metrics compared instead"}
                    anchors[name].update(check_archive(name, res, cfg, greedy))
                    print(f"  archived metrics consistent: {anchors[name]['ok']}")
                pv = res["position_check"]
                print(f"  staff-position formula vs agnostic labels: {pv['notes_matching']} of {pv['notes_checked']} notes agree ({pv['mismatches']} mismatches)")
            else:
                anchors[name] = check_archive(name, res, cfg, greedy)
                print(f"  archived metrics consistent: {anchors[name]['ok']}")
        else:
            cache = os.path.join(args.out, f"{name}_page_analysis.json")
            analysis = None if args.no_page_analysis else run_page_analysis(cfg["meta"], args.n_pages, cache, args.force_page_analysis)
            rows, info = load_page_rows(name, cfg, analysis, args.n_pages)
            res = analyze_set(name, rows)
            res["dump"] = cfg["dump"]
            anchors[name] = check_archive(name, res, cfg)
            extras[name] = page_extras(rows, info)
            res["pages"] = extras[name]
            print(f"  mapping {info['mapping']}; archived metrics consistent: {anchors[name]['ok']}")
        results[name] = res
        t = res["totals"]
        print(f"  {t['staves']} staves, {t['errors']} errors ({t['audible_errors']} audible), SER {t['SER_pct']:.4f} %, audible staves {t['staves_audible']}  [{time.time() - t0:.1f} s]")
        for r in res["ranked_classes"][:8]:
            print(f"    {r['count']:5d} {100 * r['share_of_all_errors']:5.1f} %  {r['class']}")
        dump_json(os.path.join(args.out, f"{name}.json"), res)
    if set(names) >= {"s1_test", "s2_camera", "p2_pages"}:
        summary = build_summary(results, anchors, extras)
        dump_json(os.path.join(args.out, "summary.json"), summary)
        write_md(os.path.join(args.out, "summary.md"), results, anchors, extras, summary)
        print("wrote", os.path.join(args.out, "summary.json"), "and summary.md")
        for r in summary["largest_real_classes"]:
            print(f"  largest real class {r['benchmark']:10s} {r['class']:45s} {r['count']:5d}  {100 * r['share_of_remaining_audible']:.1f} % of remaining audible")


if __name__ == "__main__":
    main()
