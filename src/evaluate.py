"""Evaluation metrics for the OMR pipeline: pitch, rhythm and note-level accuracy, symbol error rate."""

import pretty_midi
from typing import List, Dict, Any


def load_midi_notes(midi_path: str) -> List[Dict[str, Any]]:
    try:
        pm = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return []

    tempo_changes = pm.get_tempo_changes()
    if len(tempo_changes[1]) > 0:
        tempo = tempo_changes[1][0]
    else:
        tempo = 120.0

    beats_per_second = tempo / 60.0

    notes = []
    for instrument in pm.instruments:
        for note in instrument.notes:
            duration_seconds = note.end - note.start
            duration_beats = duration_seconds * beats_per_second
            duration_beats = _quantize_duration(duration_beats)
            notes.append({
                'pitch': note.pitch,
                'duration': duration_beats,
                'start_time': note.start,
            })

    notes.sort(key=lambda n: n['start_time'])
    return notes


def _quantize_duration(beats: float) -> float:
    standard = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
    if beats <= 0:
        return 0.5
    best = min(standard, key=lambda s: abs(s - beats))
    return best


def compute_metrics(predicted_notes: List[Dict[str, Any]],
                    ground_truth_notes: List[Dict[str, Any]]) -> Dict[str, float]:
    if not ground_truth_notes:
        return {'PA': 0.0, 'RA': 0.0, 'NLA': 0.0, 'num_gt': 0, 'num_pred': 0}

    n_gt = len(ground_truth_notes)
    n_pred = len(predicted_notes)
    n_compare = min(n_gt, n_pred)

    pitch_correct = 0
    rhythm_correct = 0
    both_correct = 0

    for i in range(n_compare):
        p_pitch = predicted_notes[i].get('pitch', -1)
        g_pitch = ground_truth_notes[i].get('pitch', -1)
        p_dur = predicted_notes[i].get('duration', -1)
        g_dur = ground_truth_notes[i].get('duration', -1)

        pitch_match = (p_pitch == g_pitch)
        dur_match = (abs(p_dur - g_dur) < 0.01)

        if pitch_match:
            pitch_correct += 1
        if dur_match:
            rhythm_correct += 1
        if pitch_match and dur_match:
            both_correct += 1

    denom = max(n_gt, n_pred)

    return {
        'PA': pitch_correct / denom * 100,
        'RA': rhythm_correct / denom * 100,
        'NLA': both_correct / denom * 100,
        'num_gt': n_gt,
        'num_pred': n_pred,
    }


def compute_ser(predicted_symbols: List[str],
                ground_truth_symbols: List[str]) -> float:
    if not ground_truth_symbols:
        return 1.0 if predicted_symbols else 0.0

    n = len(predicted_symbols)
    m = len(ground_truth_symbols)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if predicted_symbols[i-1] == ground_truth_symbols[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    return dp[n][m] / m


def parse_semantic_encoding(semantic_str: str) -> List[str]:
    if not semantic_str.strip():
        return []
    tokens = semantic_str.strip().split('\t')
    if len(tokens) <= 1 and '+' in semantic_str:
        tokens = semantic_str.strip().split('+')
    return [s.strip() for s in tokens if s.strip()]


def semantic_to_notes(symbols: List[str]) -> List[Dict[str, Any]]:
    note_to_midi_base = {
        'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11
    }

    duration_map = {
        'whole': 4.0, 'half': 2.0, 'quarter': 1.0, 'eighth': 0.5,
        'sixteenth': 0.25, 'thirty_second': 0.125,
        'double_whole': 8.0,
    }

    notes = []
    for sym in symbols:
        if not sym.startswith('note-'):
            continue

        content = sym[5:]
        parts = content.split('_')
        if len(parts) < 2:
            continue

        pitch_str = parts[0]
        dur_str = '_'.join(parts[1:])

        dotted = dur_str.endswith('.')
        if dotted:
            dur_str = dur_str[:-1]

        if not pitch_str:
            continue

        letter = pitch_str[0].upper()
        if letter not in note_to_midi_base:
            continue

        rest = pitch_str[1:]
        accidental = 0
        while rest and rest[0] in ('b', '#'):
            if rest[0] == '#':
                accidental += 1
            else:
                accidental -= 1
            rest = rest[1:]

        try:
            octave = int(rest)
        except ValueError:
            continue

        midi_pitch = (octave + 1) * 12 + note_to_midi_base[letter] + accidental

        duration = duration_map.get(dur_str, 1.0)
        if dotted:
            duration *= 1.5

        notes.append({
            'pitch': midi_pitch,
            'duration': duration,
        })

    return notes


def evaluate_single(predicted_notes: List[Dict[str, Any]],
                    gt_midi_path: str = None,
                    gt_semantic_path: str = None) -> Dict[str, float]:
    results = {}

    gt_notes = []
    if gt_semantic_path:
        try:
            with open(gt_semantic_path, 'r') as f:
                semantic_str = f.read()
            gt_symbols = parse_semantic_encoding(semantic_str)
            gt_notes = semantic_to_notes(gt_symbols)
        except Exception:
            pass
    if not gt_notes and gt_midi_path:
        gt_notes = load_midi_notes(gt_midi_path)

    if gt_notes:
        metrics = compute_metrics(predicted_notes, gt_notes)
        results.update(metrics)

    return results
