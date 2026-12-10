"""Pitch interpretation: map notehead y-position to MIDI pitch."""

from typing import List, Dict, Any

DIATONIC_TO_MIDI = [0, 2, 4, 5, 7, 9, 11]


def _staff_position_to_midi(position: float, clef: str = 'treble') -> int:
    if clef == 'treble':
        # bottom line (position 0) is E4, MIDI 64
        base_midi = 64
        base_diatonic = 2
    elif clef == 'bass':
        base_midi = 43
        base_diatonic = 4
    else:
        base_midi = 64
        base_diatonic = 2

    diatonic_offset = round(position)
    target_diatonic = base_diatonic + diatonic_offset

    octave_offset = target_diatonic // 7
    scale_degree = target_diatonic % 7

    midi_note = base_midi + octave_offset * 12 + (
        DIATONIC_TO_MIDI[scale_degree] - DIATONIC_TO_MIDI[base_diatonic]
    )

    return max(0, min(127, midi_note))


def interpret_pitch(symbols: List[Dict[str, Any]],
                    staves: List[List[int]],
                    staff_spacing: int,
                    clef: str = 'treble') -> List[Dict[str, Any]]:
    if not staves:
        return symbols

    for sym in symbols:
        if sym['class'] not in ('filled_notehead', 'open_notehead'):
            continue

        cy = sym['centroid_y']

        best_staff = None
        best_dist = float('inf')
        for staff in staves:
            staff_center = (staff[0] + staff[-1]) / 2
            dist = abs(cy - staff_center)
            if dist < best_dist:
                best_dist = dist
                best_staff = staff

        if best_staff is None:
            continue

        half_space = staff_spacing / 2 if staff_spacing > 0 else 5
        # position 0 is the bottom line, staff[4] (y grows down)
        position = (best_staff[4] - cy) / half_space

        sym['midi_note'] = _staff_position_to_midi(position, clef)
        sym['staff_position'] = position

    return symbols
