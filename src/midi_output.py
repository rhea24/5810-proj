"""MIDI file generation from detected notes (midiutil)."""

from midiutil import MIDIFile
from typing import List, Dict, Any


def notes_to_midi(symbols: List[Dict[str, Any]], output_path: str,
                  tempo: int = 120, track: int = 0, channel: int = 0,
                  volume: int = 100) -> str:
    midi = MIDIFile(1)  # one track
    midi.addTempo(track, 0, tempo)
    midi.addProgramChange(track, channel, 0, 0)  # acoustic grand piano

    current_time = 0.0  # in beats

    for sym in symbols:
        if 'midi_note' not in sym:
            continue
        if sym.get('duration', 0) <= 0:
            continue

        pitch = sym['midi_note']
        duration = sym['duration']

        midi.addNote(track, channel, pitch, current_time, duration, volume)
        current_time += duration

    with open(output_path, 'wb') as f:
        midi.writeFile(f)

    return output_path
