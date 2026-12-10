"""Main OMR pipeline that ties together all stages."""

from typing import Dict, Any
from src.preprocess import preprocess
from src.staff import detect_and_remove_staff
from src.segment import segment_symbols
from src.classify import classify_symbols
from src.pitch import interpret_pitch
from src.clef import detect_clef
from src.midi_output import notes_to_midi


def run_pipeline(image_path: str, output_midi_path: str,
                 iteration: int = 0, clef: str = 'treble',
                 tempo: int = 120) -> Dict[str, Any]:
    binary = preprocess(image_path, iteration)

    cleaned, staves, thickness, spacing = detect_and_remove_staff(
        binary, iteration
    )

    if iteration >= 1:
        clef = detect_clef(binary, staves, spacing, iteration)

    symbols = segment_symbols(cleaned, spacing, thickness,
                              staves=staves, binary_original=binary)

    symbols = classify_symbols(symbols, spacing, cleaned, iteration)

    symbols = interpret_pitch(symbols, staves, spacing, clef)

    notes = [s for s in symbols if 'midi_note' in s]
    midi_path = notes_to_midi(notes, output_midi_path, tempo)

    return {
        'image_path': image_path,
        'midi_path': midi_path,
        'clef': clef,
        'num_staves': len(staves),
        'num_symbols': len(symbols),
        'num_notes': len(notes),
        'staves': staves,
        'staff_thickness': thickness,
        'staff_spacing': spacing,
        'notes': notes,
        'symbols': symbols,
    }
