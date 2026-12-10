"""End-to-end test for the OMR pipeline on a synthetic image with known notes."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import tempfile
from src.pipeline import run_pipeline
from src.evaluate import compute_metrics


def create_test_image(output_path: str, staff_spacing: int = 12,
                      line_thickness: int = 2):
    width = 600
    height = 200
    img = np.ones((height, width), dtype=np.uint8) * 255

    staff_start_y = 60
    line_ys = [staff_start_y + i * staff_spacing for i in range(5)]
    for y in line_ys:
        cv2.line(img, (20, y), (width - 20, y), 0, line_thickness)

    # staff lines top to bottom (treble clef): F5, D5, B4, G4, E4
    notehead_w = int(staff_spacing * 1.2)
    notehead_h = int(staff_spacing * 0.8)

    notes_info = [
        (100, line_ys[4], 'E4'),
        (180, line_ys[3], 'G4'),
        (260, (line_ys[2] + line_ys[3]) // 2, 'A4'),
        (340, line_ys[2], 'B4'),
        (420, line_ys[0], 'F5'),
    ]

    for (x, y, _) in notes_info:
        cv2.ellipse(img, (x, y), (notehead_w // 2, notehead_h // 2),
                    -20, 0, 360, 0, -1)

    cv2.imwrite(output_path, img)
    return notes_info, line_ys, staff_spacing


def test_baseline():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, 'test.png')
        midi_path = os.path.join(tmpdir, 'test.mid')

        notes_info, line_ys, spacing = create_test_image(img_path)

        result = run_pipeline(img_path, midi_path, iteration=0)

        print("Baseline test:")
        print(f"  Staves detected: {result['num_staves']}")
        print(f"  Symbols found: {result['num_symbols']}")
        print(f"  Notes output: {result['num_notes']}")
        print(f"  MIDI file exists: {os.path.exists(midi_path)}")

        assert result['num_staves'] >= 1, "Should detect at least 1 staff"
        assert result['num_notes'] > 0, "Should detect at least some notes"
        assert os.path.exists(midi_path), "MIDI file should be created"

        for n in result['notes']:
            print(f"    Note: MIDI {n['midi_note']}, "
                  f"duration={n['duration']}, "
                  f"pos=({n['centroid_x']:.0f}, {n['centroid_y']:.0f})")

        print("  PASSED\n")


def test_iteration1():
    with tempfile.TemporaryDirectory() as tmpdir:
        img_path = os.path.join(tmpdir, 'test.png')
        midi_path = os.path.join(tmpdir, 'test.mid')

        notes_info, line_ys, spacing = create_test_image(img_path)

        result = run_pipeline(img_path, midi_path, iteration=1)

        print("Iteration 1 test:")
        print(f"  Staves detected: {result['num_staves']}")
        print(f"  Clef: {result['clef']}")
        print(f"  Symbols found: {result['num_symbols']}")
        print(f"  Notes output: {result['num_notes']}")

        assert result['num_staves'] >= 1, "Should detect at least 1 staff"
        assert result['num_notes'] > 0, "Should detect at least some notes"
        assert os.path.exists(midi_path), "MIDI file should be created"

        for n in result['notes']:
            print(f"    Note: MIDI {n['midi_note']}, "
                  f"duration={n['duration']}, "
                  f"class={n['class']}")

        print("  PASSED\n")


def test_evaluation():
    pred = [
        {'pitch': 64, 'duration': 1.0},
        {'pitch': 67, 'duration': 1.0},
        {'pitch': 71, 'duration': 1.0},
    ]
    gt = [
        {'pitch': 64, 'duration': 1.0},
        {'pitch': 67, 'duration': 2.0},
        {'pitch': 72, 'duration': 1.0},
    ]

    metrics = compute_metrics(pred, gt)
    print("Evaluation test:")
    print(f"  PA: {metrics['PA']:.1f}% (expected ~66.7%)")
    print(f"  RA: {metrics['RA']:.1f}% (expected ~66.7%)")
    print(f"  NLA: {metrics['NLA']:.1f}% (expected ~33.3%)")

    assert 60 < metrics['PA'] < 70, f"PA should be ~66.7%, got {metrics['PA']}"
    assert 60 < metrics['RA'] < 70, f"RA should be ~66.7%, got {metrics['RA']}"
    assert 30 < metrics['NLA'] < 40, f"NLA should be ~33.3%, got {metrics['NLA']}"

    print("  PASSED\n")


if __name__ == '__main__':
    print("=" * 60)
    print("OMR Pipeline Tests")
    print("=" * 60 + "\n")

    test_evaluation()
    test_baseline()
    test_iteration1()
    print("All tests passed!")
