"""Clef detection by matching synthetic clef templates against the start of the staff."""

import cv2
import numpy as np
from typing import List


def _generate_treble_clef_template(staff_spacing: int) -> np.ndarray:
    height = int(staff_spacing * 8)
    width = int(staff_spacing * 3)
    template = np.zeros((height, width), dtype=np.uint8)

    center_x = width // 2

    cv2.line(template,
             (center_x, int(height * 0.1)),
             (center_x, int(height * 0.85)),
             255, max(1, staff_spacing // 5))

    cv2.ellipse(template,
                (center_x, int(height * 0.75)),
                (width // 4, int(staff_spacing * 0.8)),
                0, 0, 360, 255, max(1, staff_spacing // 6))

    cv2.ellipse(template,
                (center_x + width // 6, int(height * 0.2)),
                (width // 5, int(staff_spacing * 0.6)),
                0, 180, 360, 255, max(1, staff_spacing // 6))

    return template


def _generate_bass_clef_template(staff_spacing: int) -> np.ndarray:
    height = int(staff_spacing * 5)
    width = int(staff_spacing * 3)
    template = np.zeros((height, width), dtype=np.uint8)

    cv2.ellipse(template,
                (width // 3, height // 2),
                (width // 3, int(height * 0.35)),
                0, -90, 90, 255, max(1, staff_spacing // 4))

    cv2.circle(template,
               (width // 4, int(height * 0.3)),
               max(2, staff_spacing // 3), 255, -1)

    dot_x = int(width * 0.7)
    cv2.circle(template, (dot_x, int(height * 0.35)),
               max(1, staff_spacing // 5), 255, -1)
    cv2.circle(template, (dot_x, int(height * 0.55)),
               max(1, staff_spacing // 5), 255, -1)

    return template


def detect_clef(binary: np.ndarray, staves: List[List[int]],
                staff_spacing: int, iteration: int = 0) -> str:
    """The clef at the start of the first staff: 'treble' or 'bass'."""
    if iteration < 1 or not staves:
        return 'treble'

    staff = staves[0]
    top_y = max(0, staff[0] - staff_spacing * 2)
    bottom_y = min(binary.shape[0], staff[-1] + staff_spacing * 2)

    clef_region_width = min(staff_spacing * 6, binary.shape[1] // 4)
    region = binary[top_y:bottom_y, 0:clef_region_width]

    if region.size == 0:
        return 'treble'

    treble_template = _generate_treble_clef_template(staff_spacing)
    bass_template = _generate_bass_clef_template(staff_spacing)

    treble_score = _match_template(region, treble_template)
    bass_score = _match_template(region, bass_template)

    # treble is far more common, so bass must win by a clear margin
    if bass_score > treble_score + 0.15 and bass_score > 0.3:
        return 'bass'
    return 'treble'


def _match_template(region: np.ndarray, template: np.ndarray) -> float:
    if (template.shape[0] > region.shape[0] or
            template.shape[1] > region.shape[1]):
        scale = min(
            region.shape[0] / template.shape[0],
            region.shape[1] / template.shape[1]
        ) * 0.9
        if scale <= 0:
            return 0.0
        new_h = max(1, int(template.shape[0] * scale))
        new_w = max(1, int(template.shape[1] * scale))
        template = cv2.resize(template, (new_w, new_h))

    if template.shape[0] > region.shape[0] or template.shape[1] > region.shape[1]:
        return 0.0

    result = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, _ = cv2.minMaxLoc(result)
    return max_val
