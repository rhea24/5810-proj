"""Staff line detection and removal."""

import cv2
import numpy as np
from typing import List, Tuple


def detect_staff_lines_baseline(binary: np.ndarray) -> List[List[int]]:
    h, w = binary.shape
    projection = np.sum(binary, axis=1) / 255

    for thresh_pct in [0.8, 0.6, 0.4, 0.2]:
        threshold = w * thresh_pct
        is_line = projection > threshold

        line_centers = []
        in_run = False
        run_start = 0
        for y in range(h):
            if is_line[y] and not in_run:
                in_run = True
                run_start = y
            elif not is_line[y] and in_run:
                in_run = False
                run_len = y - run_start
                if run_len <= max(h // 15, 6):
                    center = (run_start + y - 1) // 2
                    line_centers.append(center)
        if in_run:
            run_len = h - run_start
            if run_len <= max(h // 15, 6):
                line_centers.append((run_start + h - 1) // 2)

        staves = []
        i = 0
        while i + 4 < len(line_centers):
            group = line_centers[i:i+5]
            spacings = [group[j+1] - group[j] for j in range(4)]
            avg_spacing = np.mean(spacings)
            if avg_spacing > 0 and all(
                abs(s - avg_spacing) < avg_spacing * 0.5 for s in spacings
            ):
                staves.append(group)
                i += 5
            else:
                i += 1

        if staves:
            return staves

    return []


def detect_staff_lines_rle(binary: np.ndarray) -> Tuple[List[List[int]], int, int]:
    h, w = binary.shape

    run_lengths = []
    gap_lengths = []

    sample_cols = np.linspace(w // 4, 3 * w // 4, min(50, w // 2), dtype=int)
    for col in sample_cols:
        column = binary[:, col]
        in_run = False
        run_start = 0
        last_run_end = -1

        for y in range(h):
            if column[y] > 0 and not in_run:
                in_run = True
                run_start = y
                if last_run_end >= 0:
                    gap = run_start - last_run_end
                    if 1 < gap < h // 5:
                        gap_lengths.append(gap)
            elif column[y] == 0 and in_run:
                in_run = False
                length = y - run_start
                last_run_end = y
                if 1 <= length <= h // 10:
                    run_lengths.append(length)

    if not run_lengths or not gap_lengths:
        staves = detect_staff_lines_baseline(binary)
        return staves, 2, 10

    thickness = int(np.median(run_lengths))
    spacing = int(np.median(gap_lengths))

    projection = np.sum(binary, axis=1) / 255
    threshold = w * 0.15  # lower threshold since RLE gives us better filtering

    candidates = []
    in_run = False
    run_start = 0
    for y in range(h):
        if projection[y] > threshold and not in_run:
            in_run = True
            run_start = y
        elif (projection[y] <= threshold or y == h - 1) and in_run:
            in_run = False
            run_len = y - run_start
            if run_len <= thickness * 3:
                center = (run_start + y - 1) // 2
                candidates.append(center)

    staves = []
    used = set()
    for i, c in enumerate(candidates):
        if i in used:
            continue
        staff = [c]
        used.add(i)
        for j in range(i + 1, len(candidates)):
            if j in used:
                continue
            expected_next = staff[-1] + spacing
            if abs(candidates[j] - expected_next) < spacing * 0.4:
                staff.append(candidates[j])
                used.add(j)
                if len(staff) == 5:
                    break
        if len(staff) == 5:
            staves.append(staff)

    if not staves:
        staves = detect_staff_lines_baseline(binary)

    return staves, thickness, spacing


def remove_staff_lines(binary: np.ndarray, staves: List[List[int]],
                       thickness: int = 2) -> np.ndarray:
    h, w = binary.shape
    kernel_length = max(w // 8, 20)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (kernel_length, 1)
    )
    staff_lines_img = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    cleaned = cv2.subtract(binary, staff_lines_img)
    return cleaned


def detect_and_remove_staff(binary: np.ndarray, iteration: int = 0):
    """Returns (cleaned image, staves, staff_thickness, staff_spacing)."""
    if iteration >= 1:
        staves, thickness, spacing = detect_staff_lines_rle(binary)
    else:
        staves = detect_staff_lines_baseline(binary)
        if staves:
            spacing = int(np.mean([
                staves[0][j+1] - staves[0][j] for j in range(4)
            ]))
            thickness = max(1, spacing // 5)
        else:
            thickness, spacing = 2, 10

    cleaned = remove_staff_lines(binary, staves, thickness)
    return cleaned, staves, thickness, spacing
