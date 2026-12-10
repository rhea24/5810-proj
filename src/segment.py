"""Symbol segmentation via connected components analysis."""

import cv2
import numpy as np
from typing import List, Dict, Any


def _find_note_region_start(binary: np.ndarray, staves: list,
                            staff_spacing: int) -> int:
    if not staves:
        return 0

    staff = staves[0]
    top = max(0, staff[0] - staff_spacing)
    bottom = min(binary.shape[0], staff[-1] + staff_spacing)
    h, w = binary.shape

    region = binary[top:bottom, :]
    col_projection = np.sum(region, axis=0) / 255

    staff_baseline = 5 * max(1, staff_spacing // 6)
    symbol_density = np.maximum(col_projection - staff_baseline, 0)

    kernel_size = max(3, staff_spacing // 2)
    if kernel_size % 2 == 0:
        kernel_size += 1
    smoothed = np.convolve(symbol_density, np.ones(kernel_size) / kernel_size,
                           mode='same')

    min_start = staff_spacing * 3
    in_gap = False
    gap_start = 0
    required_gap = max(staff_spacing, 10)

    header_density = np.mean(smoothed[:min_start]) if min_start < len(smoothed) else 0
    if header_density < 1.0:
        return 0

    for x in range(min_start, min(w, w * 2 // 3)):
        if smoothed[x] < 0.5:
            if not in_gap:
                in_gap = True
                gap_start = x
            if x - gap_start > required_gap:
                return x
        else:
            in_gap = False

    return w // 5


def _find_notehead_center(mask: np.ndarray, sy: int, sx: int,
                          staff_spacing: int) -> tuple:
    h, w = mask.shape
    notehead_h = max(3, int(staff_spacing * 0.8))

    best_sum = 0
    best_row = h // 2

    for r in range(0, h - notehead_h + 1):
        band = mask[r:r + notehead_h, :]
        s = np.sum(band)
        if s > best_sum:
            best_sum = s
            best_row = r + notehead_h // 2

    band_top = max(0, best_row - notehead_h // 2)
    band_bot = min(h, best_row + notehead_h // 2 + 1)
    band = mask[band_top:band_bot, :]

    col_sums = np.sum(band, axis=0)
    if np.sum(col_sums) > 0:
        cx_local = np.average(np.arange(w), weights=col_sums)
    else:
        cx_local = w / 2

    return sx + cx_local, sy + best_row


def segment_symbols(cleaned: np.ndarray, staff_spacing: int,
                    staff_thickness: int,
                    staves: list = None,
                    binary_original: np.ndarray = None) -> List[Dict[str, Any]]:
    """Connected components, noteheads left merged with their stems; the centroid is the notehead's."""
    h, w = cleaned.shape

    beam_kernel_len = max(staff_spacing * 3, 30)
    beam_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (beam_kernel_len, 1)
    )
    beams = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, beam_kernel)
    no_beams = cv2.subtract(cleaned, beams)

    # vertical dilation reconnects fragments split by staff removal
    dilate_h = max(staff_thickness + 1, 3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, dilate_h))
    reconnected = cv2.dilate(no_beams, kernel, iterations=1)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        reconnected, connectivity=8
    )

    min_area = max(staff_spacing * 2, 20)
    max_area = h * w * 0.3

    src_img = binary_original if binary_original is not None else cleaned
    note_start_x = _find_note_region_start(
        src_img, staves, staff_spacing) if staves else 0

    staff_height = staves[0][-1] - staves[0][0] if staves else 0

    symbols = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < min_area or area > max_area:
            continue

        sx = stats[i, cv2.CC_STAT_LEFT]
        sy = stats[i, cv2.CC_STAT_TOP]
        sw = stats[i, cv2.CC_STAT_WIDTH]
        sh = stats[i, cv2.CC_STAT_HEIGHT]

        if sx + sw / 2 < note_start_x:
            continue

        if staff_height > 0 and sw <= max(4, staff_thickness + 1) and sh > staff_height * 0.5:
            continue

        mask = (labels[sy:sy+sh, sx:sx+sw] == i).astype(np.uint8) * 255

        nh_cx, nh_cy = _find_notehead_center(mask, sy, sx, staff_spacing)

        symbols.append({
            'x': sx, 'y': sy, 'w': sw, 'h': sh,
            'area': area,
            'centroid_x': nh_cx,
            'centroid_y': nh_cy,
            'mask': mask,
            'label': i,
        })

    symbols.sort(key=lambda s: s['x'])
    return symbols
