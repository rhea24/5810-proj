"""Symbol classification with heuristic rules on component geometry."""

import numpy as np
from typing import List, Dict, Any


def classify_heuristic_baseline(symbols: List[Dict[str, Any]],
                                staff_spacing: int) -> List[Dict[str, Any]]:
    for sym in symbols:
        w, h = sym['w'], sym['h']
        reasonable_width = staff_spacing * 0.5 <= w <= staff_spacing * 4
        min_height = staff_spacing * 0.4
        min_area = staff_spacing * staff_spacing * 0.2

        if reasonable_width and h >= min_height and sym['area'] >= min_area:
            mask = sym['mask']
            nh_h = max(3, int(staff_spacing * 0.8))
            mh, mw = mask.shape

            best_density = 0
            for r in range(0, mh - nh_h + 1, max(1, nh_h // 3)):
                band = mask[r:r + nh_h, :]
                density = np.sum(band) / (255 * mw * nh_h) if mw * nh_h > 0 else 0
                best_density = max(best_density, density)

            if best_density > 0.3:
                sym['class'] = 'filled_notehead'
            elif best_density > 0.15:
                sym['class'] = 'open_notehead'
            else:
                sym['class'] = 'other'
        else:
            sym['class'] = 'other'

        sym['duration'] = 1.0

    return symbols


def classify_heuristic_v1(symbols: List[Dict[str, Any]],
                          staff_spacing: int,
                          cleaned: np.ndarray) -> List[Dict[str, Any]]:
    for sym in symbols:
        w, h = sym['w'], sym['h']
        mask = sym['mask']

        reasonable_width = staff_spacing * 0.5 <= w <= staff_spacing * 4
        min_height = staff_spacing * 0.4
        min_area = staff_spacing * staff_spacing * 0.2

        if not (reasonable_width and h >= min_height and sym['area'] >= min_area):
            sym['class'] = 'other'
            sym['duration'] = 0
            continue

        nh_h = max(3, int(staff_spacing * 0.8))
        mh, mw = mask.shape

        best_density = 0
        for r in range(0, mh - nh_h + 1, max(1, nh_h // 3)):
            band = mask[r:r + nh_h, :]
            density = np.sum(band) / (255 * mw * nh_h) if mw * nh_h > 0 else 0
            best_density = max(best_density, density)

        if best_density <= 0.15:
            sym['class'] = 'other'
            sym['duration'] = 0
            continue

        has_stem = h > staff_spacing * 2

        if best_density > 0.3:
            sym['class'] = 'filled_notehead'
            if has_stem:
                top_width = np.sum(mask[:nh_h, :] > 0, axis=1).max() if mh > nh_h else 0
                bot_width = np.sum(mask[-nh_h:, :] > 0, axis=1).max() if mh > nh_h else 0
                mid_width = np.sum(mask[mh//3:2*mh//3, :] > 0, axis=1).max() if mh > 3 else w

                has_flag = (top_width > mid_width * 1.3 or
                            bot_width > mid_width * 1.3)
                if has_flag:
                    sym['duration'] = 0.5
                else:
                    sym['duration'] = 1.0
            else:
                sym['duration'] = 1.0
        else:
            sym['class'] = 'open_notehead'
            if has_stem:
                sym['duration'] = 2.0
            else:
                sym['duration'] = 4.0

    return symbols


def classify_symbols(symbols: List[Dict[str, Any]], staff_spacing: int,
                     cleaned: np.ndarray, iteration: int = 0) -> List[Dict[str, Any]]:
    if iteration >= 1:
        return classify_heuristic_v1(symbols, staff_spacing, cleaned)
    else:
        return classify_heuristic_baseline(symbols, staff_spacing)
