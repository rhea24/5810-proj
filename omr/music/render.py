"""Re-engrave the recognised score with Verovio ("what the system read")."""
from __future__ import annotations

import os
import tempfile
from typing import List, Optional

import cv2
import numpy as np

from .midi import Score


def score_to_png(score: Score, out_path: str, page_width: int = 2100, scale: int = 40, zoom: float = 1.6,
                 max_pages: int = 3, title: Optional[str] = None) -> List[str]:
    try:
        import verovio
        from omr.music.musicxml import write_musicxml
    except ImportError as e:
        raise RuntimeError(f"rendering unavailable: {e}") from e
    from omr.data.synth import _rasterize
    tmp = tempfile.mkdtemp(prefix="omr_render_")
    xml_path = os.path.join(tmp, "score.musicxml")
    write_musicxml(score, xml_path, title=title or score.title)
    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": page_width, "pageHeight": 2970, "scale": scale, "footer": "none", "header": "none",
                   "breaks": "auto", "adjustPageHeight": True, "svgViewBox": False,
                   "pageMarginLeft": 60, "pageMarginRight": 60, "pageMarginTop": 60, "pageMarginBottom": 60})
    with open(xml_path, "r", encoding="utf-8") as f:
        data = f.read()
    if not tk.loadData(data):
        raise RuntimeError("Verovio could not load the MusicXML")
    files = []
    n = min(max_pages, tk.getPageCount())
    base, ext = os.path.splitext(out_path)
    for pg in range(1, n + 1):
        svg = tk.renderToSVG(pg)
        img = _rasterize(svg, zoom)
        fn = out_path if n == 1 else f"{base}_p{pg}{ext or '.png'}"
        cv2.imwrite(fn, img)
        files.append(fn)
    return files


def side_by_side(input_image: np.ndarray, rendered: np.ndarray, max_height: int = 1600) -> np.ndarray:
    def gray(im):
        return im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    a, b = gray(input_image), gray(rendered)
    h = min(max_height, max(a.shape[0], b.shape[0]))
    a = cv2.resize(a, (int(a.shape[1] * h / a.shape[0]), h))
    b = cv2.resize(b, (int(b.shape[1] * h / b.shape[0]), h))
    sep = np.full((h, 12), 128, np.uint8)
    return np.hstack([a, sep, b])
