"""Expressive markings: detection on a page and association with the recognised token streams."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np



@dataclass
class Detection:
    cls: str
    box: Tuple[float, float, float, float]   # x1,y1,x2,y2 in page coordinates
    conf: float

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2

    @property
    def cy(self) -> float:
        return (self.box[1] + self.box[3]) / 2


def _nms(dets: List[Detection], iou_thr: float = 0.5) -> List[Detection]:
    if not dets:
        return []
    boxes = np.array([d.box for d in dets], dtype=np.float32)
    scores = np.array([d.conf for d in dets], dtype=np.float32)
    order = scores.argsort()[::-1]
    keep = []
    while len(order):
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0]); yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2]); yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        a_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(a_i + a_r - inter, 1e-6)
        same = np.array([dets[j].cls == dets[i].cls for j in rest])
        order = rest[~((iou > iou_thr) & same)]
    return [dets[i] for i in keep]


WIDE_CLASSES = ("crescendoHairpin", "diminuendoHairpin", "slur", "tie", "ottavaBracket", "tupletBracket")


def _stitch(whole: List[Detection], cut: List[Detection], gap: float) -> List[Detection]:
    boxes = list(whole) + list(cut)
    is_cut = [False] * len(whole) + [True] * len(cut)
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            if not is_cut[i]:
                continue
            a = boxes[i]
            for j in range(len(boxes)):
                if i == j or boxes[j].cls != a.cls:
                    continue
                b = boxes[j]
                vo = min(a.box[3], b.box[3]) - max(a.box[1], b.box[1])
                if vo < 0.5 * min(a.box[3] - a.box[1], b.box[3] - b.box[1]):
                    continue
                if max(a.box[0], b.box[0]) - min(a.box[2], b.box[2]) > gap:
                    continue
                merged = Detection(cls=a.cls, conf=max(a.conf, b.conf),
                                   box=(min(a.box[0], b.box[0]), min(a.box[1], b.box[1]), max(a.box[2], b.box[2]), max(a.box[3], b.box[3])))
                for k in sorted((i, j), reverse=True):
                    del boxes[k]; del is_cut[k]
                boxes.append(merged); is_cut.append(True)
                changed = True
                break
            if changed:
                break
    return boxes


class MarkingDetector:
    def __init__(self, weights: str, imgsz: int = 1024, conf: float = 0.3, device: Optional[str] = None,
                 class_conf: Optional[Dict[str, float]] = None, stitch: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.imgsz = imgsz
        self.conf = conf
        self.class_conf: Dict[str, float] = dict(class_conf or {})
        self.run_conf = min([conf] + list(self.class_conf.values())) if self.class_conf else conf
        self.device = device if device is not None else 0
        self.names = self.model.names
        self.stitch = stitch

    def threshold(self, cls: str) -> float:
        return self.class_conf.get(cls, self.conf)

    def detect(self, gray: np.ndarray, tile: int = 1024, overlap: int = 192, scale: float = 1.0) -> List[Detection]:
        """Tiled detection on a grayscale page, resized by ``scale`` so that the staff spacing is ~16-24 px."""
        import cv2
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        step = tile - overlap
        xs = list(range(0, max(1, w - tile + 1), step)) or [0]
        ys = list(range(0, max(1, h - tile + 1), step)) or [0]
        if xs[-1] + tile < w:
            xs.append(max(0, w - tile))
        if ys[-1] + tile < h:
            ys.append(max(0, h - tile))
        tiles, offs = [], []
        for ty in ys:
            for tx in xs:
                t = rgb[ty:ty + tile, tx:tx + tile]
                if t.shape[0] < tile or t.shape[1] < tile:
                    t = cv2.copyMakeBorder(t, 0, tile - t.shape[0], 0, tile - t.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
                tiles.append(t); offs.append((tx, ty))
        dets: List[Detection] = []
        cut: List[Detection] = []
        for s in range(0, len(tiles), 8):
            results = self.model.predict(tiles[s:s + 8], imgsz=self.imgsz, conf=self.run_conf, device=self.device, verbose=False)
            for r, (tx, ty) in zip(results, offs[s:s + 8]):
                if r.boxes is None:
                    continue
                for b, c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                    x1, y1, x2, y2 = b
                    m = 4
                    at_border = (x1 < m and tx > 0) or (y1 < m and ty > 0) or (x2 > tile - m and tx + tile < w) or (y2 > tile - m and ty + tile < h)
                    det = Detection(cls=self.names[int(k)], conf=float(c),
                                    box=(float((x1 + tx) / scale), float((y1 + ty) / scale),
                                         float((x2 + tx) / scale), float((y2 + ty) / scale)))
                    if at_border and (x2 - x1) < 0.6 * tile and (y2 - y1) < 0.6 * tile:
                        # a compact glyph at a tile border is seen whole in the next tile; a wide marking is cut in each
                        if self.stitch and det.cls in WIDE_CLASSES:
                            cut.append(det)
                        continue
                    dets.append(det)
        if cut:
            dets = _stitch(dets, cut, gap=8.0 / scale)
        dets = _nms(dets, 0.5)
        if self.class_conf:
            dets = [d for d in dets if d.conf >= self.threshold(d.cls)]
        return dets


NOTE_PREFIXES = ("note-", "rest-", "gracenote-", "multirest-")


def _staff_for(det: Detection, staves, spacing_mult: float = 4.0) -> Optional[int]:
    best, best_score = None, 1e18
    for i, s in enumerate(staves):
        sp = s.spacing
        x0, _, x1, _ = s.crop_box
        if det.cx < x0 - sp or det.cx > x1 + sp:
            continue
        if s.top <= det.cy <= s.bottom:
            d = 0.0
        elif det.cy > s.bottom:
            d = (det.cy - s.bottom) / sp            # below the staff: natural place for dynamics
            if det.cls.startswith("dyn_") or det.cls.endswith("Hairpin"):
                d *= 0.6
        else:
            d = (s.top - det.cy) / sp
        if d <= spacing_mult * 1.5 and d < best_score:
            best, best_score = i, d
    return best


def _note_positions(tokens: Sequence[str], xs: Sequence[int]) -> List[Tuple[int, int]]:
    return [(i, xs[i]) for i, t in enumerate(tokens) if t.startswith(NOTE_PREFIXES) and i < len(xs)]


def _nearest_note(notes: List[Tuple[int, int]], x: float) -> Optional[int]:
    if not notes:
        return None
    return min(notes, key=lambda p: abs(p[1] - x))[0]


def _first_note_at_or_after(notes: List[Tuple[int, int]], x: float, tol: float) -> Optional[int]:
    for i, nx in notes:
        if nx >= x - tol:
            return i
    return notes[-1][0] if notes else None


def _last_note_before(notes: List[Tuple[int, int]], x: float, tol: float) -> Optional[int]:
    prev = None
    for i, nx in notes:
        if nx <= x + tol:
            prev = i
        else:
            break
    return prev


def _tuplet_group(notes: List[Tuple[int, int]], tokens: Sequence[str], x: float, n: int) -> List[int]:
    if len(notes) < n:
        return []

    def dur_of(i: int) -> str:
        t = tokens[i]
        return t.split("_", 1)[1] if "_" in t else t

    best, best_d = [], 1e18
    for k in range(0, len(notes) - n + 1):
        grp = notes[k:k + n]
        if len({dur_of(i) for i, _ in grp}) != 1:
            continue
        cx = sum(px for _, px in grp) / n
        d = abs(cx - x)
        if d < best_d:
            best, best_d = [i for i, _ in grp], d
    return best


# the token kinds ``associate_markings`` inserts: they carry an x but no recognizer confidence
MARKING_KINDS = ("dynamic-", "cresc-", "dim-", "artic-", "slur-", "tuplet-", "ottava-", "ornament-", "tremolo", "pedal-")


def associate_markings(staves, detections: Sequence[Detection], min_conf: float = 0.35,
                       class_conf: Optional[Dict[str, float]] = None, binary=None) -> Dict[int, Tuple[List[str], List[int]]]:
    """{staff index: (tokens with the marking tokens inserted, x positions parallel to them)}."""
    inserts: Dict[int, List[Tuple[int, int, str, int]]] = {}   # staff: [(token index, order, token, x)]
    suffix: Dict[int, Dict[int, str]] = {}
    class_conf = class_conf or {}
    side = None
    if binary is not None and os.environ.get("OMR_FERMATA_SIDE", "1") == "1":
        from omr.inference.fermata import assign_by_side, load_setting, page_fermatas
        fermata_setting = load_setting()
        side = assign_by_side([s.lines for s in staves], [(s.x0, s.x1) for s in staves], [s.spacing for s in staves],
                              page_fermatas(binary, detections))
    for det in detections:
        if det.conf < class_conf.get(det.cls, min_conf):
            continue
        si = _staff_for(det, staves)
        if si is None:
            continue
        s = staves[si]
        notes = _note_positions(s.tokens, s.x_positions)
        if not notes:
            continue
        tol = 0.8 * s.spacing
        cls = det.cls
        x_mid, x_left, x_right = int(round(det.cx)), int(round(det.box[0])), int(round(det.box[2]))
        if cls.startswith("dyn_") and cls != "dyn_other":
            i = _first_note_at_or_after(notes, det.cx, tol)
            inserts.setdefault(si, []).append((i, 0, f"dynamic-{cls[4:]}", x_mid))
        elif cls in ("crescendoHairpin", "diminuendoHairpin"):
            kind = "cresc" if cls.startswith("cresc") else "dim"
            i0 = _first_note_at_or_after(notes, det.box[0], tol)
            i1 = _last_note_before(notes, det.box[2], tol)
            if i0 is None or i1 is None or i1 < i0:
                continue
            inserts.setdefault(si, []).append((i0, 1, f"{kind}-start", x_left))
            inserts.setdefault(si, []).append((i1 + 1, -1, f"{kind}-end", x_right))
        elif cls in ("accent", "staccato", "tenuto", "marcato", "staccatissimo"):
            i = _nearest_note(notes, det.cx)
            if i is not None and s.tokens[i].startswith(("note-", "gracenote-")):
                inserts.setdefault(si, []).append((i, 2, f"artic-{cls}", x_mid))
        elif cls == "fermata" and side is not None:
            continue
        elif cls == "fermata":
            i = _nearest_note(notes, det.cx)
            if i is not None and not s.tokens[i].endswith("_fermata") and not s.tokens[i].startswith("multirest"):
                suffix.setdefault(si, {})[i] = "_fermata"
        elif cls == "slur":
            i0 = _first_note_at_or_after(notes, det.box[0], tol)
            i1 = _last_note_before(notes, det.box[2], tol)
            if i0 is not None and i1 is not None and i1 > i0:
                inserts.setdefault(si, []).append((i0, 1, "slur-start", x_left))
                inserts.setdefault(si, []).append((i1 + 1, -1, "slur-end", x_right))
        elif cls in ("tuplet3", "tuplet6", "tupletN"):
            n = 3 if cls == "tuplet3" else (6 if cls == "tuplet6" else 5)
            group = _tuplet_group(notes, s.tokens, det.cx, n)
            if group:
                inserts.setdefault(si, []).append((group[0], 1, f"tuplet-start-{n}", x_left))
                inserts.setdefault(si, []).append((group[-1] + 1, -1, "tuplet-end", x_right))
        elif cls == "ottavaBracket":
            i0 = _first_note_at_or_after(notes, det.box[0], tol)
            i1 = _last_note_before(notes, det.box[2], tol)
            if i0 is not None and i1 is not None and i1 >= i0:
                above = det.cy < s.top
                inserts.setdefault(si, []).append((i0, 1, "ottava-start-8" if above else "ottava-start--8", x_left))
                inserts.setdefault(si, []).append((i1 + 1, -1, "ottava-end", x_right))
        elif cls in ("trill", "mordent", "turn", "turnInverted", "tremolo"):
            i = _nearest_note(notes, det.cx)
            if i is not None and s.tokens[i].startswith("note-"):
                inserts.setdefault(si, []).append((i, 2, "tremolo" if cls == "tremolo" else f"ornament-{cls}", x_mid))
        elif cls in ("pedalDown", "pedalUp"):
            i = _first_note_at_or_after(notes, det.cx, tol)
            if i is not None:
                inserts.setdefault(si, []).append((i, 0, "pedal-down" if cls == "pedalDown" else "pedal-up", x_mid))
    out: Dict[int, Tuple[List[str], List[int]]] = {}
    for si, s in enumerate(staves):
        toks, xs = list(s.tokens), list(s.x_positions)
        for i, suf in suffix.get(si, {}).items():
            toks[i] = toks[i] + suf
        if side is not None:
            from omr.inference.fermata import fuse
            toks, _, _ = fuse(toks, xs, side.get(si, []), float(s.spacing), **fermata_setting)
        ins = sorted(inserts.get(si, []), key=lambda t: (t[0], t[1]))
        if ins:
            new: List[str] = []
            new_x: List[int] = []
            k = 0
            for i, tok in enumerate(toks):
                while k < len(ins) and ins[k][0] == i:
                    new.append(ins[k][2]); new_x.append(ins[k][3]); k += 1
                new.append(tok); new_x.append(xs[i] if i < len(xs) else (new_x[-1] if new_x else 0))
            while k < len(ins):
                new.append(ins[k][2]); new_x.append(ins[k][3]); k += 1
            toks, xs = new, new_x
        out[si] = (toks, xs)
    return out
