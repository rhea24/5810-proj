"""Clef check: a small classifier names each staff's clef from the start of its crop."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from omr.inference.accidentals import CLEF_BOTTOM, _SIGN, _split, key_alter, key_fifths

CLASSES = ["G2", "G1", "F4", "F3", "F5", "C1", "C2", "C3", "C4"]
WIN_H, WIN_W = 128, 96      # the reader's height; about six staff spaces wide
LETTERS = "CDEFGAB"
HEAD_DX_SP = 0.2            # the reader's x lies this far left of a head's centre
HEAD_HALF_W_SP, HEAD_HALF_H_SP = 0.6, 0.4
INK_MARGIN = 0.15           # a note votes when one place is this much more inked
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SETTINGS = os.path.join(_ROOT, "assets", "recognizer", "clef_check.json")
CKPT = os.path.join(_ROOT, "runs", "clef_v1", "best.pt")
_WARNED = False


def clef_check_on() -> bool:
    global _WARNED
    if os.environ.get("OMR_CLEF_CHECK", "1") == "0":
        return False
    if not os.path.exists(os.environ.get("OMR_CLEF_CKPT", CKPT)):
        if not _WARNED:
            import sys
            sys.stderr.write(f"WARNING: clef check skipped - no classifier weights at {os.environ.get('OMR_CLEF_CKPT', CKPT)} "
                             "(python scripts/train_clef_classifier.py)\n")
            _WARNED = True
        return False
    return True


DEFAULTS = {"tau": 0.9, "tau_heads": 0.3, "min_heads": 5, "ratio": 3.0, "shift_notes": True}


def settings() -> Dict:
    cfg = dict(DEFAULTS)
    if os.path.exists(SETTINGS):
        cfg.update({k: v for k, v in json.load(open(SETTINGS)).items() if k in DEFAULTS})
    return cfg


def record_only() -> bool:
    return os.environ.get("OMR_CLEF_RECORD", "0") == "1"


class ClefNet(nn.Module):
    """Four conv blocks (128 x 96 to 8 x 6) and a small head."""

    def __init__(self, n_classes: int = len(CLASSES)):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 96), block(96, 128))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 8 * 6, 192), nn.ReLU(inplace=True),
                                  nn.Linear(192, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def clef_window(img: np.ndarray, shift: int = 0) -> np.ndarray:
    """The first WIN_W columns of a staff image scaled to WIN_H rows, as ink in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    s = WIN_H / float(max(h, 1))
    need = int(np.ceil((WIN_W + max(shift, 0)) / s)) + 2
    part = img[:, : min(w, need)]
    small = cv2.resize(part, (max(1, int(round(part.shape[1] * s))), WIN_H), interpolation=cv2.INTER_AREA)
    out = np.full((WIN_H, WIN_W), 255, np.uint8)
    if shift >= 0:
        src = small[:, shift: shift + WIN_W]
        out[:, : src.shape[1]] = src
    else:
        src = small[:, : WIN_W + shift]
        out[:, -shift: -shift + src.shape[1]] = src
    return (255.0 - out.astype(np.float32)) / 255.0


class ClefIdentifier:
    def __init__(self, ckpt: Optional[str] = None, device: Optional[str] = None):
        ckpt = ckpt or os.environ.get("OMR_CLEF_CKPT", CKPT)
        d = torch.load(ckpt, map_location="cpu")
        self.classes = list(d["classes"])
        self.model = ClefNet(len(self.classes))
        self.model.load_state_dict(d["model"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def probs(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not len(crops):
            return np.zeros((0, len(self.classes)), np.float32)
        x = torch.from_numpy(np.stack([clef_window(c) for c in crops])[:, None]).to(self.device)
        return self.model(x).float().softmax(-1).cpu().numpy()


_IDENTIFIER: Optional[ClefIdentifier] = None


def identifier() -> ClefIdentifier:
    global _IDENTIFIER
    if _IDENTIFIER is None:
        _IDENTIFIER = ClefIdentifier()
    return _IDENTIFIER


def diatonic(letter: str, octave) -> int:
    return LETTERS.index(letter) + 7 * int(octave)


def head_ink(binary: np.ndarray, lines: Sequence[float], spacing: float, x: float, y: float) -> float:
    h, w = binary.shape[:2]
    x0, x1 = int(round(x - HEAD_HALF_W_SP * spacing)), int(round(x + HEAD_HALF_W_SP * spacing))
    y0, y1 = int(round(y - HEAD_HALF_H_SP * spacing)), int(round(y + HEAD_HALF_H_SP * spacing))
    x0, x1, y0, y1 = max(0, x0), min(w - 1, x1), max(0, y0), min(h - 1, y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    rows = np.arange(y0, y1 + 1, dtype=np.float32)
    top = float(lines[0])
    k = np.round((rows - top) / spacing)
    on_line = np.abs(rows - (top + k * spacing)) <= max(1.0, 0.12 * spacing)
    keep = ~on_line
    if not keep.any():
        return 0.0
    patch = binary[y0:y1 + 1, x0:x1 + 1] > 0
    return float(patch[keep].mean())


def note_votes(binary: np.ndarray, lines: Sequence[float], spacing: float, tokens: Sequence[str],
               x_positions: Sequence[float], read: str, best: str, start: int, stop: int) -> List[List[int]]:
    """[token index, vote]: +1 the head lies where ``read`` puts the name, -1 where ``best`` does, else 0."""
    bottom_y = float(lines[-1])
    b_read, b_best = CLEF_BOTTOM[read], CLEF_BOTTOM[best]
    out = []
    for k in range(start, stop):
        sp = _split(tokens[k])
        if sp is None or k >= len(x_positions):
            continue
        d = diatonic(sp[1], sp[2])
        x = float(x_positions[k]) + HEAD_DX_SP * spacing
        i_read = head_ink(binary, lines, spacing, x, bottom_y - (d - b_read) * spacing / 2.0)
        i_best = head_ink(binary, lines, spacing, x, bottom_y - (d - b_best) * spacing / 2.0)
        out.append([k, 1 if i_read >= i_best + INK_MARGIN else (-1 if i_best >= i_read + INK_MARGIN else 0)])
    return out


def shift_note(tok: str, steps: int, fifths: Optional[int]) -> str:
    sp = _split(tok)
    if sp is None or steps == 0:
        return tok
    kind, letter, octave, alter, rest = sp
    f = fifths or 0
    d = diatonic(letter, octave) + steps
    new_letter, new_oct = LETTERS[d % 7], d // 7
    new_alter = alter if alter != key_alter(f, letter) else key_alter(f, new_letter)
    return f"{kind}{new_letter}{_SIGN[new_alter]}{new_oct}{rest}"


def opening_clef(tokens: Sequence[str]) -> Tuple[Optional[int], int]:
    i0 = next((i for i, t in enumerate(tokens) if t.startswith("clef-")), None)
    if i0 is None:
        return None, len(tokens)
    stop = next((i for i in range(i0 + 1, len(tokens)) if tokens[i].startswith("clef-")), len(tokens))
    return i0, stop


def decide(rec: Dict, cfg: Dict) -> Optional[str]:
    """Why the classifier's clef replaces the reader's ("confident" or "heads"), or None when it stays."""
    read, best = rec.get("read"), rec.get("best")
    if read is None or read == best or read not in CLEF_BOTTOM or best not in CLEF_BOTTOM:
        return None
    if rec["p"] >= cfg["tau"]:
        return "confident"
    n_read, n_best = rec.get("n_read", 0), rec.get("n_best", 0)
    if rec["p"] >= cfg["tau_heads"] and n_best >= cfg["min_heads"] and n_best >= cfg["ratio"] * max(n_read, 1):
        return "heads"
    return None


def apply(tokens: Sequence[str], rec: Dict, shift_notes: bool) -> List[str]:
    """The tokens with the opening clef replaced and, if ``shift_notes``, the notes voted +1 moved with it."""
    out = list(tokens)
    i0, stop = opening_clef(out)
    if i0 is None:
        return out
    out[i0] = "clef-" + rec["best"]
    steps = CLEF_BOTTOM[rec["best"]] - CLEF_BOTTOM[rec["read"]]
    move = {k for k, v in rec.get("note_votes", []) if v > 0} if shift_notes else set()
    fifths = None
    for i in range(i0 + 1, stop):
        t = out[i]
        if t.startswith("keySignature-"):
            fifths = key_fifths(t)
        elif i in move:
            out[i] = shift_note(t, steps, fifths)
    return out


def check_page(staves, crops: Sequence[np.ndarray], binary: np.ndarray) -> List[Dict]:
    """Identify every staff's clef and correct its tokens in place; returns one record per staff."""
    if not staves:
        return []
    ident = identifier()
    cfg = settings()
    P = ident.probs(crops)
    report = []
    for s, pr in zip(staves, P):
        k = int(np.argmax(pr))
        rec: Dict = {"read": None, "best": ident.classes[k], "p": round(float(pr[k]), 4), "changed": None, "moved": 0,
                     "probs": {c: round(float(v), 4) for c, v in zip(ident.classes, pr)}}
        i0, stop = opening_clef(s.tokens)
        if i0 is not None:
            rec["read"] = s.tokens[i0][len("clef-"):]
            if rec["read"] != rec["best"] and rec["read"] in CLEF_BOTTOM and rec["best"] in CLEF_BOTTOM:
                votes = note_votes(binary, s.lines, float(s.spacing), s.tokens, s.x_positions, rec["read"], rec["best"],
                                   i0 + 1, stop)
                rec.update({"note_votes": votes, "n_read": sum(v > 0 for _, v in votes),
                            "n_best": sum(v < 0 for _, v in votes), "n_tested": len(votes)})
        raw = list(s.tokens)
        why = decide(rec, cfg)
        if why and not record_only():
            s.tokens = apply(s.tokens, rec, cfg["shift_notes"])  # one-for-one: positions and confidences keep their order
            rec.update({"changed": why, "moved": sum(a != b for a, b in zip(raw, s.tokens)) - 1})
        s.clef_check = dict(rec, raw=raw)
        report.append({k_: v for k_, v in rec.items() if k_ != "note_votes"})
    return report
