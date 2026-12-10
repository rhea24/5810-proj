"""Photo-realistic augmentation for staff images."""
from __future__ import annotations

import math
import random
from typing import Optional

import cv2
import numpy as np


def _rand(a: float, b: float) -> float:
    return random.uniform(a, b)


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int(h * sin + w * cos)
    nh = int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def perspective(img: np.ndarray, amount: float) -> np.ndarray:
    h, w = img.shape[:2]
    dx, dy = amount * w, amount * h
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [_rand(0, dx), _rand(0, dy)],
        [w - _rand(0, dx), _rand(0, dy)],
        [w - _rand(0, dx), h - _rand(0, dy)],
        [_rand(0, dx), h - _rand(0, dy)],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def random_pad_crop(img: np.ndarray, frac: float) -> np.ndarray:
    h, w = img.shape[:2]
    m = int(h * frac)
    top, bot = random.randint(-m, m), random.randint(-m, m)
    left, right = random.randint(-m, m), random.randint(-m, m)
    y0, y1 = max(0, -top), h - max(0, -bot)
    x0, x1 = max(0, -left), w - max(0, -right)
    if y1 - y0 < h * 0.6 or x1 - x0 < w * 0.6:
        return img
    img = img[y0:y1, x0:x1]
    pads = (max(0, top), max(0, bot), max(0, left), max(0, right))
    if any(pads):
        img = cv2.copyMakeBorder(img, *pads, cv2.BORDER_CONSTANT, value=255)
    return img


def scale_jitter(img: np.ndarray, frac: float) -> np.ndarray:
    s = 1.0 + _rand(-frac, frac)
    h, w = img.shape[:2]
    return cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def elastic_wave(img: np.ndarray, amp: float, period: float) -> np.ndarray:
    h, w = img.shape[:2]
    xs = np.arange(w, dtype=np.float32)
    ys = np.arange(h, dtype=np.float32)
    phase = _rand(0, 2 * math.pi)
    shift = amp * np.sin(2 * math.pi * xs / period + phase)
    map_x = np.tile(xs, (h, 1))
    map_y = ys[:, None] + shift[None, :]
    return cv2.remap(img, map_x, map_y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def morph_ink(img: np.ndarray, grow: bool) -> np.ndarray:
    k = np.ones((2, 2), np.uint8)
    # ink is dark, so growing ink erodes the white background
    return cv2.erode(img, k) if grow else cv2.dilate(img, k)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0.05:
        return img
    k = int(2 * round(3 * sigma) + 1)
    return cv2.GaussianBlur(img, (k, k), sigma)


def motion_blur(img: np.ndarray, length: int) -> np.ndarray:
    if length < 2:
        return img
    kernel = np.zeros((length, length), np.float32)
    angle = _rand(0, 180)
    c = length // 2
    dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    for t in np.linspace(-c, c, length * 2):
        x, y = int(round(c + t * dx)), int(round(c + t * dy))
        if 0 <= x < length and 0 <= y < length:
            kernel[y, x] = 1
    kernel /= max(kernel.sum(), 1)
    return cv2.filter2D(img, -1, kernel)


def gaussian_noise(img: np.ndarray, std: float) -> np.ndarray:
    noise = np.random.normal(0, std, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def salt_pepper(img: np.ndarray, amount: float) -> np.ndarray:
    out = img.copy()
    n = int(amount * img.size)
    if n <= 0:
        return out
    ys = np.random.randint(0, img.shape[0], n)
    xs = np.random.randint(0, img.shape[1], n)
    out[ys[: n // 2], xs[: n // 2]] = 0
    out[ys[n // 2:], xs[n // 2:]] = 255
    return out


def brightness_contrast(img: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)


def gamma(img: np.ndarray, g: float) -> np.ndarray:
    lut = np.array([((i / 255.0) ** g) * 255 for i in range(256)]).astype(np.uint8)
    return cv2.LUT(img, lut)


def illumination_gradient(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    angle = _rand(0, 2 * math.pi)
    xs = np.linspace(-1, 1, w, dtype=np.float32)
    ys = np.linspace(-1, 1, h, dtype=np.float32)
    g = (math.cos(angle) * xs[None, :] + math.sin(angle) * ys[:, None])
    field = 1.0 - strength * (g + 1) / 2.0
    out = img.astype(np.float32) * field
    return np.clip(out, 0, 255).astype(np.uint8)


def vignette(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    xs = np.linspace(-1, 1, w, dtype=np.float32)
    ys = np.linspace(-1, 1, h, dtype=np.float32)
    r2 = xs[None, :] ** 2 * 0.3 + ys[:, None] ** 2
    field = 1.0 - strength * np.clip(r2, 0, 1)
    return np.clip(img.astype(np.float32) * field, 0, 255).astype(np.uint8)


def shadow(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    kind = random.random()
    if kind < 0.5:
        x0 = random.randint(0, w)
        x1 = random.randint(0, w)
        poly = np.array([[x0, 0], [x1, h], [w if random.random() < 0.5 else 0, h], [w if x0 > w / 2 else 0, 0]], np.int32)
        cv2.fillPoly(mask, [poly], 1.0)
    else:
        cx, cy = random.randint(0, w), random.randint(0, h)
        rad = int(_rand(0.3, 1.0) * max(h, w))
        cv2.circle(mask, (cx, cy), rad, 1.0, -1)
    k = int(max(h, w) * 0.15) | 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    field = 1.0 - strength * mask
    return np.clip(img.astype(np.float32) * field, 0, 255).astype(np.uint8)


def paper_texture(img: np.ndarray, strength: float) -> np.ndarray:
    h, w = img.shape[:2]
    small = np.random.normal(0, 1, (max(2, h // 8), max(2, w // 8))).astype(np.float32)
    tex = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    tex = cv2.GaussianBlur(tex, (0, 0), 2)
    tex = tex / (np.abs(tex).max() + 1e-6)
    out = img.astype(np.float32) + strength * 40 * tex * (img.astype(np.float32) / 255.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg(img: np.ndarray, quality: int) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        return img
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def downscale_upscale(img: np.ndarray, factor: float) -> np.ndarray:
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(8, int(w / factor)), max(8, int(h / factor))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


class PhotoAugment:
    """Composable randomised augmentation."""

    def __init__(self, strength: float = 0.5, geometry: bool = True, seed: Optional[int] = None, xsqueeze: float = 0.0):
        self.s = float(max(0.0, min(1.0, strength)))
        self.geometry = geometry
        self.xsqueeze = float(xsqueeze)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def _p(self, base: float) -> bool:
        return random.random() < base * self.s

    def __call__(self, img: np.ndarray) -> np.ndarray:
        s = self.s
        if s <= 0:
            return img
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # horizontal squeeze, so note spacing does not decide a note's value
        if self.xsqueeze > 0 and random.random() < self.xsqueeze:
            f = _rand(0.55, 1.1)
            img = cv2.resize(img, (max(8, int(round(img.shape[1] * f))), img.shape[0]),
                             interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR)

        if self._p(0.3):
            img = morph_ink(img, grow=random.random() < 0.5)

        # geometry moves pixels: off when boxes must stay valid
        if self.geometry:
            if self._p(0.7):
                img = random_pad_crop(img, 0.12 * s)
            if self._p(0.4):
                img = scale_jitter(img, 0.12 * s)
            if self._p(0.6):
                img = rotate(img, _rand(-2.5, 2.5) * s)
            if self._p(0.4):
                img = perspective(img, 0.03 * s)
            if self._p(0.3):
                img = elastic_wave(img, amp=_rand(0.5, 3.0) * s, period=_rand(300, 1200))

        if self._p(0.5):
            img = illumination_gradient(img, _rand(0.1, 0.45) * s)
        if self._p(0.3):
            img = vignette(img, _rand(0.1, 0.4) * s)
        if self._p(0.3):
            img = shadow(img, _rand(0.15, 0.5) * s)
        if self._p(0.5):
            img = brightness_contrast(img, alpha=_rand(0.75, 1.15), beta=_rand(-25, 25) * s)
        if self._p(0.3):
            img = gamma(img, _rand(0.7, 1.5))
        if self._p(0.4):
            img = paper_texture(img, _rand(0.3, 1.0) * s)

        r = random.random()
        if r < 0.45 * s:
            img = gaussian_blur(img, _rand(0.4, 1.8) * s)
        elif r < 0.6 * s:
            img = motion_blur(img, int(_rand(3, 9) * s) + 1)
        elif r < 0.7 * s:
            img = downscale_upscale(img, _rand(1.3, 2.2))

        if self._p(0.5):
            img = gaussian_noise(img, _rand(2, 14) * s)
        if self._p(0.2):
            img = salt_pepper(img, _rand(0.0005, 0.004) * s)
        if self._p(0.4):
            img = jpeg(img, int(_rand(35, 90)))
        return img


def preview_grid(img: np.ndarray, strength: float, n: int = 6) -> np.ndarray:
    aug = PhotoAugment(strength)
    rows = [img]
    for _ in range(n):
        a = aug(img)
        a = cv2.resize(a, (img.shape[1], img.shape[0]))
        rows.append(a)
    return np.vstack(rows)
