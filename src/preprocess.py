"""Image preprocessing: grayscale, Otsu binarization, invert (ink = foreground)."""

import cv2
import numpy as np


def preprocess_baseline(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # invert so ink is white (255) and the background black (0)
    inverted = cv2.bitwise_not(binary)
    return inverted


def preprocess(image_path: str, iteration: int = 0) -> np.ndarray:
    return preprocess_baseline(image_path)
