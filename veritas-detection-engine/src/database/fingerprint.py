"""Perceptual fingerprint for near-duplicate image detection.

A 16x16 grayscale thumbnail, mean-subtracted and L2-normalised, so cosine distance ignores
brightness offsets and is tiny for the same picture re-saved, recompressed or resized.
Measured on 300 CIFAKE images (upscaled to 256 px): re-JPEG at quality 50, 0.5x and 1.5x
resizes all stayed below 0.001 cosine distance; the closest pair of DIFFERENT images was 0.0065.
It does not match crops or edits, by design.
"""

import numpy as np
from PIL import Image

FINGERPRINT_DIM = 256
# Cache match threshold (cosine distance). Deliberately strict: a false match returns another
# image's verdict. Plain-background / similar-composition images (studio portraits, product
# shots) land within 0.003 of each other, so 0.003 was unsafe.
MAX_DISTANCE = 0.0005
_GRID = 16
_MIN_NORM = 16.0  # images with (almost) no structure, e.g. a flat colour, are not fingerprinted


def image_fingerprint(image: Image.Image) -> np.ndarray | None:
    thumb = image.convert("L").resize((_GRID, _GRID), Image.BOX)
    vec = np.asarray(thumb, dtype=np.float32).ravel()
    vec = vec - vec.mean()
    norm = float(np.linalg.norm(vec))
    if norm < _MIN_NORM:
        return None
    return (vec / norm).astype(np.float32)
