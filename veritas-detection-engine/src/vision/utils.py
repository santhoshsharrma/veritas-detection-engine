"""Image preprocessing shared by training/evaluation and serving.

The detector was trained on CIFAKE: 32x32 JPEGs saved at quality 75, upscaled to the
backbone's 224x224 input. Serving must reproduce that exactly, so every image (any size,
any format) is first shrunk to 32x32 and passed through a JPEG quality-75 round trip. That also
removes file format (PNG vs JPEG) as a shortcut, which GenImage-style data would otherwise leak.
"""

import io

import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CIFAKE_SIZE = 32
JPEG_QUALITY = 75


def to_cifake_style(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize((CIFAKE_SIZE, CIFAKE_SIZE), Image.BICUBIC)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def upscale_bilinear(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear upscale of an (H, W, C) float array. Same convention as
    torch.nn.functional.interpolate(mode="bilinear", align_corners=False), which training used."""

    def coords(n_in: int, n_out: int):
        src = np.clip((np.arange(n_out) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        i0 = np.floor(src).astype(int)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0).astype(np.float32)

    y0, y1, wy = coords(arr.shape[0], size)
    x0, x1, wx = coords(arr.shape[1], size)
    wx = wx[None, :, None]
    wy = wy[:, None, None]
    top = arr[y0][:, x0] * (1 - wx) + arr[y0][:, x1] * wx
    bottom = arr[y1][:, x0] * (1 - wx) + arr[y1][:, x1] * wx
    return top * (1 - wy) + bottom * wy


def preprocess(image: Image.Image, size: int = 224) -> np.ndarray:
    """PIL image -> normalised NCHW float32 array of shape (1, 3, size, size)."""
    arr = np.asarray(to_cifake_style(image), dtype=np.float32) / 255.0
    arr = (upscale_bilinear(arr, size) - MEAN) / STD
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)
