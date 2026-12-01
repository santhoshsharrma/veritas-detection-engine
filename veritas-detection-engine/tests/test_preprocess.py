import numpy as np
from PIL import Image

from src.vision.utils import preprocess, to_cifake_style, upscale_bilinear


def _img(size=(300, 200), mode="RGB"):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(data).convert(mode)


def test_output_shape_and_dtype_for_any_size():
    for size in [(10, 10), (300, 200), (1024, 1024)]:
        out = preprocess(_img(size))
        assert out.shape == (1, 3, 224, 224) and out.dtype == np.float32


def test_handles_other_color_modes():
    for mode in ["L", "RGBA", "P"]:
        assert preprocess(_img(mode=mode)).shape == (1, 3, 224, 224)


def test_cifake_style_is_32x32_rgb():
    out = to_cifake_style(_img())
    assert out.size == (32, 32) and out.mode == "RGB"


def test_upscale_matches_pil_bilinear():
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    ours = upscale_bilinear(arr.astype(np.float32), 224)
    pil = np.asarray(Image.fromarray(arr).resize((224, 224), Image.BILINEAR), dtype=np.float32)
    assert np.abs(ours - pil).max() <= 1.0  # PIL rounds to uint8
