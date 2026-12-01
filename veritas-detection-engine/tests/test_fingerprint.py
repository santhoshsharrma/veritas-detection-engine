import io

import numpy as np
from PIL import Image

from src.database.fingerprint import FINGERPRINT_DIM, MAX_DISTANCE, image_fingerprint


def _photo_like(seed: int, size: int = 256) -> Image.Image:
    rng = np.random.default_rng(seed)
    coarse = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))
    return coarse.resize((size, size), Image.BICUBIC)


def _distance(a, b) -> float:
    return 1.0 - float(np.dot(a, b))


def test_fingerprint_is_a_unit_vector_of_the_expected_size():
    fp = image_fingerprint(_photo_like(1))
    assert fp.shape == (FINGERPRINT_DIM,) and fp.dtype == np.float32
    assert abs(float(np.linalg.norm(fp)) - 1.0) < 1e-5


def test_same_picture_recompressed_or_resized_is_within_the_cache_distance():
    original = _photo_like(1)
    buf = io.BytesIO()
    original.save(buf, format="JPEG", quality=50)
    buf.seek(0)
    variants = [Image.open(buf), original.resize((128, 128)), original.resize((384, 384))]
    for variant in variants:
        assert _distance(image_fingerprint(original), image_fingerprint(variant)) < MAX_DISTANCE


def test_different_pictures_are_far_apart():
    assert (
        _distance(image_fingerprint(_photo_like(1)), image_fingerprint(_photo_like(2)))
        > 10 * MAX_DISTANCE
    )


def test_flat_image_is_not_fingerprinted():
    assert image_fingerprint(Image.new("RGB", (64, 64), "red")) is None
