"""Put an arbitrary upload into the domain the detector was trained and evaluated on.

CIFAKE / the GenImage evaluation used 32x32 JPEG (quality 75) images upscaled to the model's input
size. A full-resolution upload fed straight to the model is a different distribution, so its score
means nothing. Keep this identical to the downscale step used in the GenImage evaluation.
"""

import io

from PIL import Image

TRAIN_SIZE = 32
TRAIN_JPEG_QUALITY = 75


def to_training_domain(image: Image.Image) -> Image.Image:
    small = image.convert("RGB").resize((TRAIN_SIZE, TRAIN_SIZE), Image.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="JPEG", quality=TRAIN_JPEG_QUALITY)
    buf.seek(0)
    return Image.open(buf).convert("RGB")
