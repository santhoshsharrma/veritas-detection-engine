from PIL import Image

from src.vision.preprocess import TRAIN_SIZE, to_training_domain


def test_large_rgba_upload_becomes_a_small_rgb_image():
    out = to_training_domain(Image.new("RGBA", (1024, 1536), (10, 20, 30, 255)))
    assert out.size == (TRAIN_SIZE, TRAIN_SIZE) and out.mode == "RGB"
