import numpy as np
from PIL import Image

from src.vision.onnx_infer import ImageArtifactDetector


class FakeSession:
    def __init__(self, logits):
        self.logits, self.last_input = logits, None

    def get_inputs(self):
        return [type("I", (), {"name": "input"})()]

    def run(self, _, feed):
        self.last_input = feed["input"]
        return [np.array([self.logits], dtype=np.float32)]


def test_probability_is_softmax_of_class_1():
    session = FakeSession([0.0, 2.0])
    det = ImageArtifactDetector(session)
    p = det.predict_ai_probability(Image.new("RGB", (64, 64), "gray"))
    assert abs(p - 1 / (1 + np.exp(-2))) < 1e-6
    assert session.last_input.shape == (1, 3, 224, 224)
