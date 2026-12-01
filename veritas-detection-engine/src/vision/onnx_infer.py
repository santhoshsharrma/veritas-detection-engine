import numpy as np
from PIL import Image

from src.vision.utils import preprocess


class ImageArtifactDetector:
    def __init__(self, session, size: int = 224):
        self.session = session
        self.size = size
        self.input_name = session.get_inputs()[0].name

    @classmethod
    def from_path(cls, onnx_path: str, size: int = 224) -> "ImageArtifactDetector":
        import onnxruntime as ort

        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        return cls(session, size)

    def predict_ai_probability(self, image: Image.Image) -> float:
        logits = self.session.run(None, {self.input_name: preprocess(image, self.size)})[0][0]
        exp = np.exp(logits - logits.max())
        return float((exp / exp.sum())[1])  # class 1 = AI-generated
