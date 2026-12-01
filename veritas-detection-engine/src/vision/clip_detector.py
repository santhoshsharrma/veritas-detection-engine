"""CLIP-feature detector: frozen CLIP ViT-L/14 image embedding + logistic-regression head.

Frozen foundation-model features with a linear probe generalise to unseen generators far better
than a small CNN trained on 32x32 images. Do NOT run src/vision/preprocess.to_training_domain
before this detector: CLIP expects natural-resolution input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

CLIP_NAME = "openai/clip-vit-large-patch14"
HEAD_KEYS = ("mean", "std", "coef", "intercept")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def load_head(path: str | Path) -> dict:
    data = np.load(path)
    return {k: data[k] for k in HEAD_KEYS}


def score_features(feats: np.ndarray, head: dict) -> np.ndarray:
    """P(AI) from raw CLIP features. `head` holds mean, std, coef, intercept."""
    z = (l2_normalize(feats) - head["mean"]) / head["std"]
    intercept = float(np.asarray(head["intercept"]).reshape(-1)[0])
    logits = z @ np.asarray(head["coef"]).reshape(-1) + intercept
    return 1.0 / (1.0 + np.exp(-logits))


class CLIPDetector:
    """head_path=None gives a feature extractor only (used by training)."""

    def __init__(self, head_path: str | Path | None = None, device: str | None = None):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel

        self.head = load_head(head_path) if head_path else None
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_NAME)
        self.model = CLIPModel.from_pretrained(CLIP_NAME).to(self.device).eval()
        self._torch = torch

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        batch = self.processor(images=[i.convert("RGB") for i in images], return_tensors="pt")
        pixels = batch["pixel_values"].to(self.device)
        with self._torch.no_grad():
            pooled = self.model.vision_model(pixel_values=pixels).pooler_output
            feats = self.model.visual_projection(pooled)
        return feats.float().cpu().numpy()

    def predict_ai_probability(self, image: Image.Image) -> float:
        if self.head is None:
            raise RuntimeError("CLIPDetector was created without a trained head.")
        return float(score_features(self.embed([image]), self.head)[0])