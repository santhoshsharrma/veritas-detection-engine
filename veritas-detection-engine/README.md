# Veritas: Agentic Multi-Modal AI-Content Detection

A compound AI system that combines CNN-based visual artifact detection with text signals
and a LangGraph agent that produces an explainable authenticity report.

> **Status:** early development. See [docs/ROADMAP.md](docs/ROADMAP.md) and [DATA.md](DATA.md).

## Results so far (image detector)
EfficientNet-B0, trained on CIFAKE only (one generator: Stable Diffusion v1.4).

| Test | AUC |
|---|---|
| CIFAKE test (same source as training) | 0.998 (accuracy 98.4%, false-positive rate 1.7%) |
| GenImage Stable Diffusion (same generator, different pipeline) | 0.854 |
| GenImage Midjourney (unseen generator) | 0.600 |
| GenImage BigGAN (unseen generator) | 0.510 (chance level) |

GenImage images are shrunk to 32x32 and JPEG-encoded (quality 75) like CIFAKE so file format
cannot leak the label. The model flagged 12.4% of GenImage real photos as AI; this is inflated by
the shift from natively tiny CIFAR-10 images to downscaled photos. A single-generator detector
does not generalise, which motivates the multi-signal design.

## Model weights
Weights are not in git. Place `image_artifact.onnx` (and `image_artifact.onnx.data`, which must
stay next to it) in `weights/`. Without them the API still starts; `/v1/analyze/image` returns 503.

## Run
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn src.api.main:app --reload
```
Interactive docs: http://localhost:8000/docs

```bash
curl -X POST localhost:8000/v1/analyze/image -F "file=@photo.jpg"
```

## Tests
```bash
ruff check . && pytest
```
