# Veritas: Agentic Multi-Modal AI-Content Detection

A compound AI system that combines CNN-based visual artifact detection with text signals
and a LangGraph agent that produces an explainable authenticity report.

> **Status:** working prototype (image detector, agent, cache, Docker, demo page). Chrome extension,
> video detection and multi-generator training are future work: see [docs/ROADMAP.md](docs/ROADMAP.md).
> Data sources: [DATA.md](DATA.md).

## Architecture
```mermaid
flowchart LR
    U["Image and/or text"] --> API["FastAPI: POST /v1/analyze"]
    API --> FP["Image fingerprint"]
    FP --> C{"pgvector cache hit?"}
    C -- yes --> REP["Authenticity report"]
    C -- no --> CNN["EfficientNet-B0 (ONNX, CPU)"]
    API --> T["Text burstiness"]
    CNN --> F["Rule-based fusion"]
    T --> F
    F --> L["Local LLM explanation (template fallback)"]
    L --> REP
    REP --> DB[("PostgreSQL + pgvector")]
```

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

## How the agent decides
`POST /v1/analyze` accepts an image, text, or both and returns one authenticity report.

```
route -> [text signals] -> fuse (deterministic rules) -> explain (LLM, template fallback)
```

- **The verdict is rule-based, not LLM-generated.** Fusion weights the image detector (0.75)
  and a text burstiness heuristic (0.25), caps confidence when only one signal exists, and returns
  `uncertain` when the signals strongly disagree or when only text is available. A low image score
  alone also yields `uncertain`: in the GenImage evaluation the detector missed most Midjourney
  and BigGAN images, so "nothing detected" does not mean "human-made".
- **The LLM only explains.** A local model (Ollama) rephrases the facts into a short explanation.
  If it is unavailable or returns something unusable, a deterministic template is used, and the
  response says which one produced the text (`explained_by`).
- **Limitations:** weights and thresholds are hand-set and not yet calibrated; there is no
  evaluation yet showing that fusion improves on the image detector alone. That needs a paired
  image-and-text test set, which is future work.

## Report cache (PostgreSQL + pgvector)
Repeat uploads skip the CNN and the slow LLM call. Each image gets a 256-dimensional perceptual
fingerprint (16x16 grayscale thumbnail, mean-subtracted, L2-normalised); a stored report is reused
when the text matches, the pipeline version matches (`image_model.name`), and the cosine distance
is at most 0.0005 (strict on purpose: similar-composition images can be closer than 0.003). On a small check (300 CIFAKE images) re-saving and resizing the same picture moved the
fingerprint by under 0.001 and the closest different pair was 0.0065, but synthetic images with a
similar layout came closer than 0.003, so the threshold was tightened. Treat near-duplicate
matching as best-effort. Crops and edited versions are intentionally not matched. Responses served
from the cache carry `served_from_cache: true`. If the database is down the API simply runs
without the cache.

## Model weights
Weights are not in git. Download them from the GitHub Release (replace the URL with this repo's):
```bash
python scripts/download_weights.py --base-url https://github.com/<user>/veritas-detection-engine/releases/download/v0.1.0
```
This puts `image_artifact.onnx` and `image_artifact.onnx.data` (which must stay together) in
`weights/`. Without them the API still starts; image analysis returns 503.

## Run with Docker (API + PostgreSQL/pgvector)
```bash
cp .env.example .env        # then set POSTGRES_PASSWORD
docker compose up --build
```
Then open http://localhost:8000/ for the demo page. The Docker setup reaches Ollama on the host
(`host.docker.internal:11434`); if it cannot, explanations fall back to the template.

## Run locally
```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-dev.txt
ollama pull llama3.2:3b        # optional; without Ollama the template explanation is used
uvicorn src.api.main:app --reload
```
Demo page: http://localhost:8000/ | Interactive API docs: http://localhost:8000/docs

```bash
curl -X POST localhost:8000/v1/analyze -F "file=@photo.jpg" -F "text=Some text to analyse."
```

## Tests
```bash
ruff check . && pytest
```

## Future work
Multi-generator training with held-out-generator evaluation, a paired image-and-text test set to
measure whether fusion beats the image detector alone, a perplexity signal, a Chrome extension and
a temporal video detector. See [docs/ROADMAP.md](docs/ROADMAP.md).
