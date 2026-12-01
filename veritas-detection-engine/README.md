# VERITAS Detection Engine

**Local-first AI-generated image analysis with selectable EfficientNet-B0 and CLIP detectors, a FastAPI service, and an explainable analysis workflow.**

VERITAS is a research prototype for examining whether an image may be AI-generated. It exposes two image-detection pipelines through one API:

- **EfficientNet-B0**, exported to ONNX and served with ONNX Runtime.
- **CLIP ViT-L/14 with a trained classification head**, using a pretrained CLIP image encoder and the project-specific head in `weights/clip_head.npz`.

The application also contains text-derived signals, deterministic signal fusion, a LangGraph workflow, optional Ollama-based explanations, and an optional PostgreSQL/pgvector report cache.

> **Research status:** VERITAS is experimental. Results are dataset- and evaluation-specific. The current evidence does not establish reliable detection across arbitrary or unseen image generators. A model probability is not proof of an image's origin.

---

## Contents

- [What is implemented](#what-is-implemented)
- [Architecture](#architecture)
- [Results and what they mean](#results-and-what-they-mean)
- [Requirements](#requirements)
- [Get the code](#get-the-code)
- [Install and configure](#install-and-configure)
- [Obtain model weights](#obtain-model-weights)
- [Run VERITAS](#run-veritas)
- [Use the API](#use-the-api)
- [Choose a detector](#choose-a-detector)
- [Run with Docker](#run-with-docker)
- [Data, training, and evaluation](#data-training-and-evaluation)
- [Tests](#tests)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Known limitations and next experiments](#known-limitations-and-next-experiments)

## What is implemented

| Component | Implementation | Current state |
|---|---|---|
| Image detector 1 | EfficientNet-B0, exported to ONNX | Implemented; CIFAKE result recorded |
| Image detector 2 | CLIP ViT-L/14 + trained classification head | Implemented; limited in-distribution result recorded |
| Detector selection | `VERITAS_DETECTOR` environment variable | Implemented; `clip` selects CLIP, default selects ONNX |
| API | FastAPI | Implemented; local inference tested |
| Web interface | Static page served by the API at `/` | Present in the repository |
| Text signal | Burstiness-based heuristic | Implemented; heuristic only |
| Agent workflow | LangGraph with deterministic fusion | Implemented |
| Explanation | Optional Ollama explanation with template fallback | Implemented |
| Report cache | PostgreSQL + pgvector, image fingerprint and pipeline version | Implemented; API can run without the cache |
| Automated tests | Pytest | Latest recorded run: 50 passed |
| Linting | Ruff | Latest recorded run: all checks passed |

The two image detectors are **selectable alternatives**. They are not currently combined into a validated two-model ensemble. The agent's image/text fusion is a separate mechanism; its weights have not been validated on a paired multimodal benchmark.

## Architecture

```mermaid
flowchart TD
    U[Image and/or text] --> API[FastAPI]
    API --> CACHE[Image fingerprint and report cache]
    CACHE -->|Cache hit| REPORT[Analysis report]
    CACHE -->|Cache miss or unavailable| DETECT{Selected image detector}
    DETECT -->|Default| E[EfficientNet-B0 ONNX]
    DETECT -->|VERITAS_DETECTOR=clip| C[CLIP ViT-L/14 + trained head]
    API --> T[Text burstiness signal]
    E --> F[Deterministic signal fusion]
    C --> F
    T --> F
    F --> G[LangGraph workflow]
    G --> L[Ollama explanation, when available]
    G --> TF[Template explanation fallback]
    L --> REPORT
    TF --> REPORT
    REPORT --> DB[(PostgreSQL + pgvector, optional)]
```

The image fingerprint/cache path is an optimisation, not part of model classification. If PostgreSQL is unavailable, the API is designed to continue without cached reports.

## Results and what they mean

The results below come from separate experiments. They are **not a direct head-to-head comparison** because the datasets, sample sizes, and evaluation setups differ.

### 1. EfficientNet-B0 — CIFAKE

Recorded test metrics:

| Metric | Result |
|---|---:|
| Test examples | 20,000 |
| Accuracy | 98.365% |
| Precision | 98.302% |
| Recall | 98.430% |
| F1-score | 98.366% |
| False-positive rate | 1.70% |
| ROC-AUC | 0.99850 |
| Expected calibration error | 0.00472 |

Confusion matrix:

| | Predicted AI | Predicted real |
|---|---:|---:|
| Actual AI | 9,843 | 157 |
| Actual real | 170 | 9,830 |

The model was trained on CIFAKE, whose AI-generated training images come from Stable Diffusion v1.4. These figures describe the recorded CIFAKE test experiment; they should not be read as performance on every image generator.

**Local-data note:** the current local `data/cifake` copy is incomplete: it has `train/REAL`, `train/FAKE`, and `test/FAKE`, but no `test/REAL`. Its `data/manifest.csv` therefore does not represent the complete 20,000-example test run above. The recorded result is retained in `results/cifake_baseline.json`, but the current local dataset copy cannot independently reproduce that result as-is.

### 2. CLIP ViT-L/14 classification head — CIFAKE

| Metric | Result |
|---|---:|
| Training images | 480 |
| Test images | 120 |
| Accuracy | 90.0% |
| ROC-AUC | 0.9508 |
| Unreadable images skipped | 0 |

This was a limited, single-generator, in-distribution experiment. It does **not** establish generalisation to unseen generators. See `results/clip_logo.json`.

### 3. Preliminary GenImage zero-shot result

An exploratory result is stored in `results/genimage_zero_shot.json`:

| Generator group | Recall at threshold 0.5 | AUC versus real images |
|---|---:|---:|
| Stable Diffusion (`sd`) | 64.9% | 0.8543 |
| Midjourney (`mj`) | 23.8% | 0.6004 |
| GAN (`gan`) | 14.6% | 0.5104 |

Other values recorded in that file:

- Real-image false-positive rate at threshold 0.5: **12.45%**.
- Mean predicted AI probability for real images: **0.1412**.

These results show a large performance drop across generator groups, particularly for the GAN group. They are retained as **preliminary, provenance-unverified results**: the evaluation script, exact dataset subset, manifest, and model identity that produced this JSON have not been found in the current repository. Do not describe this as a reproducible GenImage benchmark or attribute it to the trained CLIP head or EfficientNet until the original run is recovered.

### Reading the results correctly

- High CIFAKE performance is evidence of performance on that evaluation distribution, not universal AI-image detection.
- The CLIP head's 90% accuracy comes from only 120 test images and one AI generator.
- The preliminary GenImage figures suggest poor transfer to some generator families.
- A predicted probability is a model score. It is not necessarily calibrated on a new generator or image domain.
- A `likely_real` or low-AI result means the detector did not find strong AI signals; it does not prove the image is human-made.

## Requirements

Recommended setup:

- Windows 10/11, Linux, or macOS.
- Python **3.11** (the Docker image uses Python 3.11; the recorded local test run used Python 3.13.7).
- Git.
- A virtual environment.
- Model files described in [Obtain model weights](#obtain-model-weights).

Optional services:

- Docker Desktop / Docker Engine for the containerised API and PostgreSQL service.
- Ollama and a locally available model for LLM-generated explanations. The template fallback is used when Ollama is unavailable.
- PostgreSQL with pgvector if you want report caching. The API can run without the cache.

**CLIP dependencies:** the current `requirements.txt` declares the API/ONNX dependencies but does not declare `torch` or `transformers`, which the CLIP pipeline imports. Install a PyTorch build appropriate for your machine and install Transformers before selecting CLIP. Do not assume the ONNX-only dependency set is sufficient for CLIP.

## Get the code

```powershell
git clone https://github.com/santhoshsharrma/veritas-detection-engine.git
cd veritas-detection-engine
```

Run all subsequent commands from the repository root — the directory containing `pyproject.toml`, `requirements.txt`, `src/`, and `scripts/`.

## Install and configure

### 1. Create a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation for the current session, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install the project dependencies

```powershell
pip install -r requirements-dev.txt
```

For the CLIP detector, install the matching PyTorch build for your platform from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install Transformers:

```powershell
pip install transformers
```

Verify the imports before selecting CLIP:

```powershell
python -c "import torch, transformers; print('torch', torch.__version__); print('transformers', transformers.__version__); print('CUDA available:', torch.cuda.is_available())"
```

The first CLIP run may download the `openai/clip-vit-large-patch14` backbone from Hugging Face. Allow time and disk space for that download. A local GPU is optional; CPU inference is possible but may be slower.

### 3. Create the local environment file

```powershell
Copy-Item .env.example .env
```

Open `.env.example` and `.env`. Fill in only the values required by the features you intend to run. For Docker Compose, the current `docker-compose.yml` requires these database variables:

```dotenv
POSTGRES_USER=veritas
POSTGRES_PASSWORD=replace_with_a_strong_local_password
POSTGRES_DB=veritas
```

Use a real, unique local password. Do not commit `.env`, paste it into issues, or include secrets in screenshots. `.env` is ignored by Git.

For a local run without PostgreSQL, start the API directly. The application is designed to run without the report cache when the database is unavailable.

## Obtain model weights

Model weights are deliberately excluded from Git. A fresh clone does not contain the trained project weights until you download or copy them into `weights/`.

The expected files are:

| File | Used by | Required for |
|---|---|---|
| `weights/image_artifact.onnx` | EfficientNet-B0 ONNX graph | ONNX detector |
| `weights/image_artifact.onnx.data` | ONNX external tensor data | ONNX detector; keep beside the `.onnx` file |
| `weights/clip_head.npz` | Trained CLIP classification head | CLIP detector |

Create the directory if it does not exist:

```powershell
New-Item -ItemType Directory -Force .\weights | Out-Null
```

### EfficientNet ONNX weights

The repository includes `scripts/download_weights.py`. When a GitHub Release containing the ONNX assets has been published, use the release tag in the base URL:

```powershell
python scripts/download_weights.py --base-url https://github.com/santhoshsharrma/veritas-detection-engine/releases/download/<release-tag>
```

Replace `<release-tag>` with the actual tag. The ONNX graph and its `.data` file must remain together in `weights/`.

### CLIP head

Place the matching `clip_head.npz` release asset at:

```text
weights/clip_head.npz
```

The pretrained CLIP backbone is not the same file as this head. Transformers loads the backbone `openai/clip-vit-large-patch14` separately, normally on first use.

**Release-maintainer note:** before announcing a fresh-clone installation as fully reproducible, publish all three project-specific weight files as release assets and verify the download script retrieves every required file. Do not put large weights or training datasets into ordinary Git commits.

### Check the weights

```powershell
Get-ChildItem .\weights | Select-Object Name, Length
```

Expected filenames:

```text
clip_head.npz
image_artifact.onnx
image_artifact.onnx.data
```

## Run VERITAS

Start from the repository root with the virtual environment activated and the required weights in place.

### Default: EfficientNet-B0 through ONNX Runtime

```powershell
Remove-Item Env:VERITAS_DETECTOR -ErrorAction SilentlyContinue
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Open:

- Web interface: <http://127.0.0.1:8000/>
- Interactive API documentation: <http://127.0.0.1:8000/docs>

### CLIP detector

In the same terminal, stop the running server with `Ctrl+C`, then:

```powershell
$env:VERITAS_DETECTOR = "clip"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

The server loads the CLIP backbone and the trained head during startup or first detector initialisation, depending on the current implementation. The first run can be slower because model files may need to download.

To switch back to ONNX, stop the server and remove the variable:

```powershell
Remove-Item Env:VERITAS_DETECTOR -ErrorAction SilentlyContinue
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

The environment variable is process-local. Setting it in one PowerShell window does not change an already-running server in another window.

## Use the API

The most reliable way to inspect the exact request fields and response schemas for the checked-out revision is the interactive OpenAPI page:

<http://127.0.0.1:8000/docs>

The application includes an image-specific analysis route at `POST /v1/analyze/image` and a multimodal analysis route at `POST /v1/analyze`.

### Analyse an image

With the API running, use Swagger:

1. Open `http://127.0.0.1:8000/docs`.
2. Expand `POST /v1/analyze/image`.
3. Select **Try it out**.
4. Upload an image using the request field shown by the schema.
5. Select **Execute**.

The image response includes fields such as:

```json
{
  "ai_probability": 0.9587,
  "label": "likely_ai",
  "threshold": 0.5,
  "detector": "clip-vit-l14-probe",
  "note": "Model estimate, not proof of image origin."
}
```

The values above illustrate the response structure; they are not a fixed result. Actual output depends on the uploaded image, selected detector, and current model weights.

If the upload field is named `file` in the OpenAPI schema, the equivalent PowerShell request is:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/v1/analyze/image" `
  -F "file=@C:\path\to\image.jpg"
```

Replace the path with an image on your machine. If the schema in `/docs` shows a different multipart field name, use that exact name.

### Analyse image and text together

The multimodal endpoint is `POST /v1/analyze`. Its form fields and response schema are defined in `/docs`. The original application interface accepts an image, text, or both. Use the endpoint's Swagger form as the source of truth for the checked-out code revision.

## How the analysis works

### Image detector

The API selects one image detector:

- Default: EfficientNet-B0 through ONNX Runtime.
- `VERITAS_DETECTOR=clip`: CLIP ViT-L/14 feature extraction plus the trained project head.

The two paths use different preprocessing. Do not reuse the CNN's training-domain preprocessing for CLIP.

### Text signal and fusion

The text path uses a burstiness-based heuristic. The existing fusion logic uses hand-set weights (image 0.75, text 0.25), caps confidence in limited-evidence cases, and can return an uncertain assessment when evidence is insufficient or signals disagree. These weights have not been established as optimal through a paired multimodal benchmark.

### Explanation

The LangGraph workflow can call a local Ollama model to explain the analysis. If Ollama is unavailable or its output is unusable, the application uses a deterministic template fallback. The explanation layer does not independently decide whether an image is AI-generated; the verdict comes from the system's analysis and fusion logic.

## Run with Docker

Docker Compose starts the API and a PostgreSQL/pgvector service.

1. Install and start Docker Desktop (Windows) or Docker Engine (Linux).
2. Create `.env` from `.env.example` and set `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`.
3. Put the required model files in the local `weights/` directory. Compose mounts this directory into `/app/weights` as read-only.
4. From the repository root, run:

```powershell
docker compose up --build
```

Open <http://localhost:8000/> and <http://localhost:8000/docs>.

Stop the services with:

```powershell
docker compose down
```

To remove the PostgreSQL volume and its stored data as well:

```powershell
docker compose down -v
```

**Important Docker/CLIP limitation:** the current Dockerfile installs `requirements.txt`, copies `src/` and `configs/`, and does not install PyTorch or Transformers. The current `requirements.txt` also does not declare those CLIP dependencies. Therefore the existing Docker image should be treated as the ONNX/API container until the CLIP runtime dependencies are added and the image is tested with `VERITAS_DETECTOR=clip`. The local CLIP setup described above is separate from this Docker limitation.

The Compose file also points Ollama to `host.docker.internal:11434`. If Ollama is not running on the host, the explanation fallback should be used.

## Data, training, and evaluation

Datasets are not included in Git. Keep downloaded datasets under `data/` and do not commit them.

### Build a CIFAKE manifest

The manifest builder expects a CIFAKE layout like:

```text
data/cifake/
├── train/
│   ├── REAL/
│   └── FAKE/
└── test/
    ├── REAL/
    └── FAKE/
```

Run:

```powershell
python scripts/make_manifest.py `
  --root data/cifake `
  --out data/cifake_manifest.csv
```

The script maps `REAL` to label `0` and `FAKE` to label `1`. The manifest contains `image_path`, `label`, `source_generator`, and `split`. Its default image-size check samples up to 500 images. Add `--absolute` if absolute image paths are required.

**Do not use the incomplete local CIFAKE folder currently described in this README as a complete evaluation dataset.** It is missing `test/REAL`; obtain the complete dataset before attempting to reproduce the recorded CIFAKE test metrics.

### Build a GenImage manifest

The manifest builder supports the documented layout:

```text
data/genimage/
├── Stable-Diffusion-v1-4/
│   ├── train/
│   │   ├── ai/
│   │   └── nature/
│   └── val/
│       ├── ai/
│       └── nature/
└── Midjourney/
    └── ...
```

Run:

```powershell
python scripts/make_manifest.py `
  --layout genimage `
  --root data/genimage `
  --out data/genimage_manifest.csv
```

The script maps `ai` to label `1` and `nature` to label `0`. In the current manifest builder, `val` is written as `test`. Review the generated counts and source names before using a manifest for an experiment. A manifest alone does not define a scientifically valid split; ensure that generator and real-image sources are separated according to the evaluation protocol.

### Training and evaluation assets

The repository includes:

- `notebooks/02_cifake_baseline.ipynb` — CIFAKE baseline training, validation, test evaluation, and ONNX export workflow designed for a Kaggle/Colab GPU environment.
- `scripts/make_manifest.py` — manifest generation for CIFAKE and GenImage directory layouts.
- `scripts/train_baseline.py` — baseline training entry-point file; inspect its CLI options before running.
- `scripts/train_clip.py` — CLIP-head training entry-point file; inspect its CLI options before running.
- `results/cifake_baseline.json` — recorded EfficientNet CIFAKE metrics.
- `results/clip_logo.json` — recorded CLIP-head metrics.
- `results/genimage_zero_shot.json` — preliminary GenImage result with unverified provenance.

The notebook's CIFAKE workflow uses the official training split, carves validation data from training data, evaluates on the test split, and exports an ONNX model. The actual recorded result and the local incomplete dataset should not be conflated.

For a new experiment, record at minimum: dataset/version, image counts per class and generator, exact split protocol, model/checkpoint identity, preprocessing, threshold-selection method, metrics, and random seed. Do not tune a threshold on the final test set.

## Tests

Run from the repository root with the virtual environment active:

```powershell
ruff check .
pytest
```

Latest recorded local verification:

```text
Ruff: All checks passed
Pytest: 50 passed
```

These are software tests, not evidence that the detector generalises to unseen generators.

## Troubleshooting

| Symptom | Likely cause | What to check |
|---|---|---|
| Image analysis returns `503` or reports missing weights | Model files are absent | Confirm the required files exist in `weights/` and the ONNX `.onnx` and `.onnx.data` files are together |
| `ModuleNotFoundError: torch` | CLIP dependencies are not installed in the active environment | Activate `.venv`; install a compatible PyTorch build |
| `ModuleNotFoundError: transformers` | Transformers is not installed | Run `pip install transformers` in the active environment |
| CLIP processor warns about torchvision | Optional torchvision-backed processor is unavailable | Check the warning and inference result; the PIL processor fallback may be used by the installed Transformers version |
| CLIP model downloads on first run | Backbone is not cached locally | Ensure internet access for the first load and allow disk space for the model cache |
| PostgreSQL connection fails | Database is not running or its settings are wrong | Start Compose or run without the cache; verify `POSTGRES_*` settings |
| Ollama explanation is unavailable | Ollama is stopped, model is missing, or container cannot reach host Ollama | Start Ollama and pull the configured model, or use the template fallback |
| Wrong detector appears in the response | Environment variable was set in another terminal or server process | Set `VERITAS_DETECTOR` in the same terminal before starting Uvicorn; restart the server |
| PowerShell cannot activate `.venv` | Execution policy blocks activation | Use the process-scoped `Set-ExecutionPolicy` command in the setup section |

For endpoint field names and response schemas, use the running application's `/docs` page rather than relying on copied examples from an older revision.

## Repository layout

```text
veritas-detection-engine/
├── configs/                 # Application configuration
├── data/                    # Local datasets and generated manifests (not committed)
├── docs/                    # Project documentation and roadmap
├── notebooks/               # Experiment notebooks
├── results/                 # Recorded experiment metrics
├── scripts/                 # Data, training, and weight utilities
├── weights/                 # Local model weights (not committed)
├── src/
│   ├── agent/                # LangGraph workflow, fusion, explanations
│   ├── api/                  # FastAPI application, schemas, hardening, web page
│   ├── data/                 # Manifest and dataset utilities
│   ├── database/              # Fingerprinting and vector-store integration
│   ├── eval/                  # Classification and calibration metrics
│   ├── text/                  # Text-derived signals
│   ├── training/              # Training and ONNX export code
│   └── vision/                # CNN, ONNX, CLIP and preprocessing code
├── tests/                    # Automated tests
├── .env.example              # Environment template
├── .gitignore                # Excludes secrets, datasets, weights and caches
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── requirements-train.txt
```

## Known limitations and next experiments

The following work is not complete and should not be presented as implemented:

1. **Reproducible cross-generator evaluation:** recover or recreate the GenImage zero-shot pipeline, document exact dataset subsets and identify the model that generated the existing JSON.
2. **Held-out-generator training:** train on multiple sources and evaluate on a generator excluded from training.
3. **Robustness evaluation:** test compression, resizing, resolution changes and other distribution shifts.
4. **Calibration:** measure calibration on external and held-out-generator data; choose operating thresholds on validation data, not the test set.
5. **Fusion evaluation:** use a paired image-and-text dataset to test whether fusion actually improves over the image detector alone.
6. **Container parity:** add CLIP dependencies to the Docker build and verify CLIP inference in a clean container before claiming Docker supports both detectors.

Chrome extension and video detection are future work, not part of the current completed prototype.

---

## License and data

Check the repository's `LICENSE` before reuse. Review dataset licences and terms separately; do not assume model-code licensing grants permission to redistribute CIFAKE, GenImage, or pretrained model weights.

For dataset notes, see [`DATA.md`](DATA.md). For planned work, see [`docs/ROADMAP.md`](docs/ROADMAP.md).
