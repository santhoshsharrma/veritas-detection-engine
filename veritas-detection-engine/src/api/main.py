import io
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from src.agent.explain import OllamaExplainer
from src.agent.graph import build_graph
from src.api.schemas import AnalyzeRequest, AuthenticityReport, ImageAnalysis, TextSignals
from src.config import load_agent_config, load_config
from src.vision.onnx_infer import ImageArtifactDetector

logger = logging.getLogger("veritas")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 20_000
Image.MAX_IMAGE_PIXELS = 50_000_000  # guard against decompression bombs


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.config = cfg
    model_path = Path(cfg["image_model"]["onnx_path"])
    if model_path.exists():
        app.state.detector = ImageArtifactDetector.from_path(
            str(model_path), cfg["image_model"]["input_size"])
        logger.info("Loaded image model from %s", model_path)
    else:
        app.state.detector = None
        logger.warning("Image model not found at %s; image analysis will return 503", model_path)

    explainer = None
    if os.getenv("VERITAS_LLM", "on").lower() != "off":
        llm = load_agent_config()["llm"]
        explainer = OllamaExplainer(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("LLM_MODEL", llm["model"]),
            temperature=llm["temperature"],
            timeout=llm["timeout_seconds"],
        )
    app.state.graph = build_graph(explainer)
    yield


app = FastAPI(title="Veritas", version="0.3.0", lifespan=lifespan)


def get_detector(request: Request) -> ImageArtifactDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Image model not loaded. Put the ONNX files in weights/ (see README).")
    return detector


def _read_image(file: UploadFile) -> Image.Image:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="File is not a valid image.") from None
    return image


def _report(request: Request, text: str, image_probability: float | None) -> AuthenticityReport:
    out = request.app.state.graph.invoke(
        {"text": text, "image_ai_probability": image_probability})
    text_signals = None
    if "burstiness" in out:  # the text node only runs when text was provided
        text_signals = TextSignals(
            burstiness=out["burstiness"], sentence_count=out["sentence_count"],
            ai_evidence=out["text_ai_evidence"])
    return AuthenticityReport(
        verdict=out["verdict"], confidence=out["confidence"],
        image_ai_probability=out.get("image_ai_probability"), text_signals=text_signals,
        signals_used=out["signals_used"], notes=out["notes"],
        reasoning=out["reasoning"], explained_by=out["explained_by"])


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok",
            "image_model_loaded": getattr(request.app.state, "detector", None) is not None}


@app.post("/v1/analyze/image", response_model=ImageAnalysis)
def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    detector: ImageArtifactDetector = Depends(get_detector),
) -> ImageAnalysis:
    probability = detector.predict_ai_probability(_read_image(file))
    cfg = request.app.state.config
    threshold = cfg["thresholds"]["image_ai_probability_flag"]
    return ImageAnalysis(
        ai_probability=probability,
        label="likely_ai" if probability >= threshold else "likely_real",
        threshold=threshold,
        detector=cfg["image_model"]["name"],
    )


@app.post("/v1/analyze/text", response_model=AuthenticityReport)
def analyze_text(request: Request, req: AnalyzeRequest) -> AuthenticityReport:
    return _report(request, req.text, None)


@app.post("/v1/analyze", response_model=AuthenticityReport)
def analyze(
    request: Request,
    file: UploadFile | None = File(None),
    text: str | None = Form(None),
) -> AuthenticityReport:
    """Full pipeline: send an image, text, or both; get one explainable authenticity report."""
    has_text = bool(text and text.strip())
    if file is None and not has_text:
        raise HTTPException(status_code=400, detail="Provide an image, text, or both.")
    if has_text and len(text) > MAX_TEXT_CHARS:
        raise HTTPException(status_code=413, detail="Text longer than 20,000 characters.")
    probability = None
    if file is not None:
        probability = get_detector(request).predict_ai_probability(_read_image(file))
    return _report(request, text if has_text else "", probability)
