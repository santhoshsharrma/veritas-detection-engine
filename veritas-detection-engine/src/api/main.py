import hashlib
import io
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import psycopg
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from src.agent.explain import OllamaExplainer
from src.agent.graph import build_graph
from src.api.hardening import install as install_hardening
from src.api.schemas import AnalyzeRequest, AuthenticityReport, ImageAnalysis, TextSignals
from src.config import load_agent_config, load_config
from src.database.fingerprint import image_fingerprint
from src.database.vector_store import ReportCache
from src.vision.clip_detector import CLIPDetector
from src.vision.onnx_infer import ImageArtifactDetector
from src.vision.preprocess import to_training_domain

logger = logging.getLogger("veritas")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_TEXT_CHARS = 20_000
MAX_PIXELS = 50_000_000
PIPELINE_REV = "2"  # bump when src/agent/fusion.py rules or weights change
Image.MAX_IMAGE_PIXELS = 50_000_000


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    app.state.config = cfg
    detector_kind = os.getenv("VERITAS_DETECTOR", "onnx").lower()
    app.state.detector_kind = detector_kind
    app.state.preprocess = to_training_domain  # CNN was trained on 32x32 JPEG; CLIP is not
    cfg_blob = json.dumps([cfg, load_agent_config()], sort_keys=True, default=str)
    app.state.pipeline_version = (
        f"{detector_kind}-{cfg['image_model']['name']}-r{PIPELINE_REV}-"
        f"{hashlib.sha1(cfg_blob.encode()).hexdigest()[:8]}"
    )
    model_path = Path(cfg["image_model"]["onnx_path"])
    clip_head = Path(os.getenv("CLIP_HEAD", "weights/clip_head.npz"))
    if detector_kind == "clip":
        app.state.preprocess = lambda image: image
        if clip_head.exists():
            app.state.detector = CLIPDetector(clip_head)
            logger.info("Loaded CLIP detector from %s", clip_head)
        else:
            app.state.detector = None
            logger.warning("CLIP head not found at %s; image analysis will return 503", clip_head)
    elif model_path.exists():
        app.state.detector = ImageArtifactDetector.from_path(
            str(model_path), cfg["image_model"]["input_size"]
        )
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

    app.state.cache = None
    if os.getenv("VERITAS_CACHE", "on").lower() != "off":
        try:
            cache = ReportCache.from_env()
            cache.ensure_schema()
            app.state.cache = cache
            logger.info("Report cache enabled (PostgreSQL + pgvector)")
        except (psycopg.Error, OSError):
            logger.warning("Database unreachable; running without the report cache")
    yield


app = FastAPI(title="Veritas", version="0.3.0", lifespan=lifespan)
install_hardening(app)


def get_detector(request: Request) -> ImageArtifactDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Image model not loaded. Put the ONNX files in weights/ (see README).",
        )
    return detector


def _read_image(file: UploadFile) -> Image.Image:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(status_code=413, detail="Image has too many pixels.")
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="File is not a valid image.") from None
    return image


def _report(request: Request, text: str, image_probability: float | None) -> AuthenticityReport:
    out = request.app.state.graph.invoke({"text": text, "image_ai_probability": image_probability})
    text_signals = None
    if "burstiness" in out:  # the text node only runs when text was provided
        text_signals = TextSignals(
            burstiness=out["burstiness"],
            sentence_count=out["sentence_count"],
            ai_evidence=out["text_ai_evidence"],
        )
    return AuthenticityReport(
        verdict=out["verdict"],
        confidence=out["confidence"],
        image_ai_probability=out.get("image_ai_probability"),
        text_signals=text_signals,
        signals_used=out["signals_used"],
        notes=out["notes"],
        reasoning=out["reasoning"],
        explained_by=out["explained_by"],
    )


def _cache_get(request: Request, fingerprint, text_hash: str) -> dict | None:
    cache = getattr(request.app.state, "cache", None)
    if cache is None or fingerprint is None:
        return None
    try:
        return cache.lookup(fingerprint, text_hash, request.app.state.pipeline_version)
    except (psycopg.Error, OSError):
        logger.warning("Cache lookup failed; continuing without it", exc_info=True)
        return None


def _cache_put(request: Request, fingerprint, text_hash: str, report: dict) -> None:
    cache = getattr(request.app.state, "cache", None)
    if cache is None or fingerprint is None:
        return
    try:
        cache.store(fingerprint, text_hash, request.app.state.pipeline_version, report)
    except (psycopg.Error, OSError):
        logger.warning("Cache store failed; continuing without it", exc_info=True)


@app.get("/", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "image_model_loaded": getattr(request.app.state, "detector", None) is not None,
        "cache_enabled": getattr(request.app.state, "cache", None) is not None,
    }


@app.post("/v1/analyze/image", response_model=ImageAnalysis)
def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    detector: ImageArtifactDetector = Depends(get_detector),
) -> ImageAnalysis:
    probability = detector.predict_ai_probability(
        request.app.state.preprocess(_read_image(file))
    )
    cfg = request.app.state.config
    threshold = cfg["thresholds"]["image_ai_probability_flag"]
    return ImageAnalysis(
        ai_probability=probability,
        label="likely_ai" if probability >= threshold else "likely_real",
        threshold=threshold,
        detector=(
            "clip-vit-l14-probe"
            if request.app.state.detector_kind == "clip"
            else cfg["image_model"]["name"]
        ),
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
    clean_text = text.strip() if has_text else ""
    probability = fingerprint = None
    text_hash = hashlib.sha256(clean_text.encode()).hexdigest() if has_text else ""
    if file is not None:
        detector = get_detector(request)
        image = _read_image(file)
        fingerprint = image_fingerprint(image)
        cached = _cache_get(request, fingerprint, text_hash)
        if cached is not None:
            return AuthenticityReport(**{**cached, "served_from_cache": True})
        probability = detector.predict_ai_probability(request.app.state.preprocess(image))
    report = _report(request, clean_text, probability)
    _cache_put(request, fingerprint, text_hash, report.model_dump())
    return report
