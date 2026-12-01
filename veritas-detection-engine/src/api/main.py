import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError

from src.agent.graph import build_graph
from src.api.schemas import AnalyzeRequest, AuthenticityReport, ImageAnalysis, TextSignals
from src.config import load_config
from src.vision.onnx_infer import ImageArtifactDetector

logger = logging.getLogger("veritas")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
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
        logger.warning("Image model not found at %s; /v1/analyze/image will return 503", model_path)
    yield


app = FastAPI(title="Veritas", version="0.2.0", lifespan=lifespan)
_graph = build_graph()


def get_detector(request: Request) -> ImageArtifactDetector:
    detector = getattr(request.app.state, "detector", None)
    if detector is None:
        raise HTTPException(
            status_code=503,
            detail="Image model not loaded. Put the ONNX files in weights/ (see README).")
    return detector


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
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image larger than 10 MB.")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="File is not a valid image.") from None

    cfg = request.app.state.config
    probability = detector.predict_ai_probability(image)
    threshold = cfg["thresholds"]["image_ai_probability_flag"]
    return ImageAnalysis(
        ai_probability=probability,
        label="likely_ai" if probability >= threshold else "likely_real",
        threshold=threshold,
        detector=cfg["image_model"]["name"],
    )


@app.post("/v1/analyze/text", response_model=AuthenticityReport)
def analyze_text(req: AnalyzeRequest) -> AuthenticityReport:
    out = _graph.invoke({"text": req.text})
    return AuthenticityReport(
        verdict=out["verdict"],
        confidence=out["confidence"],
        text_signals=TextSignals(burstiness=out["burstiness"]),
        reasoning=out["reasoning"],
    )
