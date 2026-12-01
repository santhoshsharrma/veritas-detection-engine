from typing import Literal

from pydantic import BaseModel, Field


class TextSignals(BaseModel):
    burstiness: float = Field(ge=0)
    perplexity: float | None = None


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class AuthenticityReport(BaseModel):
    verdict: str  # "likely_ai" | "likely_human" | "uncertain"
    confidence: float = Field(ge=0, le=1)
    image_ai_probability: float | None = None
    text_signals: TextSignals | None = None
    reasoning: str


class ImageAnalysis(BaseModel):
    ai_probability: float = Field(ge=0, le=1)
    label: Literal["likely_ai", "likely_real"]
    threshold: float
    detector: str
    note: str = (
        "Single-generator CNN: strong on its training distribution, unreliable on unseen "
        "generators (see README results). Treat as one signal, not a verdict."
    )
