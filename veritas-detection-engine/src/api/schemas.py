from typing import Literal

from pydantic import BaseModel, Field


class TextSignals(BaseModel):
    burstiness: float = Field(ge=0)
    sentence_count: int = 0
    ai_evidence: float | None = None  # heuristic 0-1 score; None if the text was too short
    perplexity: float | None = None


class AnalyzeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)


class AuthenticityReport(BaseModel):
    verdict: Literal["likely_ai", "likely_human", "uncertain"]
    confidence: float = Field(ge=0, le=1)
    image_ai_probability: float | None = None
    text_signals: TextSignals | None = None
    signals_used: list[str] = []
    notes: list[str] = []
    reasoning: str
    explained_by: Literal["llm", "template"]
    served_from_cache: bool = False


class ImageAnalysis(BaseModel):
    ai_probability: float = Field(ge=0, le=1)
    label: Literal["likely_ai", "likely_real"]
    threshold: float
    detector: str
    note: str = (
        "This detector has not yet been validated across diverse, unseen AI generators. "
        "Its probability is a model estimate, not proof of image origin. "
        "Treat it as one signal, not a verdict."
    )