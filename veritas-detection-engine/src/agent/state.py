from typing import Literal, TypedDict


class AgentState(TypedDict, total=False):
    # inputs
    text: str
    image_ai_probability: float | None
    # text node outputs
    burstiness: float
    sentence_count: int
    text_ai_evidence: float | None
    # fusion outputs
    verdict: Literal["likely_ai", "likely_human", "uncertain"]
    confidence: float
    signals_used: list[str]
    notes: list[str]
    # explanation outputs
    reasoning: str
    explained_by: Literal["llm", "template"]
