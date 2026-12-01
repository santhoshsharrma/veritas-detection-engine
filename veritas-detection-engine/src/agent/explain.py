"""Plain-language explanations. The LLM only rephrases facts it is given; if it is unavailable
or returns something unusable, a deterministic template is used instead."""

import json
import urllib.request

UNSUPPORTED_PHRASES = ("false positive", "false negative")
VERDICT_WORDS = {
    "likely_ai": "likely AI-generated",
    "likely_human": "likely human-made",
    "uncertain": "uncertain",
}


def template_explanation(facts: dict) -> str:
    parts = [
        f"Verdict: {VERDICT_WORDS[facts['verdict']]} (evidence strength {facts['confidence']:.2f})."
    ]
    if facts.get("image_ai_probability") is not None:
        parts.append(
            f"The image detector gave a {facts['image_ai_probability']:.2f} "
            "probability of AI generation."
        )
    if facts.get("burstiness") is not None and facts.get("sentence_count"):
        parts.append(
            f"The text had a sentence-length burstiness of {facts['burstiness']:.2f} "
            f"over {facts['sentence_count']} sentences."
        )
    parts.extend(facts.get("notes", []))
    return " ".join(parts)


def describe_image_score(p: float) -> str:
    if p >= 0.7:
        return f"high ({p:.2f}): leans AI-generated"
    if p <= 0.3:
        return f"low ({p:.2f}): no strong AI artifacts found"
    return f"middle ({p:.2f}): neither clearly AI nor clearly real"


def build_prompt(facts: dict) -> str:
    facts = {("evidence_strength" if k == "confidence" else k): v for k, v in facts.items()}
    if facts.get("image_ai_probability") is not None:
        # Hand the model a pre-interpreted description: small models misread raw numbers.
        facts["image_signal"] = describe_image_score(facts.pop("image_ai_probability"))
    return (
        "You write short explanations for an AI-content detection report.\n"
        "Using ONLY the facts below, write 2 to 3 plain sentences explaining the verdict. "
        "Do not add facts, do not change the verdict, and mention any caveats. "
        "Describe each signal exactly as the facts describe it; never call a middle score high "
        "or low. evidence_strength is a 0-1 score, not a probability: never call it a percentage "
        "or a confidence level. Output only the explanation, with no introduction.\n\n"
        f"Facts: {json.dumps(facts)}"
    )


def clean_reply(text: str) -> str:
    """Drop a leading 'Here is ...:' line that small models like to add."""
    text = text.strip()
    first, sep, rest = text.partition("\n")
    if sep and first.strip().endswith(":") and rest.strip():
        return rest.strip()
    return text


class OllamaExplainer:
    def __init__(self, base_url: str, model: str, temperature: float = 0.1, timeout: float = 45.0):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.timeout = model, temperature, timeout

    def explain(self, facts: dict) -> str | None:
        body = json.dumps(
            {
                "model": self.model,
                "prompt": build_prompt(facts),
                "stream": False,
                "options": {"temperature": self.temperature},
            }
        ).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/generate", data=body, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = clean_reply(json.loads(response.read())["response"])
        except (OSError, ValueError, KeyError):
            return None
        if any(phrase in text.lower() for phrase in UNSUPPORTED_PHRASES):
            return None  # the model invented something the facts never said
        return text if 0 < len(text) <= 1200 else None
