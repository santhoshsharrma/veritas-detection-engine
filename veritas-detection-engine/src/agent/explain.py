"""Plain-language explanations. The LLM only rephrases facts it is given; if it is unavailable
or returns something unusable, a deterministic template is used instead."""
import json
import urllib.request

VERDICT_WORDS = {"likely_ai": "likely AI-generated", "likely_human": "likely human-made",
                 "uncertain": "uncertain"}


def template_explanation(facts: dict) -> str:
    parts = [f"Verdict: {VERDICT_WORDS[facts['verdict']]} "
             f"(evidence strength {facts['confidence']:.2f})."]
    if facts.get("image_ai_probability") is not None:
        parts.append(f"The image detector gave a {facts['image_ai_probability']:.2f} "
                     "probability of AI generation.")
    if facts.get("burstiness") is not None and facts.get("sentence_count"):
        parts.append(f"The text had a sentence-length burstiness of {facts['burstiness']:.2f} "
                     f"over {facts['sentence_count']} sentences.")
    parts.extend(facts.get("notes", []))
    return " ".join(parts)


def build_prompt(facts: dict) -> str:
    return (
        "You write short explanations for an AI-content detection report.\n"
        "Using ONLY the facts below, write 2 to 3 plain sentences explaining the verdict. "
        "Do not add facts, do not change the verdict, and mention any caveats.\n\n"
        f"Facts: {json.dumps(facts)}"
    )


class OllamaExplainer:
    def __init__(self, base_url: str, model: str, temperature: float = 0.1,
                 timeout: float = 45.0):
        self.base_url = base_url.rstrip("/")
        self.model, self.temperature, self.timeout = model, temperature, timeout

    def explain(self, facts: dict) -> str | None:
        body = json.dumps({"model": self.model, "prompt": build_prompt(facts), "stream": False,
                           "options": {"temperature": self.temperature}}).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/generate", data=body,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                text = json.loads(response.read())["response"].strip()
        except (OSError, ValueError, KeyError):
            return None
        return text if 0 < len(text) <= 1200 else None
