from src.agent.graph import build_graph

TEXT = ("Short. This sentence is a lot longer than the one before it, in fact. Tiny. "
        "Another medium length sentence goes here today. Ok.")


class FakeExplainer:
    def __init__(self, reply):
        self.reply = reply

    def explain(self, facts):
        return self.reply


def test_image_only_uses_llm_explanation_when_available():
    out = build_graph(FakeExplainer("Because.")).invoke(
        {"text": "", "image_ai_probability": 0.95})
    assert out["verdict"] == "likely_ai"
    assert out["reasoning"] == "Because." and out["explained_by"] == "llm"
    assert "burstiness" not in out  # text node was skipped


def test_falls_back_to_template_when_llm_returns_nothing():
    out = build_graph(FakeExplainer(None)).invoke({"text": "", "image_ai_probability": 0.05})
    assert out["verdict"] == "uncertain" and out["explained_by"] == "template"


def test_text_route_computes_signals():
    out = build_graph().invoke({"text": TEXT, "image_ai_probability": None})
    assert out["sentence_count"] == 5 and out["burstiness"] > 0
    assert out["verdict"] == "uncertain"


def test_no_input_is_uncertain():
    out = build_graph().invoke({"text": "", "image_ai_probability": None})
    assert out["verdict"] == "uncertain" and out["confidence"] == 0.0


def test_facts_given_to_the_explainer_are_rounded():
    seen = {}

    class Spy:
        def explain(self, facts):
            seen.update(facts)

    build_graph(Spy()).invoke({"text": "", "image_ai_probability": 0.123456})
    assert seen["image_ai_probability"] == 0.12
