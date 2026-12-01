"""LangGraph workflow: route -> (text signals) -> fuse -> explain.

Routing skips the text node when no text is provided. The verdict comes from deterministic
fusion; the LLM only writes the explanation, with a template fallback.
"""

from langgraph.graph import END, START, StateGraph

from src.agent.explain import template_explanation
from src.agent.fusion import fuse, text_ai_evidence
from src.agent.state import AgentState
from src.text.signals import burstiness, split_sentences


def build_graph(explainer=None):
    def text_node(state: AgentState) -> dict:
        text = state.get("text") or ""
        count = len(split_sentences(text))
        value = burstiness(text)
        return {
            "burstiness": value,
            "sentence_count": count,
            "text_ai_evidence": text_ai_evidence(value, count),
        }

    def fuse_node(state: AgentState) -> dict:
        return fuse(state.get("image_ai_probability"), state.get("text_ai_evidence"))

    def explain_node(state: AgentState) -> dict:
        facts = {
            k: state.get(k)
            for k in (
                "verdict",
                "confidence",
                "image_ai_probability",
                "burstiness",
                "sentence_count",
                "text_ai_evidence",
                "signals_used",
                "notes",
            )
        }
        facts = {k: round(v, 2) if isinstance(v, float) else v for k, v in facts.items()}
        text = explainer.explain(facts) if explainer else None
        return {
            "reasoning": text or template_explanation(facts),
            "explained_by": "llm" if text else "template",
        }

    def route(state: AgentState) -> str:
        return "text_signals" if (state.get("text") or "").strip() else "fuse"

    graph = StateGraph(AgentState)
    graph.add_node("text_signals", text_node)
    graph.add_node("fuse", fuse_node)
    graph.add_node("explain", explain_node)
    graph.add_conditional_edges(START, route, {"text_signals": "text_signals", "fuse": "fuse"})
    graph.add_edge("text_signals", "fuse")
    graph.add_edge("fuse", "explain")
    graph.add_edge("explain", END)
    return graph.compile()
