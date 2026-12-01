"""Deterministic, auditable signal fusion. The LLM never decides the verdict; it only explains it.

All thresholds and weights below are hand-set heuristics, NOT calibrated on data. They exist so
the decision logic is explicit, testable and easy to tune once a paired evaluation set exists.
"""

IMAGE_WEIGHT = 0.75
TEXT_WEIGHT = 0.25
AI_THRESHOLD = 0.7
HUMAN_THRESHOLD = 0.3
SINGLE_SIGNAL_CONFIDENCE_CAP = 0.8
DISAGREEMENT_CONFIDENCE_CAP = 0.3
MIN_SENTENCES = 4


def text_ai_evidence(burstiness: float, sentence_count: int) -> float | None:
    """Map sentence-length burstiness to a 0-1 'looks AI-written' score (weak heuristic).

    Uniform sentence lengths (low burstiness) lean AI; varied lengths lean human.
    Returns None when the text is too short to say anything.
    """
    if sentence_count < MIN_SENTENCES:
        return None
    # 0.3 or lower -> 0.8, 0.8 or higher -> 0.2, linear in between
    value = 0.8 - (burstiness - 0.3) * (0.6 / 0.5)
    return max(0.2, min(0.8, value))


def fuse(image_p: float | None, text_evidence: float | None) -> dict:
    signals: dict[str, float] = {}
    if image_p is not None:
        signals["image"] = image_p
    if text_evidence is not None:
        signals["text"] = text_evidence

    notes: list[str] = []
    if not signals:
        return {
            "verdict": "uncertain",
            "confidence": 0.0,
            "signals_used": [],
            "notes": ["No usable signal: provide an image or a longer text."],
        }

    if "image" in signals:
          notes.append(
        "The image detector has not yet been validated across diverse, unseen "
        "AI generators. Its reliability outside the evaluated distribution "
        "is unknown."
    )

    weights = {"image": IMAGE_WEIGHT, "text": TEXT_WEIGHT}
    score = sum(weights[k] * v for k, v in signals.items()) / sum(weights[k] for k in signals)
    confidence = abs(score - 0.5) * 2
    used = sorted(signals)

    if "image" not in signals:
        notes.append("Text statistics alone are not strong enough for a verdict.")
        return {
            "verdict": "uncertain",
            "confidence": min(confidence, 0.3),
            "signals_used": used,
            "notes": notes,
        }

    if len(signals) == 1:
        if signals["image"] <= HUMAN_THRESHOLD:
            notes.append(
                "No AI artifacts were detected, but this detector misses most images from "
                "generators it was not trained on, so a low score does not show the image "
                "is human-made."
            )
            return {
                "verdict": "uncertain",
                "confidence": min(confidence, 0.3),
                "signals_used": used,
                "notes": notes,
            }
        confidence = min(confidence, SINGLE_SIGNAL_CONFIDENCE_CAP)
    else:
        img, txt = signals["image"], signals["text"]
        if (img >= AI_THRESHOLD and txt <= HUMAN_THRESHOLD) or (
            img <= HUMAN_THRESHOLD and txt >= AI_THRESHOLD
        ):
            notes.append("The image and text signals strongly disagree.")
            capped = min(confidence, DISAGREEMENT_CONFIDENCE_CAP)
            return {
                "verdict": "uncertain",
                "confidence": capped,
                "signals_used": used,
                "notes": notes,
            }

    if score >= AI_THRESHOLD:
        verdict = "likely_ai"
    elif score <= HUMAN_THRESHOLD:
        verdict = "likely_human"
    else:
        verdict = "uncertain"
    return {"verdict": verdict, "confidence": confidence, "signals_used": used, "notes": notes}
