"""Computes a confidence score and risk classification from verified claims."""

from config.settings import RISK_LOW_THRESHOLD, RISK_MEDIUM_THRESHOLD


def calculate_confidence(verdicts: list[dict]) -> float:
    """confidence_score = (supported + 0.5 * partially_supported) / total_claims,
    expressed as a percentage."""
    if not verdicts:
        return 0.0

    total = len(verdicts)
    supported = sum(1 for v in verdicts if v["verdict"] == "SUPPORTED")
    partial = sum(1 for v in verdicts if v["verdict"] == "PARTIALLY_SUPPORTED")

    score = (supported + partial * 0.5) / total * 100
    return round(score, 1)


def classify_risk(confidence: float) -> str:
    """90-100 -> low, 70-89 -> medium, 0-69 -> high."""
    if confidence >= RISK_LOW_THRESHOLD:
        return "low"
    elif confidence >= RISK_MEDIUM_THRESHOLD:
        return "medium"
    else:
        return "high"


RISK_LABELS = {
    "low": "Low Risk",
    "medium": "Medium Risk",
    "high": "High Risk",
}

RISK_COLORS = {
    "low": "#10b981",
    "medium": "#f59e0b",
    "high": "#ef4444",
}