"""Extracts individual factual claims from a generated answer using Groq."""

import json
import re
from core.llm_client import call_llm_raw


def _extract_json(text: str) -> dict:
    """Strips markdown code fences and isolates the JSON object/array in a
    model response, then parses it."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```json\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^```\s*", "", cleaned)
    cleaned = re.sub(r"```\s*$", "", cleaned)

    start_candidates = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
    start = min(start_candidates) if start_candidates else -1
    end = max(cleaned.rfind("}"), cleaned.rfind("]"))

    if start != -1 and end != -1:
        cleaned = cleaned[start:end + 1]

    return json.loads(cleaned)


def extract_claims(answer: str) -> list[str]:
    """Breaks an answer into discrete factual claims, skipping filler phrases."""
    prompt = f"""Extract the individual factual claims made in the ANSWER below.
Each discrete assertion should be its own claim. Skip filler phrases like
"I hope this helps" or "Let me know if you have questions".

Respond with ONLY valid JSON, no other text, in this exact format:
{{"claims": ["claim 1", "claim 2"]}}

ANSWER:
{answer}

JSON:"""

    raw = call_llm_raw(prompt, max_tokens=500)
    try:
        parsed = _extract_json(raw)
        claims = parsed.get("claims", [])
        return [c for c in claims if isinstance(c, str) and c.strip()]
    except (json.JSONDecodeError, AttributeError):
        return []