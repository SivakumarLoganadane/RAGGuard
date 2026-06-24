"""Verifies each extracted claim against the retrieved source context."""

import json
import re
from core.llm_client import call_llm_raw
from hallucination.claim_extractor import _extract_json


def verify_claims(claims: list[str], context_chunks: list[dict]) -> list[dict]:
    """For each claim, determines SUPPORTED / PARTIALLY_SUPPORTED / NOT_SUPPORTED
    against the context, with a short justification. Returns a list of dicts:
    {"claim": ..., "verdict": ..., "reason": ...}"""
    if not claims:
        return []

    context_block = "\n\n".join(
        f"[Source {i + 1} | {c['doc_name']} | chunk {c['chunk_idx']}]\n{c['text']}"
        for i, c in enumerate(context_chunks)
    )

    claims_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))

    prompt = f"""You will be given a list of CLAIMS and the CONTEXT they were
supposedly based on. For each claim, determine if it is SUPPORTED,
PARTIALLY_SUPPORTED, or NOT_SUPPORTED by the CONTEXT. Briefly justify each
verdict in under 15 words.

Respond with ONLY valid JSON, no other text, in this exact format:
{{"verdicts": [{{"claim": "...", "verdict": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "NOT_SUPPORTED", "reason": "..."}}]}}

CONTEXT:
{context_block}

CLAIMS:
{claims_block}

JSON:"""

    raw = call_llm_raw(prompt, max_tokens=1200)
    try:
        parsed = _extract_json(raw)
        verdicts = parsed.get("verdicts", [])
        results = []
        for v in verdicts:
            if isinstance(v, dict) and "claim" in v and "verdict" in v:
                results.append({
                    "claim": v.get("claim", ""),
                    "verdict": v.get("verdict", "PARTIALLY_SUPPORTED"),
                    "reason": v.get("reason", ""),
                })
        return results if results else _fallback_verdicts(claims)
    except (json.JSONDecodeError, AttributeError):
        return _fallback_verdicts(claims)


def _fallback_verdicts(claims: list[str]) -> list[dict]:
    """Used if the verification call fails to parse, so the UI still has
    something reasonable to show rather than crashing."""
    return [
        {"claim": c, "verdict": "PARTIALLY_SUPPORTED", "reason": "Verification could not be parsed."}
        for c in claims
    ]