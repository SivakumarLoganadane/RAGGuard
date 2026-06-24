"""Thin wrapper around the Groq API for generating grounded answers."""

import streamlit as st
from groq import Groq
from config.settings import GROQ_API_KEY, GROQ_MODEL


@st.cache_resource
def get_llm_client():
    if not GROQ_API_KEY:
        raise ValueError(
            "No Groq API key found. Add GROQ_API_KEY=your_key to your .env file."
        )
    return Groq(api_key=GROQ_API_KEY)


def generate_answer(question: str, context_chunks: list[dict], tone: str = "balanced", max_tokens: int = 700) -> str:
    """Generates an answer to `question` using only the provided context chunks."""
    client = get_llm_client()

    context_block = "\n\n".join(
        f"[Source {i + 1} | {c['doc_name']} | chunk {c['chunk_idx']}]\n{c['text']}"
        for i, c in enumerate(context_chunks)
    )

    tone_instruction = {
        "concise": "Be brief, 2-4 sentences.",
        "thorough": "Be thorough and detailed, covering all relevant angles from the context.",
    }.get(tone, "Be clear and reasonably concise.")

    prompt = f"""You are a careful document Q&A assistant. Answer the QUESTION using ONLY the information in the CONTEXT below. If the context does not contain enough information to answer, say so explicitly rather than guessing. Do not use outside knowledge. {tone_instruction}

CONTEXT:
{context_block}

QUESTION: {question}

Answer using only the context above:"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


def call_llm_raw(prompt: str, max_tokens: int = 1200) -> str:
    """Generic call used by the hallucination-detection module for claim verification."""
    client = get_llm_client()
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()