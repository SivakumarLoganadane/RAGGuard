"""Splits document text into overlapping chunks for embedding and retrieval."""

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_document(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks by paragraph first, falling back to fixed-size
    sliding windows with overlap if paragraphs are too long or too sparse."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    buffer = ""
    for p in paragraphs:
        if len(buffer) + len(p) + 1 > chunk_size and buffer:
            chunks.append(buffer.strip())
            buffer = p
        else:
            buffer = f"{buffer}\n\n{p}" if buffer else p
    if buffer:
        chunks.append(buffer.strip())

    # Fallback: if paragraph splitting produced one giant chunk, use a sliding window.
    if len(chunks) <= 1 and len(text) > chunk_size:
        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end].strip())
            start = end - overlap

    return [c for c in chunks if len(c) > 10]