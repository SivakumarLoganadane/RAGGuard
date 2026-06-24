"""Retrieves the top-K most relevant chunks for a given question."""

from core.embedding import create_embedding
from core.vector_store import VectorStore


def retrieve_context(question: str, vector_store: VectorStore, k: int = 5) -> list[dict]:
    """Embeds the question and returns the top-k most similar chunks
    (lower distance = more similar, since we use L2 distance)."""
    if vector_store.is_empty():
        return []
    query_embedding = create_embedding(question)
    results = vector_store.search(query_embedding, k=k)
    return results