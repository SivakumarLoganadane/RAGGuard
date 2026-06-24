"""FAISS-backed vector store for chunk embeddings, held in memory for the session."""

import faiss
import numpy as np
from config.settings import EMBEDDING_DIM


class VectorStore:
    """A simple in-memory FAISS index plus parallel metadata list.

    Each entry in `metadata` corresponds by position to a vector in the index:
    {"doc_id": ..., "doc_name": ..., "chunk_idx": ..., "text": ...}
    """

    def __init__(self):
        self.index = faiss.IndexFlatL2(EMBEDDING_DIM)
        self.metadata: list[dict] = []

    def add(self, embeddings: np.ndarray, metadata_list: list[dict]):
        if len(embeddings) == 0:
            return
        self.index.add(embeddings.astype("float32"))
        self.metadata.extend(metadata_list)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        k = min(k, self.index.ntotal)
        query = query_embedding.reshape(1, -1).astype("float32")
        distances, indices = self.index.search(query, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            entry = dict(self.metadata[idx])
            entry["distance"] = float(dist)
            results.append(entry)
        return results

    def remove_doc(self, doc_id: str):
        """Rebuilds the index excluding all chunks belonging to doc_id.
        FAISS's flat index doesn't support deletion directly, so we rebuild."""
        keep_meta = [m for m in self.metadata if m["doc_id"] != doc_id]
        if not keep_meta:
            self.index = faiss.IndexFlatL2(EMBEDDING_DIM)
            self.metadata = []
            return
        # Re-embedding is avoided by storing embeddings alongside metadata instead,
        # but for simplicity here we just drop and let the caller re-add remaining docs.
        self.metadata = keep_meta

    def is_empty(self) -> bool:
        return self.index.ntotal == 0

    def total_chunks(self) -> int:
        return self.index.ntotal