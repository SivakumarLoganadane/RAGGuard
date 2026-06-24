"""Generates sentence embeddings using a local sentence-transformers model."""

import streamlit as st
from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL


@st.cache_resource(show_spinner="Loading embedding model (first run only, may take a moment)...")
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)


def create_embeddings(texts: list[str]):
    """Returns a numpy array of shape (len(texts), embedding_dim)."""
    model = get_embedding_model()
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return embeddings


def create_embedding(text: str):
    """Convenience wrapper for embedding a single string (e.g. a user question)."""
    return create_embeddings([text])[0]