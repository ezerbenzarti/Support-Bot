"""Lazily loaded, cached ML models (embedder and cross-encoder re-ranker)."""
from __future__ import annotations

from functools import lru_cache

import torch

from .config import load_config


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(load_config()["models"]["embedder"], device=device())


@lru_cache(maxsize=2)
def get_reranker(name: str | None = None):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name or load_config()["models"]["reranker"], device=device(), max_length=512)
