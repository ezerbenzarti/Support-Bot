"""Build the two search indexes over the chunks:
- dense: bge-small embeddings in a FAISS inner-product index (cosine on normalised vectors)
- sparse: BM25 over a simple tokenisation
"""
from __future__ import annotations

import json
import pickle
import re
import time

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .config import load_config, path
from .models import get_embedder

TOKEN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def load_chunks() -> list[dict]:
    with open(path("chunks"), encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def embed_text(c: dict) -> str:
    head = f"{c['title']} > {c['section']}" if c["section"] else c["title"]
    return f"{head}\n{c['text']}"


def build() -> None:
    chunks = load_chunks()
    out = path("index_dir")
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    embedder = get_embedder()
    vecs = embedder.encode([embed_text(c) for c in chunks], batch_size=64,
                           normalize_embeddings=True, show_progress_bar=True)
    vecs = np.asarray(vecs, dtype="float32")
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(out / "dense.faiss"))
    t_dense = time.perf_counter() - t0

    t0 = time.perf_counter()
    bm25 = BM25Okapi([tokenize(embed_text(c)) for c in chunks])
    with open(out / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    t_bm25 = time.perf_counter() - t0

    meta = {"n_chunks": len(chunks), "dim": int(vecs.shape[1]),
            "embedder": load_config()["models"]["embedder"],
            "dense_seconds": round(t_dense, 1), "bm25_seconds": round(t_bm25, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Indexed {len(chunks)} chunks: dense {t_dense:.1f}s, BM25 {t_bm25:.1f}s -> {out}")


if __name__ == "__main__":
    build()
