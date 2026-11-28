"""Hybrid retrieval: dense (FAISS) + sparse (BM25), fused with Reciprocal Rank Fusion,
then re-ranked by a cross-encoder. Each stage can be switched off for the ablation study."""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field

import faiss
import numpy as np

from .config import load_config, path
from .index import embed_text, load_chunks, tokenize
from .models import get_embedder, get_reranker

MODES = ("dense", "bm25", "hybrid", "hybrid+rerank", "final")
# final = hybrid candidates -> cross-encoder -> RRF(re-ranker order, dense order).
# The re-ranker alone over-promotes passages from task tutorials that repeat a keyword;
# fusing its order with the dense order keeps the best of both (see eval/results).


@dataclass
class Hit:
    chunk: dict
    score: float                     # final score used for ordering
    rerank_prob: float | None = None  # cross-encoder probability in [0, 1]
    ranks: dict = field(default_factory=dict)  # rank in each stage, for debugging


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class Retriever:
    def __init__(self) -> None:
        cfg = load_config()
        self.cfg = cfg["retrieval"]
        self.query_prefix = cfg["models"]["query_prefix"]
        self.chunks = load_chunks()
        idx = path("index_dir")
        if not (idx / "dense.faiss").exists():
            raise SystemExit("Index not found. Run: python scripts/build_index.py")
        self.dense = faiss.read_index(str(idx / "dense.faiss"))
        with open(idx / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)

    # --- individual retrievers -------------------------------------------------
    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        q = get_embedder().encode([self.query_prefix + query], normalize_embeddings=True)
        scores, ids = self.dense.search(np.asarray(q, dtype="float32"), k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

    def bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    @staticmethod
    def rrf(*rankings: list[tuple[int, float]], k: int = 60) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (i, _) in enumerate(ranking):
                fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused.items(), key=lambda x: x[1], reverse=True)

    def rerank(self, query: str, ids: list[int]) -> list[tuple[int, float]]:
        if not ids:
            return []
        pairs = [(query, embed_text(self.chunks[i])) for i in ids]
        raw = np.asarray(get_reranker().predict(pairs, batch_size=32), dtype="float64").ravel()
        # Some sentence-transformers versions return logits, others probabilities.
        probs = raw if (raw.min() >= 0 and raw.max() <= 1) else np.array([_sigmoid(x) for x in raw])
        return sorted(zip(ids, probs.tolist()), key=lambda x: x[1], reverse=True)

    # --- main entry point --------------------------------------------------------
    def search(self, query: str, mode: str = "final", k: int | None = None) -> list[Hit]:
        c = self.cfg
        k = k or c["final_k"]
        if mode == "dense":
            res = self.dense_search(query, k)
            return [Hit(self.chunks[i], s) for i, s in res]
        if mode == "bm25":
            res = self.bm25_search(query, k)
            return [Hit(self.chunks[i], s) for i, s in res]

        dense = self.dense_search(query, c["dense_k"])
        sparse = self.bm25_search(query, c["bm25_k"])
        fused = self.rrf(dense, sparse, k=c["rrf_k"])[: c["candidates"]]
        d_rank = {i: r + 1 for r, (i, _) in enumerate(dense)}
        s_rank = {i: r + 1 for r, (i, _) in enumerate(sparse)}

        def ranks(i, f_rank):
            return {"dense": d_rank.get(i), "bm25": s_rank.get(i), "fused": f_rank}

        if mode == "hybrid":
            return [Hit(self.chunks[i], s, ranks=ranks(i, r + 1)) for r, (i, s) in enumerate(fused[:k])]

        f_rank = {i: r + 1 for r, (i, _) in enumerate(fused)}
        reranked = self.rerank(query, [i for i, _ in fused])
        prob = dict(reranked)
        if mode == "hybrid+rerank":
            order = reranked
        else:  # final: fuse re-ranker order with dense order over the same candidates
            dense_cands = [(i, s) for i, s in dense if i in prob]
            order = self.rrf(reranked, dense_cands, k=c["rrf_k"])
        return [Hit(self.chunks[i], s, rerank_prob=prob[i], ranks=ranks(i, f_rank[i])) for i, s in order[:k]]
