"""The full RAG answer pipeline with confidence scoring and escalation."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .attribution import Support, attribute
from .config import load_config
from .llm import IDK, build_messages, get_backend
from .retriever import Hit, Retriever

FOLLOW_UP = re.compile(
    r"\b(it|its|this|that|these|those|they|them|same|above|instead|afterwards|then)\b"
    r"|^\s*(and|also|what about|how about|and what about)\b", re.I)

NO_MATCH = ("I couldn't find this in the Transformers documentation, so I'd rather not guess. "
            "You can rephrase the question, or escalate it to a human expert.")


@dataclass
class Answer:
    question: str
    text: str
    level: str                 # "high" | "medium" | "low"
    confidence: float          # top re-ranker probability in [0, 1]
    escalate: bool             # True when the bot suggests a human expert
    hits: list[Hit]
    cited: list[int] = field(default_factory=list)   # 1-based passage numbers cited
    retrieval_query: str = ""
    backend: str = ""
    latency_ms: dict = field(default_factory=dict)
    support: Support = field(default_factory=Support)  # grounding check of the answer sentences


def contextualize(question: str, history: list[dict]) -> str:
    """Make follow-up questions ("how do I save it?", "what about sampling?") searchable by
    adding the last user turn. Only questions that refer back to the conversation are expanded:
    a short but self-contained question must not inherit the previous topic."""
    prev = [m["content"] for m in history if m["role"] == "user"]
    if prev and FOLLOW_UP.search(question):
        return f"{prev[-1]} {question}"
    return question


class SupportBot:
    def __init__(self, backend: str | None = None, retriever: Retriever | None = None) -> None:
        cfg = load_config()
        self.thr = cfg["confidence"]
        self.k = cfg["retrieval"]["final_k"]
        self.retriever = retriever or Retriever()
        self._backend_name = backend
        self._backend = None

    @property
    def backend(self):
        if self._backend is None:
            self._backend = get_backend(self._backend_name)
        return self._backend

    def answer(self, question: str, history: list[dict] | None = None) -> Answer:
        """One-call version (CLI, evaluation). The web UI uses prepare/stream/finalize instead."""
        history = history or []
        prep = self.prepare(question, history)
        if isinstance(prep, Answer):
            return prep
        t = time.perf_counter()
        text = self.backend.generate(self.messages(prep, history))
        return self.finalize(prep, text, round((time.perf_counter() - t) * 1000))

    def prepare(self, question: str, history: list[dict]) -> "Answer | dict":
        """Retrieval + confidence. Returns a final Answer when the question is refused
        (no LLM call), otherwise the state needed to generate."""
        t0 = time.perf_counter()
        query = contextualize(question, history)
        hits = self.retriever.search(query, mode="final", k=self.k)
        t_ret = round((time.perf_counter() - t0) * 1000)
        # Confidence = best re-ranker probability among the passages given to the LLM.
        conf = max((h.rerank_prob or 0.0) for h in hits) if hits else 0.0

        # Low retrieval confidence: don't call the LLM at all (prevents hallucination).
        if conf < self.thr["low"]:
            return Answer(question, NO_MATCH, "low", conf, True, hits, [], query, "none",
                          {"retrieval": t_ret, "generation": 0})
        return {"question": question, "query": query, "hits": hits, "conf": conf, "t_ret": t_ret}

    @staticmethod
    def messages(prep: dict, history: list[dict]) -> list[dict]:
        return build_messages(prep["question"], [h.chunk for h in prep["hits"]], history)

    def finalize(self, prep: dict, text: str, gen_ms: int) -> Answer:
        """Citation attribution, grounding check and the confidence / escalation decision."""
        question, query, hits, conf = prep["question"], prep["query"], prep["hits"], prep["conf"]
        text = text.strip()
        abstained = IDK.lower()[:20] in text.lower() or "doesn't cover" in text.lower()
        if abstained:
            support = Support()
            cited = []
        else:
            text, cited, support = attribute(text, [h.chunk for h in hits], self.thr["support"])

        if abstained or support.unsupported_share >= self.thr["escalate_unsupported"]:
            # The model abstained, or most of its answer is not grounded in the passages
            # (e.g. it answered from its own general knowledge): don't trust it.
            level, escalate = "low", True
        elif conf >= self.thr["high"] and support.unsupported_share <= self.thr["max_unsupported"]:
            level, escalate = "high", False
        else:
            level, escalate = "medium", False
        return Answer(question, text, level, conf, escalate, hits, cited, query, self.backend.name,
                      {"retrieval": prep["t_ret"], "generation": gen_ms}, support)
