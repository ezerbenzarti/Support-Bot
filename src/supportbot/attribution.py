"""Post-hoc citation attribution and grounding check.

Small LLMs often answer correctly but forget to cite. After generation, each answer sentence
(outside code blocks) is compared with the retrieved passages using the same embedding model
as the index. A sentence whose best cosine similarity reaches the `support` threshold gets the
passage number appended ([n]); a sentence below it is counted as *unsupported*, which is a
cheap hallucination signal shown to the user and used to lower the confidence level.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .index import embed_text
from .models import get_embedder

SPLIT = re.compile(r"((?<=[.!?])[ \t]+|\n+)")
HAS_CITE = re.compile(r"\[\d+\]")


@dataclass
class Support:
    sentences: int = 0          # prose sentences checked
    unsupported: int = 0        # sentences below the threshold
    model_cited: bool = False   # the LLM wrote citations itself
    mean_similarity: float = 0.0

    @property
    def unsupported_share(self) -> float:
        return self.unsupported / self.sentences if self.sentences else 0.0


def _with_marker(sentence: str, n: int) -> str:
    s = sentence.rstrip()
    if s and s[-1] in ".!?:":
        return f"{s[:-1]} [{n}]{s[-1]}"
    return f"{s} [{n}]"


def attribute(text: str, passages: list[dict], threshold: float) -> tuple[str, list[int], Support]:
    sup = Support(model_cited=bool(HAS_CITE.search(text)))
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    # pieces: list of [part_index, piece_index, sentence] for prose sentences worth checking
    split_parts = [p if p.startswith("```") else SPLIT.split(p) for p in parts]
    todo = []
    for pi, part in enumerate(split_parts):
        if isinstance(part, str):
            continue
        for si, piece in enumerate(part):
            if si % 2 == 0 and len(piece.split()) >= 5:  # even indexes are sentences, odd are separators
                todo.append((pi, si, piece))
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(passages)}
    if todo and passages:
        emb = get_embedder()
        P = emb.encode([embed_text(c) for c in passages], normalize_embeddings=True)
        S = emb.encode([re.sub(HAS_CITE, "", s) for _, _, s in todo], normalize_embeddings=True)
        sim = np.asarray(S) @ np.asarray(P).T
        best, arg = sim.max(axis=1), sim.argmax(axis=1)
        sup.sentences, sup.mean_similarity = len(todo), float(best.mean())
        for (pi, si, sentence), b, a in zip(todo, best, arg):
            if b < threshold:
                sup.unsupported += 1
            elif not HAS_CITE.search(sentence):
                split_parts[pi][si] = _with_marker(sentence, int(a) + 1)
                cited.add(int(a) + 1)
    out = "".join(p if isinstance(p, str) else "".join(p) for p in split_parts)
    return out, sorted(cited), sup
