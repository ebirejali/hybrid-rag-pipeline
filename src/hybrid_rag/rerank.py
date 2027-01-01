from typing import Protocol

from hybrid_rag.documents import Chunk
from hybrid_rag.text import tokenize


class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]: ...


class LexicalReranker:
    """Offline reranker that scores each (query, chunk) pair jointly.

    Features: share of query terms in the chunk, share of query bigrams in the chunk,
    and a bonus when the section heading matches query terms. It is a stand-in for a
    cross-encoder so the pipeline runs without downloading models.
    """

    def rerank(self, query: str, candidates: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]:
        q = tokenize(query)
        qset = set(q)
        qbi = set(zip(q, q[1:]))
        scored = []
        for c in candidates:
            toks = tokenize(c.text)
            tset = set(toks)
            coverage = len(qset & tset) / len(qset) if qset else 0.0
            tbi = set(zip(toks, toks[1:]))
            bigram = len(qbi & tbi) / len(qbi) if qbi else 0.0
            heading = len(qset & set(tokenize(c.section))) / len(qset) if qset else 0.0
            scored.append((c, 0.55 * coverage + 0.3 * bigram + 0.15 * heading))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


class CrossEncoderReranker:
    """Real cross-encoder reranker (sentence-transformers extra)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, candidates: list[Chunk], top_n: int) -> list[tuple[Chunk, float]]:
        if not candidates:
            return []
        scores = self.model.predict([(query, c.text) for c in candidates])
        ranked = sorted(zip(candidates, map(float, scores)), key=lambda x: x[1], reverse=True)
        return ranked[:top_n]
