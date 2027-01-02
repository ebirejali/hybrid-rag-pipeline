from dataclasses import dataclass
from pathlib import Path

from hybrid_rag.bm25 import BM25
from hybrid_rag.chunking import chunk_documents
from hybrid_rag.documents import Chunk, load_documents
from hybrid_rag.embeddings import Embedder, HashingEmbedder
from hybrid_rag.fusion import reciprocal_rank_fusion
from hybrid_rag.generate import Answer, ExtractiveGenerator
from hybrid_rag.rerank import LexicalReranker
from hybrid_rag.stores import InMemoryVectorStore


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class HybridRAG:
    def __init__(self, embedder: Embedder | None = None, store=None, reranker=None, generator=None,
                 candidates: int = 10) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.store = store or InMemoryVectorStore()
        self.reranker = reranker or LexicalReranker()
        self.generator = generator or ExtractiveGenerator()
        self.candidates = candidates
        self.chunks: list[Chunk] = []
        self.by_id: dict[str, Chunk] = {}
        self.bm25: BM25 | None = None

    def index_directory(self, directory: str | Path, use_unstructured: bool = False, **chunk_kw) -> int:
        docs = load_documents(directory, use_unstructured=use_unstructured)
        return self.index_chunks(chunk_documents(docs, **chunk_kw))

    def index_chunks(self, chunks: list[Chunk]) -> int:
        self.chunks = list(chunks)
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25([c.text for c in chunks])
        self.store.add(chunks, self.embedder.embed([c.text for c in chunks]))
        return len(chunks)

    def retrieve(self, question: str, k: int = 4, mode: str = "hybrid", rerank: bool = True) -> list[Retrieved]:
        if self.bm25 is None:
            raise RuntimeError("index is empty")
        if mode == "bm25":
            ids = [self.chunks[i].chunk_id for i, _ in self.bm25.search(question, self.candidates)]
        elif mode == "dense":
            qv = self.embedder.embed([question])[0]
            ids = [c.chunk_id for c, _ in self.store.search(qv, self.candidates)]
        elif mode == "hybrid":
            sparse = [self.chunks[i].chunk_id for i, _ in self.bm25.search(question, self.candidates)]
            qv = self.embedder.embed([question])[0]
            dense = [c.chunk_id for c, _ in self.store.search(qv, self.candidates)]
            ids = [cid for cid, _ in reciprocal_rank_fusion([sparse, dense])][: self.candidates]
        else:
            raise ValueError(f"unknown mode {mode!r}")
        pool = [self.by_id[i] for i in ids]
        if rerank:
            return [Retrieved(c, s) for c, s in self.reranker.rerank(question, pool, k)]
        return [Retrieved(c, 0.0) for c in pool[:k]]

    def ask(self, question: str, k: int = 4, mode: str = "hybrid") -> tuple[Answer, list[Retrieved]]:
        hits = self.retrieve(question, k=k, mode=mode)
        return self.generator.generate(question, [h.chunk for h in hits]), hits
