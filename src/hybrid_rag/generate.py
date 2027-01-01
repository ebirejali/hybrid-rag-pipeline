import os
import re
from dataclasses import dataclass, field

from hybrid_rag.documents import Chunk
from hybrid_rag.text import tokenize

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Citation:
    marker: str
    chunk_id: str
    source: str
    section: str


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False

    @property
    def cited_chunk_ids(self) -> list[str]:
        return [c.chunk_id for c in self.citations]


REFUSAL = "I could not find this in the indexed documents."


class ExtractiveGenerator:
    """Picks the sentences from retrieved chunks that best match the question and cites them.

    Deterministic and free, which keeps evaluation runs repeatable. Each sentence
    carries a marker like [1] that maps to a source file, section and chunk id.
    """

    def __init__(self, max_sentences: int = 3, min_overlap: float = 0.34) -> None:
        self.max_sentences = max_sentences
        self.min_overlap = min_overlap

    def generate(self, question: str, chunks: list[Chunk]) -> Answer:
        q = set(tokenize(question))
        if not q or not chunks:
            return Answer(REFUSAL, refused=True)
        scored: list[tuple[float, int, int, str, Chunk]] = []
        for ci, chunk in enumerate(chunks):
            body = chunk.text
            if chunk.section and body.startswith(chunk.section + ". "):
                body = body[len(chunk.section) + 2 :]
            for si, sent in enumerate(s for s in _SENT.split(body) if s.strip()):
                overlap = len(q & set(tokenize(sent))) / len(q)
                scored.append((overlap, ci, si, sent.strip(), chunk))
        scored.sort(key=lambda x: (-x[0], x[1], x[2]))
        picked = [s for s in scored[: self.max_sentences] if s[0] >= self.min_overlap]
        if not picked:
            return Answer(REFUSAL, refused=True)
        picked.sort(key=lambda x: (x[1], x[2]))
        citations: list[Citation] = []
        marker_for: dict[str, str] = {}
        parts = []
        for _, _, _, sent, chunk in picked:
            if chunk.chunk_id not in marker_for:
                marker = f"[{len(citations) + 1}]"
                marker_for[chunk.chunk_id] = marker
                citations.append(Citation(marker, chunk.chunk_id, chunk.source, chunk.section))
            parts.append(f"{sent.rstrip()} {marker_for[chunk.chunk_id]}")
        return Answer(" ".join(parts), citations)


class OpenAIGenerator:
    """LLM generator. Answers only from the provided context and must cite markers."""

    SYSTEM = (
        "Answer the question using only the context. Put the citation marker of each "
        "passage you used, like [1], after the sentence. If the context does not contain "
        f"the answer, reply exactly: {REFUSAL}"
    )

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        import httpx

        self.model = model
        self.client = httpx.Client(timeout=30)
        self.api_key = os.environ["OPENAI_API_KEY"]

    def generate(self, question: str, chunks: list[Chunk]) -> Answer:
        citations = [Citation(f"[{i}]", c.chunk_id, c.source, c.section) for i, c in enumerate(chunks, 1)]
        context = "\n\n".join(f"{cit.marker} ({c.source} / {c.section}) {c.text}" for cit, c in zip(citations, chunks))
        resp = self.client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
                ],
            },
        )
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()
        used = [c for c in citations if c.marker in text]
        return Answer(text, used, refused=text == REFUSAL)
