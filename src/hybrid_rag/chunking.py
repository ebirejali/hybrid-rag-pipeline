import re

from hybrid_rag.documents import Chunk, Document

_HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.MULTILINE)


def _sections(text: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs. Text before the first heading gets an empty heading."""
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [("", text)]
    out: list[tuple[str, str]] = []
    if matches[0].start() > 0:
        out.append(("", text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        out.append((m.group(1).strip(), text[m.end() : end]))
    return out


def chunk_document(doc: Document, max_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    """Chunk by section first, then by word windows with overlap inside long sections.

    Splitting on headings keeps a rule and its conditions together. The overlap
    keeps sentences that straddle a window boundary retrievable from either side.
    """
    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words")
    chunks: list[Chunk] = []
    pos = 0
    for heading, body in _sections(doc.text):
        words = body.split()
        if not words:
            continue
        step = max_words - overlap_words
        for start in range(0, len(words), step):
            window = words[start : start + max_words]
            text = (f"{heading}. " if heading else "") + " ".join(window)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}#{pos}",
                    doc_id=doc.doc_id,
                    source=doc.source,
                    text=text,
                    position=pos,
                    section=heading,
                )
            )
            pos += 1
            if start + max_words >= len(words):
                break
    return chunks


def chunk_documents(docs: list[Document], max_words: int = 120, overlap_words: int = 30) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, max_words, overlap_words))
    return out
