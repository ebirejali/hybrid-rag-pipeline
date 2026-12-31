from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    source: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    source: str
    text: str
    position: int
    section: str = ""


TEXT_SUFFIXES = {".md", ".markdown", ".txt"}


def _read_with_unstructured(path: Path) -> str:
    from unstructured.partition.auto import partition

    return "\n\n".join(str(el) for el in partition(filename=str(path)))


def load_documents(directory: str | Path, use_unstructured: bool = False) -> list[Document]:
    """Load .md/.txt directly. Other formats (pdf, docx, html) go through Unstructured when enabled."""
    docs: list[Document] = []
    for path in sorted(Path(directory).rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8")
        elif use_unstructured:
            text = _read_with_unstructured(path)
        else:
            continue
        docs.append(Document(doc_id=path.stem, source=path.name, text=text))
    return docs
