"""Chunk local documents into citable units ready for retrieval."""
from pathlib import Path
from collections.abc import Iterator

from .core import Chunk
from .office import chunk_docx, chunk_xlsx
from .plain import chunk_plain, chunk_text
from .pdf import chunk_pdf

__all__ = ["Chunk", "chunk_file", "chunk_docx", "chunk_xlsx", "chunk_pdf", "chunk_text", "SUPPORTED_FORMATS"]
_LOADERS = {
    ".docx": chunk_docx, ".xlsx": chunk_xlsx, ".pdf": chunk_pdf,
    ".txt": chunk_plain, ".md": chunk_plain,
}

SUPPORTED_FORMATS = tuple(sorted(_LOADERS))


def chunk_file(path: str | Path, *, source: str, max_chars: int = 1200) -> Iterator[Chunk]:
    """Use a stable corpus-relative identifier as source, e.g. 'hr/policy.docx'."""
    path = Path(path)
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file {path.name}. Supported: {', '.join(SUPPORTED_FORMATS)}")
    if not source.strip():
        raise ValueError("source must contain a stable file identifier")
    return loader(path, source=source, max_chars=max_chars)
