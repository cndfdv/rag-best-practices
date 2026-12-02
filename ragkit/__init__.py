"""Chunk local documents into citable units ready for retrieval."""
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from .core import Chunk
from .office import chunk_docx, chunk_xlsx
from .pdf import chunk_pdf
from .plain import chunk_plain, chunk_text
from .semantic import chunk_semantic
from .sentences import ProseSplitter, pack_sentences
from .strategies import SemanticPolicy

__all__ = ["Chunk", "chunk_file", "chunk_docx", "chunk_xlsx", "chunk_pdf", "chunk_text", "chunk_semantic", "pack_sentences", "ProseSplitter", "SemanticPolicy", "SUPPORTED_FORMATS"]
_LOADERS = {
    ".docx": chunk_docx, ".xlsx": chunk_xlsx, ".pdf": chunk_pdf,
    ".txt": chunk_plain, ".md": chunk_plain,
}

SUPPORTED_FORMATS = tuple(sorted(_LOADERS))


def chunk_file(
    path: str | Path, *, source: str, max_chars: int = 1200,
    semantic: SemanticPolicy | None = None,
    split_prose: ProseSplitter | Literal["auto"] | None = "auto",
) -> Iterator[Chunk]:
    """Chunk a file with a stable source identifier, e.g. 'hr/policy.docx'.

    Text, Markdown and Word prose use sentence packing; PDFs use page lines.
    Pass split_prose=None for former
    boundaries, or semantic to select embedding-based boundaries.
    Spreadsheet rows always use their structural boundaries.
    """
    path = Path(path)
    loader = _LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file {path.name}. Supported: {', '.join(SUPPORTED_FORMATS)}")
    if not source.strip():
        raise ValueError("source must contain a stable file identifier")
    if loader is chunk_xlsx:
        return chunk_xlsx(path, source=source, max_chars=max_chars)
    if split_prose == "auto":
        return loader(path, source=source, max_chars=max_chars, semantic=semantic)
    return loader(path, source=source, max_chars=max_chars,
                  semantic=semantic, split_prose=split_prose)
