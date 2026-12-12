"""Data types shared by the Day 09 RAG scripts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

# Indexing and querying must use the same model, so both scripts import this constant.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# fastembed returns float32 arrays, but its type hints allow several dtypes.
Embedding = NDArray[Any]


@dataclass(frozen=True, slots=True)
class Article:
    doc_id: str
    category: str
    title: str
    content: str

    @property
    def text_to_embed(self) -> str:
        # The title carries a lot of meaning for short articles, so embed it with the body.
        return f"{self.title}\n\n{self.content}"


@dataclass(frozen=True, slots=True)
class SearchResult:
    doc_id: str
    category: str
    title: str
    content: str
    similarity: float
