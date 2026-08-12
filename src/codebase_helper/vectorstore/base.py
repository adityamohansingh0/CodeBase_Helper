from __future__ import annotations

from typing import Any, Protocol

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorStore(Protocol):
    def ensure_index(self, dimension: int) -> None: ...

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None: ...

    def similarity_search(
        self,
        vector: list[float],
        k: int = 5,
        *,
        query_text: str | None = None,
    ) -> list[SearchHit]: ...
