from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CodeChunk(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    symbol_name: str | None = None
    symbol_type: str | None = None
    language: str
    text: str
    docstring: str | None = None
    nlp: dict[str, Any] = Field(default_factory=dict)
