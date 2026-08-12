from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from codebase_helper.vectorstore.base import SearchHit


class FaissLocalStore:
    """Offline kNN twin of Azure AI Search for local learning/demos."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self._index = None
        self._payloads: list[dict[str, Any]] = []
        self._ids: list[str] = []
        self._dim: int | None = None
        self._load()

    def _index_file(self) -> Path:
        return self.path / "index.faiss"

    def _meta_file(self) -> Path:
        return self.path / "meta.json"

    def _load(self) -> None:
        meta_path = self._meta_file()
        index_path = self._index_file()
        if not meta_path.exists() or not index_path.exists():
            return
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._ids = meta["ids"]
        self._payloads = meta["payloads"]
        self._dim = meta["dim"]
        import faiss

        self._index = faiss.read_index(str(index_path))

    def ensure_index(self, dimension: int) -> None:
        import faiss

        self._dim = dimension
        self._index = faiss.IndexFlatIP(dimension)
        self._ids = []
        self._payloads = []

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        import faiss

        if not vectors:
            return
        dim = len(vectors[0])
        if self._index is None or self._dim != dim or self._index.ntotal == 0:
            self.ensure_index(dim)
        assert self._index is not None
        arr = np.array(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr = arr / norms
        self._index.add(arr)
        self._ids.extend(ids)
        self._payloads.extend(payloads)
        faiss.write_index(self._index, str(self._index_file()))
        self._meta_file().write_text(
            json.dumps({"ids": self._ids, "payloads": self._payloads, "dim": self._dim}),
            encoding="utf-8",
        )

    def similarity_search(
        self,
        vector: list[float],
        k: int = 5,
        *,
        query_text: str | None = None,
    ) -> list[SearchHit]:
        if self._index is None or self._index.ntotal == 0:
            return []
        q = np.array([vector], dtype=np.float32)
        q = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
        scores, idxs = self._index.search(q, min(k, self._index.ntotal))
        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], idxs[0], strict=True):
            if idx < 0:
                continue
            payload = self._payloads[idx]
            hits.append(
                SearchHit(
                    id=self._ids[idx],
                    path=payload.get("path", ""),
                    start_line=int(payload.get("start_line", 0)),
                    end_line=int(payload.get("end_line", 0)),
                    symbol=payload.get("symbol"),
                    content=payload.get("content", ""),
                    score=float(score),
                    metadata=payload,
                )
            )
        if query_text:
            q_terms = set(query_text.lower().split())
            for h in hits:
                overlap = len(q_terms & set(h.content.lower().split()))
                h.score = h.score + 0.01 * overlap
            hits.sort(key=lambda x: x.score, reverse=True)
        return hits
