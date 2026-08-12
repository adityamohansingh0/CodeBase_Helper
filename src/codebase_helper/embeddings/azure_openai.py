from __future__ import annotations

import hashlib
import math
from pathlib import Path

from openai import AzureOpenAI

from codebase_helper.config import Settings, get_settings


class LocalHashEmbeddings:
    """Deterministic offline embeddings for FAISS demos without Azure OpenAI."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = text.lower().split() or [""]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            for i in range(0, min(len(digest), self.dim // 4) * 4, 4):
                idx = int.from_bytes(digest[i : i + 4], "little") % self.dim
                vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._one(text)


class AzureOpenAIEmbeddings:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.has_azure_embeddings:
            raise RuntimeError(
                "Azure OpenAI embeddings not configured. "
                "Set AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, "
                "AZURE_OPENAI_EMBEDDING_DEPLOYMENT."
            )
        self.client = AzureOpenAI(
            azure_endpoint=self.settings.azure_openai_endpoint,
            api_key=self.settings.azure_openai_api_key,
            api_version=self.settings.azure_openai_api_version,
        )
        self.deployment = self.settings.azure_openai_embedding_deployment

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(model=self.deployment, input=texts)
        return [item.embedding for item in resp.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def get_embedding_client(settings: Settings | None = None):
    settings = settings or get_settings()
    if settings.embedding_backend == "azure" and settings.has_azure_embeddings:
        return AzureOpenAIEmbeddings(settings)
    return LocalHashEmbeddings(dim=384)
