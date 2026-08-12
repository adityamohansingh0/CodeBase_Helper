from __future__ import annotations

from codebase_helper.config import Settings, get_settings
from codebase_helper.vectorstore.azure_search import AzureSearchVectorStore
from codebase_helper.vectorstore.base import SearchHit, VectorStore
from codebase_helper.vectorstore.faiss_local import FaissLocalStore


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    settings = settings or get_settings()
    if settings.vector_backend == "azure" and settings.has_azure_search:
        return AzureSearchVectorStore(settings)
    return FaissLocalStore(settings.faiss_index_path)


__all__ = [
    "AzureSearchVectorStore",
    "FaissLocalStore",
    "SearchHit",
    "VectorStore",
    "get_vector_store",
]
