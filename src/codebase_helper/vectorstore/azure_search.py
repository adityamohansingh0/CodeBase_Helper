from __future__ import annotations

from typing import Any

from azure.core.credentials import AzureKeyCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    HnswParameters,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery

from codebase_helper.config import Settings, get_settings
from codebase_helper.vectorstore.base import SearchHit


class AzureSearchVectorStore:
    """Azure AI Search with HNSW vector algorithm + hybrid keyword search."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        if not self.settings.has_azure_search:
            raise RuntimeError(
                "Azure AI Search not configured. "
                "Set AZURE_SEARCH_ENDPOINT and AZURE_SEARCH_API_KEY."
            )
        cred = AzureKeyCredential(self.settings.azure_search_api_key)
        self.index_name = self.settings.azure_search_index_name
        self.index_client = SearchIndexClient(self.settings.azure_search_endpoint, cred)
        self.search_client = SearchClient(
            self.settings.azure_search_endpoint, self.index_name, cred
        )
        self._dim: int | None = None

    def ensure_index(self, dimension: int) -> None:
        self._dim = dimension
        fields = [
            SimpleField(name="id", type=SearchFieldDataType.String, key=True),
            SearchableField(name="content", type=SearchFieldDataType.String),
            SearchableField(name="path", type=SearchFieldDataType.String, filterable=True),
            SimpleField(name="start_line", type=SearchFieldDataType.Int32),
            SimpleField(name="end_line", type=SearchFieldDataType.Int32),
            SearchableField(name="symbol", type=SearchFieldDataType.String, filterable=True),
            SearchableField(name="spacy_tags", type=SearchFieldDataType.String),
            SearchField(
                name="content_vector",
                type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                searchable=True,
                vector_search_dimensions=dimension,
                vector_search_profile_name="hnsw-profile",
            ),
        ]
        vector_search = VectorSearch(
            algorithms=[
                HnswAlgorithmConfiguration(
                    name="hnsw-algo",
                    parameters=HnswParameters(
                        m=4,
                        ef_construction=400,
                        ef_search=500,
                        metric="cosine",
                    ),
                )
            ],
            profiles=[
                VectorSearchProfile(name="hnsw-profile", algorithm_configuration_name="hnsw-algo")
            ],
        )
        index = SearchIndex(name=self.index_name, fields=fields, vector_search=vector_search)
        self.index_client.create_or_update_index(index)

    def upsert(
        self,
        ids: list[str],
        vectors: list[list[float]],
        payloads: list[dict[str, Any]],
    ) -> None:
        docs = []
        for doc_id, vector, payload in zip(ids, vectors, payloads, strict=True):
            docs.append(
                {
                    "id": doc_id,
                    "content": payload.get("content", ""),
                    "path": payload.get("path", ""),
                    "start_line": int(payload.get("start_line", 0)),
                    "end_line": int(payload.get("end_line", 0)),
                    "symbol": payload.get("symbol") or "",
                    "spacy_tags": str(payload.get("spacy_tags", {})),
                    "content_vector": vector,
                }
            )
        if docs:
            self.search_client.upload_documents(docs)

    def similarity_search(
        self,
        vector: list[float],
        k: int = 5,
        *,
        query_text: str | None = None,
    ) -> list[SearchHit]:
        vector_query = VectorizedQuery(
            vector=vector,
            k_nearest_neighbors=k,
            fields="content_vector",
        )
        results = self.search_client.search(
            search_text=query_text or None,
            vector_queries=[vector_query],
            top=k,
        )
        hits: list[SearchHit] = []
        for r in results:
            hits.append(
                SearchHit(
                    id=r["id"],
                    path=r.get("path", ""),
                    start_line=int(r.get("start_line", 0)),
                    end_line=int(r.get("end_line", 0)),
                    symbol=r.get("symbol") or None,
                    content=r.get("content", ""),
                    score=float(r.get("@search.score", 0.0)),
                    metadata=dict(r),
                )
            )
        return hits
