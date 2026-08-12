from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    repo_path: str = "samples/mini_repo"

    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_chat_deployment: str = ""
    azure_openai_embedding_deployment: str = ""

    azure_search_endpoint: str = ""
    azure_search_api_key: str = ""
    azure_search_index_name: str = "codebase-helper"

    vector_backend: str = "faiss"  # faiss | azure
    faiss_index_path: str = "artifacts/faiss_index"
    embedding_dim: int = 1536
    embedding_backend: str = "local_hash"  # azure | local_hash

    azure_ml_subscription_id: str = ""
    azure_ml_resource_group: str = ""
    azure_ml_workspace: str = ""
    reranker_model_path: str = "artifacts/reranker"

    @property
    def has_azure_openai(self) -> bool:
        return bool(
            self.azure_openai_endpoint
            and self.azure_openai_api_key
            and self.azure_openai_chat_deployment
        )

    @property
    def has_azure_embeddings(self) -> bool:
        return bool(
            self.azure_openai_endpoint
            and self.azure_openai_api_key
            and self.azure_openai_embedding_deployment
        )

    @property
    def has_azure_search(self) -> bool:
        return bool(self.azure_search_endpoint and self.azure_search_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
