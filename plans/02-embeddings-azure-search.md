# Phase 2 — Embeddings + Azure AI Search (HNSW)

## What we will build

Embed `CodeChunk` texts and upsert them into **Azure AI Search** using an **HNSW** vector algorithm profile. Query with vector kNN.

## Learning goals

- Transformer embedding models (sentence-transformers / HF)
- HNSW vs exhaustive kNN
- Azure AI Search: index, vector profile, upsert, `VectorizedQuery`

## Implementation plan

1. `src/codebase_helper/embeddings/base.py` — `EmbeddingClient` protocol: `embed_documents`, `embed_query`
2. `src/codebase_helper/embeddings/local_hf.py` — local model (e.g. `sentence-transformers/all-MiniLM-L6-v2`, dim 384)
3. `src/codebase_helper/vectorstore/base.py` — `VectorStore` protocol: `ensure_index`, `upsert`, `similarity_search`
4. `src/codebase_helper/vectorstore/azure_search.py`
   - Create index with vector field + HNSW algorithm + profile
   - Fields: `id`, `path`, `start_line`, `end_line`, `symbol_name`, `content`, `content_vector`
   - Tunables: `m`, `efConstruction`, `efSearch`, metric `cosine`
5. `scripts/index_repo.py` — ingest → embed → upsert
6. `scripts/search_repo.py` — embed query → top-k hits

## Config (`.env`)

- `AZURE_SEARCH_ENDPOINT`
- `AZURE_SEARCH_API_KEY`
- `AZURE_SEARCH_INDEX_NAME`
- `EMBEDDING_MODEL_NAME`

## Exact Azure concepts used

- Vector search ranking / HNSW: https://learn.microsoft.com/en-us/azure/search/vector-search-ranking
- `HnswParameters`: `m`, `ef_construction`, `ef_search`, metric

## Done when

Indexing `sample_repo` and searching `"how does authenticate work?"` returns relevant chunks with paths and scores.
