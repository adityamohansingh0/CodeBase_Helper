# Phase 8 — OpenSearch adapter + Langflow

## What we will build

1. **OpenSearch** implementation of the same `VectorStore` protocol (Docker local).
2. **Langflow** no-code graph that mirrors the LangGraph agent.

## Learning goals

- OpenSearch k-NN / HNSW plugin API
- Portability of retrieval behind an interface
- Langflow as visual LangChain/LangGraph-style composition

## Implementation plan

1. `docker-compose.yml` — OpenSearch + dashboards
2. `src/codebase_helper/vectorstore/opensearch_store.py` — HNSW knn_vector mapping, index, search
3. Config: `VECTOR_BACKEND=azure|opensearch`
4. Export / rebuild flow under `langflow/` documenting nodes: embed → retrieve → ReAct tools → structured out

## Done when

Same `index_repo` / `ask` / `agent` CLIs work with `VECTOR_BACKEND=opensearch`, and a Langflow flow reproduces the happy path visually.
