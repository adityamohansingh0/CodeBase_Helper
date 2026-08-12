# Stretch: mapping VectorStore protocol → Pinecone / OpenSearch

This project’s runtime uses Azure AI Search + FAISS. The same protocol in
`src/codebase_helper/vectorstore/base.py` maps as follows:

## Protocol methods

| Method | Azure AI Search | FAISS (local) | Pinecone (exercise) | OpenSearch (exercise) |
|--------|-----------------|---------------|---------------------|------------------------|
| `ensure_index(dim)` | Create index + HNSW profile | `IndexFlatIP` | `create_index` | knn_vector mapping + HNSW |
| `upsert(ids, vectors, payloads)` | `upload_documents` | `index.add` | `upsert` | `_bulk` |
| `similarity_search(vector, k, query_text)` | `VectorizedQuery` + hybrid | `index.search` + keyword boost | `query` | knn + BM25 hybrid |

Implementations are intentionally not required for demo day.
