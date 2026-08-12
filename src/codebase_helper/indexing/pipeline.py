from __future__ import annotations

import json
from pathlib import Path

from codebase_helper.chunking.code_chunker import CodeChunk, chunk_repo
from codebase_helper.config import Settings, get_settings
from codebase_helper.embeddings import get_embedding_client
from codebase_helper.nlp.nltk_query import normalize_query
from codebase_helper.vectorstore import SearchHit, get_vector_store


def _payload(chunk: CodeChunk) -> dict:
    return {
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "content": chunk.content,
        "spacy_tags": chunk.spacy_tags,
        "language": chunk.language,
        "symbol_type": chunk.symbol_type,
    }


def index_repository(repo_path: str | Path | None = None, settings: Settings | None = None) -> int:
    settings = settings or get_settings()
    root = Path(repo_path or settings.repo_path).resolve()
    chunks = chunk_repo(root, enrich=True)
    if not chunks:
        return 0

    embedder = get_embedding_client(settings)
    store = get_vector_store(settings)
    texts = [c.content for c in chunks]
    vectors = embedder.embed_documents(texts)
    dim = len(vectors[0])
    store.ensure_index(dim)
    store.upsert(
        ids=[c.id for c in chunks],
        vectors=vectors,
        payloads=[_payload(c) for c in chunks],
    )

    out = Path("artifacts/chunks.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(c.model_dump_json() + "\n")
    return len(chunks)


def search_code(query: str, k: int = 5, settings: Settings | None = None) -> list[SearchHit]:
    settings = settings or get_settings()
    norm = normalize_query(query)
    q = str(norm["normalized_query"]) or query
    embedder = get_embedding_client(settings)
    store = get_vector_store(settings)
    vector = embedder.embed_query(q)
    return store.similarity_search(vector, k=k, query_text=q)
