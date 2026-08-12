from __future__ import annotations

from pathlib import Path

from codebase_helper.ingest.chunker import chunk_file
from codebase_helper.ingest.models import CodeChunk
from codebase_helper.ingest.nlp_enrich import enrich_chunk
from codebase_helper.ingest.walker import iter_source_files


def ingest_repo(root: Path | str, *, enrich: bool = True) -> list[CodeChunk]:
    repo_root = Path(root).resolve()
    if not repo_root.exists() or not repo_root.is_dir():
        raise FileNotFoundError(f"Repo path not found: {repo_root}")

    chunks: list[CodeChunk] = []
    for path in iter_source_files(repo_root):
        for chunk in chunk_file(path, repo_root):
            if enrich:
                enrich_chunk(chunk)
            chunks.append(chunk)
    return chunks
