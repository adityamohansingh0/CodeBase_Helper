#!/usr/bin/env python
"""Index a repo into Azure AI Search (HNSW) or local FAISS."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from codebase_helper.config import get_settings
from codebase_helper.indexing import index_repository

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    path: Path | None = typer.Option(None, "--path", help="Repo root to index"),
) -> None:
    settings = get_settings()
    repo = path or Path(settings.repo_path)
    n = index_repository(repo, settings)
    console.print(
        f"Indexed [bold]{n}[/bold] chunks from {repo.resolve()} "
        f"(vector_backend={settings.vector_backend}, embedding_backend={settings.embedding_backend})"
    )


if __name__ == "__main__":
    app()
