#!/usr/bin/env python
"""Phase 1 CLI: spaCy enrich sample files + NLTK-normalize a query."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.pretty import Pretty

from codebase_helper.nlp import enrich_source, normalize_query

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    repo: Path = typer.Option(Path("samples/mini_repo"), "--repo"),
    query: str = typer.Option("How does authentication work in this codebase?", "--query"),
    limit: int = typer.Option(5, "--limit", help="Max files to enrich"),
) -> None:
    files = sorted(p for p in repo.rglob("*") if p.is_file() and p.suffix in {".py", ".md"})
    console.print(f"[bold]Enriching up to {limit} files from {repo}[/bold]\n")
    for path in files[:limit]:
        text = path.read_text(encoding="utf-8", errors="replace")
        lang = "python" if path.suffix == ".py" else "text"
        meta = enrich_source(text, lang)
        console.print(f"[cyan]{path.relative_to(repo)}[/cyan]")
        console.print(Pretty({"entities": meta["entities"], "noun_chunks": meta["noun_chunks"][:10]}))
        console.print()

    console.print("[bold]NLTK query normalize[/bold]")
    console.print(Pretty(normalize_query(query)))


if __name__ == "__main__":
    app()
