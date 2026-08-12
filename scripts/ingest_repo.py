#!/usr/bin/env python
"""Phase 1 CLI: ingest a repo and write chunks JSONL."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from codebase_helper.ingest import ingest_repo

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    path: Path = typer.Option(..., "--path", help="Repository root to ingest"),
    out: Path = typer.Option(Path("artifacts/chunks.jsonl"), "--out", help="JSONL output path"),
    no_enrich: bool = typer.Option(False, "--no-enrich", help="Skip spaCy/NLTK enrichment"),
) -> None:
    chunks = ingest_repo(path, enrich=not no_enrich)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")

    table = Table(title="Ingest summary")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("repo", str(path.resolve()))
    table.add_row("chunks", str(len(chunks)))
    table.add_row("output", str(out.resolve()))
    by_type: dict[str, int] = {}
    for c in chunks:
        key = c.symbol_type or "unknown"
        by_type[key] = by_type.get(key, 0) + 1
    for k, v in sorted(by_type.items()):
        table.add_row(f"type:{k}", str(v))
    console.print(table)

    if chunks:
        sample = chunks[0]
        console.print(
            f"\nSample chunk: [bold]{sample.path}[/bold] "
            f"{sample.symbol_type}:{sample.symbol_name} "
            f"L{sample.start_line}-{sample.end_line}"
        )
        if sample.nlp:
            console.print(
                f"NLP tokens_spacy (first 10): {sample.nlp.get('tokens_spacy', [])[:10]}"
            )


if __name__ == "__main__":
    app()
