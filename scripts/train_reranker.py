#!/usr/bin/env python
"""Train local PyTorch reranker (Phase 5)."""

from __future__ import annotations

import sys
from pathlib import Path

import typer

# allow running without installing training as a package
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.reranker.train_local import score_pair, train_reranker  # noqa: E402

app = typer.Typer(add_completion=False)


@app.command()
def main(
    data: Path = typer.Option(Path("training/reranker/data/pairs.jsonl"), "--data"),
    out: Path = typer.Option(Path("artifacts/reranker"), "--out"),
    epochs: int = typer.Option(8, "--epochs"),
) -> None:
    path = train_reranker(data, out, epochs=epochs)
    demo = score_pair(
        path,
        "where is password hashed",
        "def hash_password(password): return hashlib.sha256(password.encode()).hexdigest()",
    )
    print(f"Saved {path}")
    print(f"Demo relevance score: {demo:.4f}")


if __name__ == "__main__":
    app()
