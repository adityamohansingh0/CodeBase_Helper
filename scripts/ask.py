#!/usr/bin/env python
"""RAG ask with few-shot + CoT + structured citations."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.pretty import Pretty

from codebase_helper.rag import ask, compare_prompt_modes

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(
    question: str = typer.Argument(...),
    k: int = typer.Option(5, "--k"),
    mode: str = typer.Option("fewshot_cot", "--mode", help="zero|fewshot|fewshot_cot"),
    compare: bool = typer.Option(False, "--compare", help="A/B zero vs fewshot vs fewshot_cot"),
) -> None:
    if compare:
        console.print(Pretty(compare_prompt_modes(question)))
        return
    result = ask(question, k=k, mode=mode)
    console.print_json(json.dumps(result.model_dump()))


if __name__ == "__main__":
    app()
