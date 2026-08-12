#!/usr/bin/env python
"""Run LangGraph / ReAct codebase agent."""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.pretty import Pretty

from codebase_helper.agent import run_langgraph_agent

app = typer.Typer(add_completion=False)
console = Console()


@app.command()
def main(question: str = typer.Argument(...)) -> None:
    result = run_langgraph_agent(question)
    console.print("[bold]Trace[/bold]")
    console.print(Pretty(result.get("trace", [])))
    console.print("[bold]Answer[/bold]")
    console.print_json(json.dumps(result.get("answer", {})))


if __name__ == "__main__":
    app()
