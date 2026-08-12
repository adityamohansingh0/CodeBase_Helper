from __future__ import annotations

from pathlib import Path
from typing import Any

from codebase_helper.config import get_settings
from codebase_helper.indexing.pipeline import search_code


def tool_search_code(query: str, k: int = 5) -> list[dict[str, Any]]:
    hits = search_code(query, k=k)
    return [h.model_dump() for h in hits]


def tool_read_file(path: str, start: int | None = None, end: int | None = None) -> dict[str, Any]:
    settings = get_settings()
    root = Path(settings.repo_path).resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):
        return {"error": "path escapes repo root"}
    if not target.exists():
        return {"error": f"file not found: {path}"}
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    s = 1 if start is None else max(1, start)
    e = len(lines) if end is None else min(len(lines), end)
    snippet = "\n".join(f"{i}|{lines[i - 1]}" for i in range(s, e + 1))
    return {"path": path, "start_line": s, "end_line": e, "content": snippet}


def tool_list_dir(path: str = ".") -> dict[str, Any]:
    settings = get_settings()
    root = Path(settings.repo_path).resolve()
    target = (root / path).resolve()
    if not str(target).startswith(str(root)):
        return {"error": "path escapes repo root"}
    if not target.exists():
        return {"error": f"path not found: {path}"}
    if target.is_file():
        return {"path": path, "entries": [target.name]}
    entries = sorted([p.name + ("/" if p.is_dir() else "") for p in target.iterdir()])
    return {"path": path, "entries": entries}


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Hybrid/vector search over the indexed codebase.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repo with optional line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start": {"type": "integer"},
                    "end": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories under a repo-relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "default": "."}},
            },
        },
    },
]


def dispatch_tool(name: str, arguments: dict[str, Any]) -> Any:
    if name == "search_code":
        return tool_search_code(**arguments)
    if name == "read_file":
        return tool_read_file(**arguments)
    if name == "list_dir":
        return tool_list_dir(**arguments)
    return {"error": f"unknown tool {name}"}
