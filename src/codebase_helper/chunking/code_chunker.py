from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from codebase_helper.nlp.spacy_enrich import enrich_source

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    "dist",
    "build",
}

EXT_LANG = {
    ".py": "python",
    ".md": "markdown",
    ".txt": "text",
    ".ts": "typescript",
    ".js": "javascript",
}


class CodeChunk(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    symbol_type: str | None = None
    language: str
    content: str
    spacy_tags: dict[str, Any] = Field(default_factory=dict)


def _id(path: str, start: int, end: int, symbol: str | None) -> str:
    return hashlib.sha1(f"{path}:{start}:{end}:{symbol or ''}".encode()).hexdigest()[:16]


def iter_files(root: Path) -> list[Path]:
    root = root.resolve()
    out: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(p in SKIP_DIRS for p in path.parts):
            continue
        if path.suffix.lower() not in EXT_LANG:
            continue
        out.append(path)
    return sorted(out)


def chunk_python(path: Path, rel: str, source: str) -> list[CodeChunk]:
    lines = source.splitlines()
    chunks: list[CodeChunk] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [
            CodeChunk(
                id=_id(rel, 1, len(lines) or 1, None),
                path=rel,
                start_line=1,
                end_line=len(lines) or 1,
                symbol=None,
                symbol_type="file",
                language="python",
                content=source,
            )
        ]

    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        chunks.append(
            CodeChunk(
                id=_id(rel, 1, 1, "<module>"),
                path=rel,
                start_line=1,
                end_line=1,
                symbol="<module>",
                symbol_type="module",
                language="python",
                content=mod_doc,
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = node.lineno
            end = getattr(node, "end_lineno", start) or start
            text = "\n".join(lines[start - 1 : end])
            chunks.append(
                CodeChunk(
                    id=_id(rel, start, end, node.name),
                    path=rel,
                    start_line=start,
                    end_line=end,
                    symbol=node.name,
                    symbol_type="class" if isinstance(node, ast.ClassDef) else "function",
                    language="python",
                    content=text,
                )
            )
    if not chunks:
        chunks.append(
            CodeChunk(
                id=_id(rel, 1, len(lines) or 1, None),
                path=rel,
                start_line=1,
                end_line=len(lines) or 1,
                symbol=None,
                symbol_type="file",
                language="python",
                content=source,
            )
        )
    return chunks


def chunk_window(path: Path, rel: str, source: str, language: str, window: int = 80) -> list[CodeChunk]:
    lines = source.splitlines()
    if not lines:
        return []
    chunks: list[CodeChunk] = []
    for start in range(0, len(lines), window):
        end = min(start + window, len(lines))
        chunks.append(
            CodeChunk(
                id=_id(rel, start + 1, end, None),
                path=rel,
                start_line=start + 1,
                end_line=end,
                symbol=None,
                symbol_type="file",
                language=language,
                content="\n".join(lines[start:end]),
            )
        )
    return chunks


def chunk_file(path: Path, repo_root: Path, *, enrich: bool = True) -> list[CodeChunk]:
    source = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(repo_root).as_posix()
    lang = EXT_LANG[path.suffix.lower()]
    if lang == "python":
        chunks = chunk_python(path, rel, source)
    else:
        chunks = chunk_window(path, rel, source, lang)
    if enrich:
        file_tags = enrich_source(source, lang)
        for c in chunks:
            c.spacy_tags = file_tags
    return chunks


def chunk_repo(repo_root: Path | str, *, enrich: bool = True) -> list[CodeChunk]:
    root = Path(repo_root).resolve()
    chunks: list[CodeChunk] = []
    for path in iter_files(root):
        chunks.extend(chunk_file(path, root, enrich=enrich))
    return chunks
