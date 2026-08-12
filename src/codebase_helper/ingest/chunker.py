from __future__ import annotations

import ast
import hashlib
from pathlib import Path

from codebase_helper.ingest.models import CodeChunk
from codebase_helper.ingest.walker import language_for


def _chunk_id(path: str, start_line: int, end_line: int, symbol_name: str | None) -> str:
    raw = f"{path}:{start_line}:{end_line}:{symbol_name or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _get_docstring(node: ast.AST) -> str | None:
    doc = ast.get_docstring(node)
    return doc.strip() if doc else None


def chunk_python_file(path: Path, repo_root: Path) -> list[CodeChunk]:
    source = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(repo_root).as_posix()
    chunks: list[CodeChunk] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [
            CodeChunk(
                id=_chunk_id(rel, 1, source.count("\n") + 1, None),
                path=rel,
                start_line=1,
                end_line=source.count("\n") + 1,
                symbol_name=None,
                symbol_type="file",
                language="python",
                text=source,
                docstring=None,
            )
        ]

    lines = source.splitlines()
    module_doc = _get_docstring(tree)
    if module_doc:
        end = 1
        for i, line in enumerate(lines[:40], start=1):
            if '"""' in line or "'''" in line:
                end = i
        chunks.append(
            CodeChunk(
                id=_chunk_id(rel, 1, end, "<module>"),
                path=rel,
                start_line=1,
                end_line=max(end, 1),
                symbol_name="<module>",
                symbol_type="module",
                language="python",
                text="\n".join(lines[:end]) or module_doc,
                docstring=module_doc,
            )
        )

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start) or start
            text = "\n".join(lines[start - 1 : end])
            symbol_type = "class" if isinstance(node, ast.ClassDef) else "function"
            chunks.append(
                CodeChunk(
                    id=_chunk_id(rel, start, end, node.name),
                    path=rel,
                    start_line=start,
                    end_line=end,
                    symbol_name=node.name,
                    symbol_type=symbol_type,
                    language="python",
                    text=text,
                    docstring=_get_docstring(node),
                )
            )

    if not chunks:
        chunks.append(
            CodeChunk(
                id=_chunk_id(rel, 1, len(lines) or 1, None),
                path=rel,
                start_line=1,
                end_line=len(lines) or 1,
                symbol_name=None,
                symbol_type="file",
                language="python",
                text=source,
                docstring=module_doc,
            )
        )
    return chunks


def chunk_generic_file(path: Path, repo_root: Path, window: int = 80) -> list[CodeChunk]:
    source = path.read_text(encoding="utf-8", errors="replace")
    rel = path.relative_to(repo_root).as_posix()
    lang = language_for(path)
    lines = source.splitlines()
    if not lines:
        return []

    chunks: list[CodeChunk] = []
    for start in range(0, len(lines), window):
        end = min(start + window, len(lines))
        text = "\n".join(lines[start:end])
        chunks.append(
            CodeChunk(
                id=_chunk_id(rel, start + 1, end, None),
                path=rel,
                start_line=start + 1,
                end_line=end,
                symbol_name=None,
                symbol_type="file",
                language=lang,
                text=text,
                docstring=None,
            )
        )
    return chunks


def chunk_file(path: Path, repo_root: Path) -> list[CodeChunk]:
    if path.suffix.lower() == ".py":
        return chunk_python_file(path, repo_root)
    return chunk_generic_file(path, repo_root)
