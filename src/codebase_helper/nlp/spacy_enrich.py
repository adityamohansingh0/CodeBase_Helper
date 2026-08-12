from __future__ import annotations

from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def _load_spacy():
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' missing. "
            "Run: python -m spacy download en_core_web_sm"
        ) from exc


def extract_comments_and_docstrings(source: str, language: str) -> str:
    """Pull natural-language bits from source for spaCy enrichment."""
    parts: list[str] = []
    if language == "python":
        import ast

        try:
            tree = ast.parse(source)
            mod_doc = ast.get_docstring(tree)
            if mod_doc:
                parts.append(mod_doc)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    doc = ast.get_docstring(node)
                    if doc:
                        parts.append(doc)
        except SyntaxError:
            pass
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                parts.append(stripped.lstrip("# ").strip())
    else:
        for line in source.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("//"):
                parts.append(stripped.lstrip("#/ ").strip())
    return "\n".join(p for p in parts if p)


def enrich_text(text: str) -> dict[str, Any]:
    """Extract entities and noun chunks with spaCy."""
    if not text or not text.strip():
        return {"entities": [], "noun_chunks": [], "tokens": [], "pos": []}

    nlp = _load_spacy()
    doc = nlp(text[:5000])
    return {
        "entities": [{"text": ent.text, "label": ent.label_} for ent in doc.ents],
        "noun_chunks": [chunk.text for chunk in doc.noun_chunks][:50],
        "tokens": [t.text for t in doc if not t.is_space][:100],
        "pos": [t.pos_ for t in doc if not t.is_space][:100],
    }


def enrich_source(source: str, language: str) -> dict[str, Any]:
    nl = extract_comments_and_docstrings(source, language)
    meta = enrich_text(nl if nl.strip() else source[:500])
    meta["natural_language_excerpt"] = nl[:1000]
    return meta
