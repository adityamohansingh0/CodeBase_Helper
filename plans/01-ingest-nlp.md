# Phase 1 — Repo ingest + NLP (spaCy / NLTK)

## What we will build

A pipeline that walks a repository, chunks code into retrieval units, and enriches each unit with classical NLP metadata.

## Learning goals

- spaCy: `Doc` / `Token` / `Span`, tokenization, POS, simple entity-like patterns on comments/docstrings
- NLTK: tokenization / POS parity on the same text (teaching comparison)
- AST-based chunking for Python (function / class boundaries)

## Implementation plan

1. Create `src/codebase_helper/ingest/walker.py`
   - Walk directory tree
   - Skip `.git`, `venv`, `node_modules`, `__pycache__`, binary files
   - Allowlist extensions: `.py`, `.md`, `.txt`, `.ts`, `.js` (Python AST primary; others = file/sliding window)

2. Create `src/codebase_helper/ingest/chunker.py`
   - Python: `ast` parse → one chunk per function/class (+ module docstring chunk)
   - Record `path`, `start_line`, `end_line`, `symbol_name`, `symbol_type`, `language`, `text`

3. Create `src/codebase_helper/ingest/nlp_enrich.py`
   - Run spaCy `en_core_web_sm` on docstring + leading comments
   - Run NLTK word_tokenize + pos_tag on the same strings
   - Attach: `tokens_spacy`, `pos_spacy`, `tokens_nltk`, `pos_nltk`, `docstring`

4. Create `src/codebase_helper/ingest/pipeline.py`
   - `ingest_repo(root: Path) -> list[CodeChunk]`

5. Create `scripts/ingest_repo.py`
   - CLI: print chunk count + write `artifacts/chunks.jsonl`

6. Add `sample_repo/` fixture with a few Python modules to index while learning

## Data model

```python
@dataclass
class CodeChunk:
    id: str
    path: str
    start_line: int
    end_line: int
    symbol_name: str | None
    symbol_type: str | None  # module | function | class | file
    language: str
    text: str
    docstring: str | None
    nlp: dict  # spaCy + NLTK fields
```

## Done when

`python scripts/ingest_repo.py --path sample_repo` writes JSONL with chunks and NLP fields populated.
