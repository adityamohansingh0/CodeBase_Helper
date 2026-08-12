from __future__ import annotations

from functools import lru_cache
from typing import Any

from codebase_helper.ingest.models import CodeChunk

_SPACY_MODEL = "en_core_web_sm"


@lru_cache(maxsize=1)
def _load_spacy():
    import spacy

    try:
        return spacy.load(_SPACY_MODEL)
    except OSError as exc:
        raise RuntimeError(
            f"spaCy model '{_SPACY_MODEL}' is not installed. "
            f"Run: python -m spacy download {_SPACY_MODEL}"
        ) from exc


def _ensure_nltk() -> None:
    import nltk

    resources = (
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    )
    for find_path, download_name in resources:
        try:
            nltk.data.find(find_path)
        except LookupError:
            ok = nltk.download(download_name, quiet=True)
            if not ok:
                raise RuntimeError(
                    f"Failed to download NLTK resource '{download_name}'. "
                    f"Run: python -c \"import nltk; nltk.download('{download_name}')\""
                )


def enrich_text(text: str | None) -> dict[str, Any]:
    if not text or not text.strip():
        return {
            "tokens_spacy": [],
            "pos_spacy": [],
            "tokens_nltk": [],
            "pos_nltk": [],
        }

    nlp = _load_spacy()
    doc = nlp(text[:5000])
    tokens_spacy = [t.text for t in doc if not t.is_space]
    pos_spacy = [t.pos_ for t in doc if not t.is_space]

    _ensure_nltk()
    from nltk import pos_tag, word_tokenize

    # preserve_line=True avoids sentence splitting; still needs punkt word models.
    tokens_nltk = word_tokenize(text[:5000], preserve_line=True)
    pos_nltk = [tag for _, tag in pos_tag(tokens_nltk)]

    return {
        "tokens_spacy": tokens_spacy[:100],
        "pos_spacy": pos_spacy[:100],
        "tokens_nltk": tokens_nltk[:100],
        "pos_nltk": pos_nltk[:100],
    }


def enrich_chunk(chunk: CodeChunk) -> CodeChunk:
    source = chunk.docstring or ""
    if not source and chunk.symbol_type in {"module", "function", "class"}:
        # Prefer natural-language parts; fall back to a short code preview.
        source = chunk.text[:500]
    chunk.nlp = enrich_text(source if source.strip() else chunk.text[:300])
    return chunk
