from __future__ import annotations

from functools import lru_cache


def _ensure_nltk() -> None:
    import nltk

    resources = (
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
    )
    for find_path, download_name in resources:
        try:
            nltk.data.find(find_path)
        except LookupError:
            ok = nltk.download(download_name, quiet=True)
            if not ok:
                raise RuntimeError(f"Failed to download NLTK resource '{download_name}'")


@lru_cache(maxsize=1)
def _stopwords() -> set[str]:
    _ensure_nltk()
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def normalize_query(query: str) -> dict[str, object]:
    """Tokenize and stopword-filter a natural-language question (NLTK)."""
    _ensure_nltk()
    from nltk import word_tokenize

    raw_tokens = word_tokenize(query, preserve_line=True)
    stops = _stopwords()
    filtered = [
        t.lower()
        for t in raw_tokens
        if t.isalnum() and t.lower() not in stops and len(t) > 1
    ]
    return {
        "original": query,
        "tokens": raw_tokens,
        "normalized_tokens": filtered,
        "normalized_query": " ".join(filtered),
    }
