from __future__ import annotations

import json
import re
from typing import Any

from openai import AzureOpenAI
from pydantic import BaseModel, Field

from codebase_helper.config import Settings, get_settings
from codebase_helper.indexing.pipeline import search_code
from codebase_helper.rag.prompts import build_rag_messages, format_hit_context


class Citation(BaseModel):
    path: str
    start_line: int
    end_line: int


class StructuredAnswer(BaseModel):
    answer: str
    reasoning: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = 0.0


def _offline_answer(question: str, hits) -> StructuredAnswer:
    if not hits:
        return StructuredAnswer(
            answer="I cannot find relevant code in the index for that question.",
            reasoning=["No retrieval hits."],
            citations=[],
            confidence=0.1,
        )
    top = hits[0]
    return StructuredAnswer(
        answer=(
            f"Based on retrieved code in `{top.path}` "
            f"(L{top.start_line}-{top.end_line}"
            f"{', ' + top.symbol if top.symbol else ''}): "
            f"see the snippet for details related to '{question}'."
        ),
        reasoning=[
            f"Retrieved {len(hits)} chunks via vector/hybrid search.",
            f"Top hit score={top.score:.4f} at {top.path}.",
            "Offline mode: Azure OpenAI chat not configured; synthesized from retrieval.",
        ],
        citations=[
            Citation(path=h.path, start_line=h.start_line, end_line=h.end_line) for h in hits[:3]
        ],
        confidence=min(0.85, max(0.3, float(hits[0].score))),
    )


def _parse_json_answer(text: str) -> StructuredAnswer:
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return StructuredAnswer(answer=text, reasoning=[], citations=[], confidence=0.4)
        data = json.loads(match.group(0))
    return StructuredAnswer.model_validate(data)


def ask(
    question: str,
    *,
    k: int = 5,
    mode: str = "fewshot_cot",
    settings: Settings | None = None,
) -> StructuredAnswer:
    settings = settings or get_settings()
    hits = search_code(question, k=k, settings=settings)
    contexts = [
        format_hit_context(h.path, h.start_line, h.end_line, h.symbol, h.content) for h in hits
    ]

    if not settings.has_azure_openai:
        return _offline_answer(question, hits)

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )
    messages = build_rag_messages(question, contexts, mode=mode)
    resp = client.chat.completions.create(
        model=settings.azure_openai_chat_deployment,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    content = resp.choices[0].message.content or "{}"
    return _parse_json_answer(content)


def compare_prompt_modes(question: str, settings: Settings | None = None) -> dict[str, Any]:
    modes = ("zero", "fewshot", "fewshot_cot")
    return {m: ask(question, mode=m, settings=settings).model_dump() for m in modes}
