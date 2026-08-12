# Phase 3 — Bare RAG (few-shot + CoT)

## What we will build

A **hand-written** RAG answerer (no LangChain yet): retrieve top-k → build prompt with few-shot examples + chain-of-thought instructions → Azure OpenAI completion → answer with citations.

## Learning goals

- Zero-shot vs few-shot prompting
- Chain-of-Thought (CoT) over retrieved context only
- RAG = retrieval + generation (facts from chunks, not invent)

## Implementation plan

1. `src/codebase_helper/rag/prompts.py`
   - System: answer only from context; refuse if missing
   - Few-shot: 2–3 (question, context snippet, reasoned answer + citations)
   - CoT instruction: list relevant files → reason → final answer

2. `src/codebase_helper/rag/retriever.py`
   - Thin wrapper over `VectorStore.similarity_search`

3. `src/codebase_helper/rag/answer.py`
   - `answer_question(question, k=5) -> str`
   - Azure OpenAI chat client

4. `scripts/ask.py` — CLI Q&A

## Prompt shape

```
[system]
[few-shot example 1]
[few-shot example 2]
[user]
Context:
<<<retrieved chunks with path:lines>>>
Question: ...
Think step by step. Cite path and line ranges.
```

## Done when

`python scripts/ask.py "Where is password checked?"` returns a reasoned answer citing `sample_repo` files.
