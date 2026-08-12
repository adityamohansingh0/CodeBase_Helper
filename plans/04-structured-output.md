# Phase 4 — Structured output (function calling / JSON schema)

## What we will build

Force RAG (and later agent) answers into a validated JSON schema via Azure OpenAI structured outputs / tool calling.

## Learning goals

- OpenAI-style function calling / tools
- Structured outputs with JSON Schema
- Pydantic models as the contract

## Implementation plan

1. `src/codebase_helper/schemas/answer.py`
   ```python
   class Citation(BaseModel):
       path: str
       start_line: int
       end_line: int
       quote: str | None = None

   class CodeAnswer(BaseModel):
       answer: str
       reasoning_steps: list[str]
       citations: list[Citation]
       confidence: float  # 0..1
   ```

2. Wire Azure OpenAI `response_format` / parsed parse to `CodeAnswer`
3. Update `rag/answer.py` and later agent final node to return `CodeAnswer`
4. CLI prints pretty JSON

## Done when

Every `ask` / agent final response validates as `CodeAnswer` (invalid JSON fails loudly).
