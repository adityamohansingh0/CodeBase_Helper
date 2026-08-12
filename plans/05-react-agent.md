# Phase 5 — ReAct agent + tools

## What we will build

A hand-rolled **ReAct** loop: Thought → Action (tool) → Observation, using Azure OpenAI function/tool calling.

## Learning goals

- ReAct (Yao et al.)
- Tool schemas and multi-step retrieval
- When RAG-only fails vs agent (need read_file for full context)

## Tools

| Tool | Purpose |
|------|---------|
| `search_code` | Vector search over Azure AI Search |
| `read_file` | Read path with optional line range from the repo root |
| `list_symbols` | List indexed symbol names for a path / prefix |

## Implementation plan

1. `src/codebase_helper/agent/tools.py` — tool implementations + OpenAI tool schemas
2. `src/codebase_helper/agent/react.py` — loop with max steps, message history
3. Final step: produce `CodeAnswer` structured output
4. `scripts/agent.py` — CLI

## Done when

Question like `"Trace how login fails"` triggers search → read_file → structured cited answer.
