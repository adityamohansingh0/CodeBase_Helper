# Phase 6 — LangGraph + LangChain

## What we will build

Replace the hand-rolled ReAct loop with a **LangGraph** state machine; use **LangChain** retriever/tool adapters around existing Azure search + tools.

## Learning goals

- LangChain abstractions (retriever, tools)
- LangGraph: state, nodes, edges, cycles, checkpointing (optional memory)

## Implementation plan

1. Wrap `search_code` / `read_file` / `list_symbols` as LangChain `@tool`s
2. Wrap Azure vector search as a LangChain `Retriever`
3. `src/codebase_helper/agent/graph.py`
   - State: messages, citations accumulator
   - Nodes: agent (LLM+tools), tools, finalize_structured
4. Keep Phase 5 `react.py` for comparison / learning

## Done when

`scripts/agent.py --backend langgraph` matches Phase 5 behavior on the same questions.
