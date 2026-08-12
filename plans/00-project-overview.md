# Codebase Helper — Project Overview

## Goal

Build a **Codebase Helper** that indexes a repository, retrieves code via **Azure AI Search (HNSW)**, answers with **RAG (few-shot + CoT)**, then upgrades to a **ReAct / LangGraph** agent with **Azure OpenAI** function calling and structured outputs.

## Assumptions

- Azure subscription available.
- Chat + tools: **Azure OpenAI**.
- Primary vector store: **Azure AI Search**.
- Embeddings: local Hugging Face first, then **Azure ML Studio** fine-tune + deploy.
- OpenSearch: Phase 8 swap backend (same interface).
- Pinecone: out of scope unless added later.

## Architecture

```
repo → ingest (AST + spaCy/NLTK) → embeddings → Azure AI Search (HNSW)
                                                      ↓
user question → LangGraph ReAct agent → tools (search/read/list) → structured answer
```

## Repo layout

```
agentic-flow/
  plans/                 # these plan MDs
  src/codebase_helper/
    ingest/
    embeddings/
    vectorstore/
    rag/
    agent/
    schemas/
  notebooks/
  scripts/
  sample_repo/
  langflow/
```

## Phase order

| Phase | Plan file | Outcome |
|-------|-----------|---------|
| 1 | `01-ingest-nlp.md` | Chunked + enriched code units |
| 2 | `02-embeddings-azure-search.md` | Indexed vectors, HNSW query works |
| 3 | `03-rag-fewshot-cot.md` | Bare RAG answers with citations |
| 4 | `04-structured-output.md` | JSON schema answers |
| 5 | `05-react-agent.md` | Tool-using ReAct loop |
| 6 | `06-langgraph-langchain.md` | Graph orchestration |
| 7 | `07-azure-ml-finetune.md` | Fine-tuned embedding/intent on Azure ML |
| 8 | `08-opensearch-langflow.md` | OpenSearch adapter + Langflow mirror |

## CLI targets (end state)

- `python -m scripts.index_repo --path sample_repo`
- `python -m scripts.ask "How does X work?"`
- `python -m scripts.agent "Where is auth validated?"`

## Done when

You can index `sample_repo`, ask a question, get a cited answer, and run the agent path that calls search + read_file tools.
