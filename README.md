# Codebase Helper

End-to-end **codebase Q&A** system: index a repository, retrieve code with vector search, answer with **RAG** (few-shot + chain-of-thought), and escalate to a **ReAct / LangGraph** agent with tools.

Built as a learn-by-building project covering NLP, embeddings, HNSW/kNN retrieval, prompting, agents, Azure AI Search / Azure OpenAI / Azure ML, FastAPI, and React.

---

## Features

- **Phase 1 — NLP:** spaCy enrichment on docstrings/comments; NLTK query normalization  
- **Phase 2 — Indexing:** AST-aware chunking → embeddings → FAISS (local) or Azure AI Search (HNSW)  
- **Phase 3 — RAG:** few-shot + CoT prompts → structured JSON answers with citations  
- **Phase 4 — Agent:** ReAct loop with `search_code`, `read_file`, `list_dir` (LangGraph)  
- **Phase 5 — Reranker:** PyTorch `Dataset` / `DataLoader` training + Azure ML job sketch  
- **Phase 6 — Product surface:** FastAPI (`/ask`, `/agent`) + React UI + LangChain retriever + Langflow canvas  

---

## Architecture

```
Repo files
   → chunk + spaCy enrich
   → embed (Azure OpenAI or local hash)
   → FAISS / Azure AI Search (HNSW)
         ↑
User question → NLTK normalize → retrieve top-k
         → RAG (few-shot + CoT)  OR  ReAct agent (tools)
         → StructuredAnswer { answer, reasoning, citations, confidence }
```

---

## Tech stack

| Area | Tools |
|------|--------|
| NLP | spaCy, NLTK |
| ML | PyTorch, NumPy, FAISS |
| LLM / RAG | Azure OpenAI, LangChain, LangGraph |
| Vector search | FAISS, Azure AI Search (HNSW) |
| Cloud | Azure ML (reranker job sketch) |
| API / UI | FastAPI, React (Vite), Langflow JSON |

---

## Quick start (local / offline)

Defaults work **without Azure keys** (`VECTOR_BACKEND=faiss`, `EMBEDDING_BACKEND=local_hash`).

```powershell
git clone https://github.com/adityamohansingh0/codebase-helper.git
cd codebase-helper

python -m venv .venv
.\.venv\Scripts\activate
pip install -e . --no-build-isolation
python -m spacy download en_core_web_sm
copy .env.example .env

# Index the sample repo
python scripts/index_repo.py --path samples/mini_repo

# Ask (RAG)
python scripts/ask.py "How does authentication work?"

# Agent (ReAct)
python scripts/run_agent.py "Where is the password checked?"
```

### API + frontend

```powershell
# Terminal 1 — API
uvicorn codebase_helper.api.main:app --reload

# Terminal 2 — React UI
cd frontend
npm install
npm run dev
```

Open **http://127.0.0.1:5173** (proxies `/api` → `:8000`).  
API docs: **http://127.0.0.1:8000/docs**

---

## Phase demos

```powershell
python scripts/phase1_nlp.py --repo samples/mini_repo
python scripts/index_repo.py --path samples/mini_repo
python scripts/ask.py "How does authentication work?"
python scripts/run_agent.py "Where is the password checked?"
python scripts/train_reranker.py
```

Langflow canvas: [`langflow/codebase_helper.json`](langflow/codebase_helper.json)

---

## Azure setup (optional)

Copy `.env.example` → `.env` and set:

| Variable | Purpose |
|----------|---------|
| `AZURE_OPENAI_*` | Chat + embeddings deployments |
| `AZURE_SEARCH_*` | AI Search index (HNSW) |
| `AZURE_ML_*` | Submit reranker training job |

Then:

```env
EMBEDDING_BACKEND=azure
VECTOR_BACKEND=azure
```

Re-run `index_repo` after switching backends.

---

## Project layout

```
src/codebase_helper/
  nlp/           # spaCy + NLTK
  chunking/      # AST / window chunker
  embeddings/    # Azure OpenAI + local hash
  vectorstore/   # FAISS + Azure AI Search
  indexing/      # index + search pipeline
  rag/           # prompts + ask + LangChain retriever
  agent/         # tools + ReAct + LangGraph
  api/           # FastAPI
frontend/        # React (Vite) UI
samples/mini_repo/
scripts/
training/reranker/
langflow/
plans/           # phase-by-phase learning notes
```

---

## Sample questions

- How does authentication work?  
- Where is the password hashed?  
- How are users stored?  

---

## License

MIT (or update as preferred).
