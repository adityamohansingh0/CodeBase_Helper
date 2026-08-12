# Codebase Helper — Complete Study Notes (Easy Explanations)

> **Import to Notion:** New page → `⋯` → Import → Markdown → this file.  
> **Repo:** https://github.com/adityamohansingh0/CodeBase_Helper  
> **How to study:** Read one section at a time. After each phase, explain it out loud in your own words.

---

# How to read these notes

Every section has:

1. **In plain English** — what it means  
2. **Why we need it** — what problem it solves  
3. **How this project does it** — exact files / flow  
4. **Important code** — snippets worth remembering  
5. **Say this in an interview** — one clean sentence  

---

# 0. What is this project? (start here)

### In plain English

Imagine you join a new company and the codebase is huge. Instead of digging through files yourself, you ask:

> “Where is the password checked?”

This project finds the right code, reads it, and answers with **citations** (file + line numbers).

### Why that is hard

- ChatGPT alone may **hallucinate** (invent APIs that don’t exist in *your* repo).  
- Grep alone needs exact keywords and doesn’t “understand” the question.  
- So we combine **search over your code** + **an LLM that only answers from retrieved snippets**.

### What you built (pipeline)

1. Break the repo into small pieces (**chunks**)  
2. Turn each piece into numbers (**embeddings**)  
3. Store them so “similar meaning” can be found fast (**vector store**)  
4. For a question: find similar chunks (**retrieval**)  
5. Ask the LLM to answer using only those chunks (**RAG**)  
6. Optionally let an **agent** search / open files in multiple steps (**ReAct**)  
7. Show it in a **website** (React) talking to an **API** (FastAPI)

### Say this in an interview

> “Codebase Helper is a RAG + agent system that answers natural-language questions about a repository with grounded citations, using vector retrieval and optional tool-using ReAct loops.”

---

# 1. Big-picture architecture

```
Repo files
  → chunk + spaCy enrich
  → embed
  → save in FAISS or Azure AI Search
         ↑
User question
  → NLTK clean
  → embed question
  → find top-k similar chunks
         ↓
   ASK (one-shot RAG)     or     AGENT (multi-step tools)
         ↓
   JSON answer + citations
         ↓
   FastAPI  ←→  React UI
```

### Analogy

| Real life | This project |
|-----------|----------------|
| Library books on shelves | Code chunks in a vector index |
| Catalog / Dewey system | Embeddings + HNSW/FAISS |
| Librarian finds relevant books | `search_code` |
| You write a report using only those books | RAG `ask` |
| Researcher who keeps fetching more sources | ReAct agent |

### Layer cheat sheet

| Layer | Job in one line |
|-------|-----------------|
| NLP | Make text searchable / cleaner |
| Chunking | Cut code into useful pieces |
| Embeddings | Convert text → vectors |
| Vector store | Find nearest vectors fast |
| RAG | Retrieve once, then generate |
| Agent | Retrieve + act multiple times |
| API/UI | Let humans use it |
| Reranker | Re-score “is this chunk relevant?” (trained; not fully wired yet) |

---

# 2. Folder map (so nothing is confusing)

Think of the repo as rooms in a house:

| Folder / file | Room | What happens there |
|---------------|------|--------------------|
| `config.py` | Control panel | Reads `.env` (FAISS vs Azure, keys) |
| `nlp/` | Language lab | spaCy enrich + NLTK normalize |
| `chunking/` | Cutting board | AST chunks / windows |
| `embeddings/` | Number factory | Text → vectors |
| `vectorstore/` | Warehouse | FAISS / Azure Search |
| `indexing/` | Assembly line | Index whole repo + search |
| `rag/` | Answer desk | Prompts + `ask` |
| `agent/` | Detective desk | Tools + ReAct + LangGraph |
| `api/` | Front door (backend) | HTTP endpoints |
| `frontend/` | Front door (UI) | React Ask/Agent screens |
| `samples/mini_repo/` | Toy factory | Tiny auth app you index |
| `training/reranker/` | Gym | Train small relevance model |
| `langflow/` | Whiteboard | Visual copy of the agent |
| `scripts/` | Remote controls | CLI for each phase |
| `ingest/` | Old workshop | Earlier ingest code (still in tree) |

You don’t need every file memorized — know **which room solves which problem**.

---

# 3. Configuration: local practice vs real Azure

**File:** `src/codebase_helper/config.py`

### In plain English

The app can run in two moods:

1. **Offline / learning mood** — no cloud keys; still teaches the full flow  
2. **Azure mood** — real embeddings, HNSW search, real GPT-class chat  

### Why both exist

So you can learn and demo **without paying for Azure**, then flip a switch when keys exist.

### Defaults (easy mode)

- `VECTOR_BACKEND=faiss` → local vector search  
- `EMBEDDING_BACKEND=local_hash` → fake-but-deterministic embeddings (not “smart”, but enough to learn plumbing)

### Azure mood needs

| Setting | Purpose |
|---------|---------|
| Chat deployment | LLM for RAG + agent |
| Embedding deployment | Real semantic vectors |
| AI Search | HNSW cloud index |
| ML workspace | Optional reranker job |

```python
@property
def has_azure_openai(self) -> bool:
    return bool(
        self.azure_openai_endpoint
        and self.azure_openai_api_key
        and self.azure_openai_chat_deployment
    )
```

**Explanation:** If any of those three is missing, the code treats chat as “not available” and uses offline answer/agent stubs.

### Say this in an interview

> “Configuration is env-driven. Locally we use FAISS and hash embeddings; production path swaps in Azure OpenAI and Azure AI Search without rewriting the pipeline.”

---

# 4. Phase 1 — Classical NLP (spaCy + NLTK)

## 4.1 The problem Phase 1 solves

Code like `hash_password` is great for computers, bad for English search.  
Docstrings like *“Return a SHA-256 hex digest…”* are English.

Phase 1:

- Pulls that English out of files (**spaCy enrichment**)  
- Cleans the user’s question (**NLTK normalization**)

### Analogy

- spaCy = highlighter on textbook margins (labels nouns, entities)  
- NLTK here = remove filler words from a Google query (`how`, `does`, `the`)

---

## 4.2 What “enrichment” means (very important)

**Enrichment does not rewrite your code.**

It means: take text → run NLP → **attach extra metadata** like:

- entities (`SHA-256` tagged somehow)  
- noun phrases (`the given password`)  
- tokens + parts of speech  

Later indexing can store those tags next to the chunk.

---

## 4.3 spaCy path (index time)

**File:** `src/codebase_helper/nlp/spacy_enrich.py`

**Steps explained:**

1. Load model `en_core_web_sm` once (models are heavy → `@lru_cache`)  
2. From a Python file, extract module/function/class docstrings + `#` comments using `ast`  
3. Run spaCy on that English  
4. Return a dictionary of labels  

```python
def enrich_text(text: str) -> dict[str, Any]:
    nlp = _load_spacy()
    doc = nlp(text[:5000])
    return {
        "entities": [{"text": ent.text, "label": ent.label_} for ent in doc.ents],
        "noun_chunks": [chunk.text for chunk in doc.noun_chunks][:50],
        "tokens": [t.text for t in doc if not t.is_space][:100],
        "pos": [t.pos_ for t in doc if not t.is_space][:100],
    }
```

**Why truncate to 5000 chars?** Keep NLP fast and avoid huge comments blowing memory.

**CLI:** `python scripts/phase1_nlp.py --repo samples/mini_repo`

---

## 4.4 NLTK path (query time)

**File:** `src/codebase_helper/nlp/nltk_query.py`

**Steps explained:**

1. Ensure tokenizer + stopwords are downloaded  
2. Split question into tokens  
3. Drop stopwords / punctuation / 1-letter tokens  
4. Join remaining words → `normalized_query`

```python
# "How does authentication work in this codebase?"
# → "authentication work codebase"
```

**Why?** Search should focus on content words. Filler words add noise.

### spaCy vs NLTK in *this* project (don’t mix them up)

| | spaCy | NLTK |
|--|--------|------|
| When | While processing repo files | When user asks a question |
| Goal | Understand docs/comments | Clean the query |
| Output | entities, noun chunks, POS | filtered keyword string |

### Say this in an interview

> “We use spaCy to enrich natural-language parts of code at index time, and NLTK to normalize queries at search time.”

---

# 5. Phase 2 — Chunk, embed, store, search

## 5.1 Chunking — cutting the repo into bite-sized pieces

**File:** `src/codebase_helper/chunking/code_chunker.py`

### In plain English

If you embed an entire 2000-line file as one vector, search becomes blurry.  
Better: one chunk ≈ one function or class.

### How Python chunking works

1. Parse file with `ast`  
2. Create a chunk for module docstring (if any)  
3. Create a chunk for each function/class with `start_line` / `end_line` / `symbol`  
4. Attach spaCy tags (`enrich=True`)

```python
class CodeChunk(BaseModel):
    id: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None = None
    symbol_type: str | None = None  # function | class | module | file
    language: str
    content: str
    spacy_tags: dict[str, Any] = Field(default_factory=dict)
```

**Why line numbers matter:** citations later say `auth.py:18-23`.

Non-Python files: sliding window of lines (simple but workable).

---

## 5.2 Embeddings — turning meaning into numbers

**File:** `src/codebase_helper/embeddings/azure_openai.py`

### In plain English

An **embedding** is a list of floats (a vector).  
Texts with similar meaning land near each other in that space.

Example intuition:

- “password hash” and `hash_password` code → closer  
- “password hash” and `/health` endpoint → farther  

### Two backends

| Backend | Explanation |
|---------|-------------|
| `LocalHashEmbeddings` | Toy: hashes tokens into a fixed vector. Good for learning pipes, **not** true semantics |
| `AzureOpenAIEmbeddings` | Real model: understands meaning better |

```python
def get_embedding_client(settings=None):
    if settings.embedding_backend == "azure" and settings.has_azure_embeddings:
        return AzureOpenAIEmbeddings(settings)
    return LocalHashEmbeddings(dim=384)
```

**Golden rule:** embed documents and queries with the **same** method, or similarity is meaningless.

---

## 5.3 Vector store — the searchable memory

**File:** `vectorstore/base.py`

### In plain English

A vector store answers:

> “Given this query vector, which stored chunk vectors are nearest?”

Common interface (so FAISS and Azure look the same to the rest of the app):

```python
class VectorStore(Protocol):
    def ensure_index(self, dimension: int) -> None: ...
    def upsert(self, ids, vectors, payloads) -> None: ...
    def similarity_search(self, vector, k=5, *, query_text=None) -> list[SearchHit]: ...
```

`payloads` = metadata (path, lines, content) stored beside the vector.  
`SearchHit` = one search result with score.

### FAISS (local)

- Uses `IndexFlatIP` after normalizing vectors  
- Compares against **all** vectors (exact-ish)  
- Perfect for small demos  

### Azure AI Search (cloud)

- Stores vectors in an index  
- Uses **HNSW** for fast approximate search  
- Can also mix keyword search (**hybrid**)

---

## 5.4 HNSW explained simply

**HNSW = Hierarchical Navigable Small World**

### Problem

Exact search over millions of vectors is slow (check everything).

### Idea

Build a graph of “who is near whom,” with layers:

- Top layers: highways (big jumps across the space)  
- Bottom layer: local streets (precise neighbors)  

Search walks the graph instead of scanning every point → **approximate** but fast.

### Knobs in this project

```python
HnswParameters(
    m=4,                 # how many neighbor links per node
    ef_construction=400, # care while building graph
    ef_search=500,       # care while querying
    metric="cosine",     # how “distance” is defined
)
```

| Knob | If you increase it… |
|------|---------------------|
| `m` | Usually better quality, more memory |
| `efConstruction` | Better index, slower indexing |
| `efSearch` | Better recall, slower queries |

**Recall** = “did we find the true nearest neighbors?”

### Say this in an interview

> “Azure AI Search uses HNSW for approximate nearest neighbor search so retrieval stays fast at scale; locally we use FAISS flat search for simplicity.”

---

## 5.5 Indexing pipeline — glue code

**File:** `indexing/pipeline.py`

### Index (write path)

```
chunk_repo → embed all chunk texts → ensure_index → upsert → save chunks.jsonl
```

### Search (read path)

```
normalize_query → embed query → similarity_search(top-k)
```

```python
def search_code(query: str, k: int = 5, ...):
    norm = normalize_query(query)
    q = str(norm["normalized_query"]) or query
    vector = embedder.embed_query(q)
    return store.similarity_search(vector, k=k, query_text=q)
```

**CLI:** `python scripts/index_repo.py --path samples/mini_repo`

### Say this in an interview

> “Indexing is chunk-embed-upsert; querying is normalize-embed-kNN. The rest of the app only consumes SearchHits.”

---

# 6. Phase 3 — RAG (Retrieve + Generate)

## 6.1 RAG in plain English

Without RAG:

> LLM answers from memory → may invent your APIs.

With RAG:

> LLM answers from **retrieved code snippets you just found** → grounded.

Steps:

1. **Retrieve** top-k chunks  
2. **Augment** the prompt with those chunks as `Context`  
3. **Generate** the answer  

---

## 6.2 Zero-shot / few-shot / CoT (with easy examples)

### Zero-shot

“Do the task. No examples.”

Like telling someone: “Write a formal email.” with no sample.

### Few-shot

“Here are 2 correct examples. Now do this one.”

Teaches **format**: cite files, return JSON, stay grounded.

### Chain-of-Thought (CoT)

“Show your working, then the final answer.”

Helps multi-step reasoning. In this project, steps go into `reasoning: []`.

**Risk:** CoT without context can invent logic → we force “use only the context.”

### Default in this project: `fewshot_cot`

= retrieve context + show examples + ask for step-by-step grounded reasoning.

**File:** `rag/prompts.py`

---

## 6.3 Structured output — why JSON?

Humans like paragraphs. Apps like fields.

So answers are forced into:

```python
class StructuredAnswer(BaseModel):
    answer: str
    reasoning: list[str]
    citations: list[Citation]  # path + start_line + end_line
    confidence: float
```

**Why citations?** Trust + debugging (“show me where you got that”).

With Azure OpenAI: `response_format={"type": "json_object"}`.  
Without Azure: `_offline_answer` builds a similar JSON from retrieval only (teaching shape, weaker prose).

```python
def ask(question, *, k=5, mode="fewshot_cot", ...):
    hits = search_code(question, k=k, ...)
    contexts = [format_hit_context(...) for h in hits]
    if not settings.has_azure_openai:
        return _offline_answer(question, hits)
    # Azure chat with build_rag_messages(...)
```

**CLI:** `python scripts/ask.py "How does authentication work?"`

### Say this in an interview

> “Our RAG path retrieves code, prompts with few-shot and CoT, and returns a Pydantic-validated structured answer with citations.”

---

# 7. Phase 4 — ReAct agent (when one retrieval isn’t enough)

## 7.1 Why agents exist

RAG is like asking a librarian for 5 books and writing an essay once.

Sometimes you need:

1. Search  
2. Open a file  
3. Search again  
4. Then answer  

That’s an **agent**.

### ReAct pattern

```
Thought: I should find auth code
Action: search_code("password checked")
Observation: [hits...]
Thought: I should open auth.py lines 18-23
Action: read_file(...)
Observation: [source...]
Final answer: ...
```

**ReAct = Reason + Act.**

---

## 7.2 Tools (the agent’s hands)

**File:** `agent/tools.py`

| Tool | Plain English |
|------|----------------|
| `search_code` | “Search the index like Phase 2” |
| `read_file` | “Open this file (optional line range)” |
| `list_dir` | “What’s in this folder?” |

Safety: paths outside the repo root are rejected (path traversal protection).

`TOOL_SCHEMAS` tells the LLM **what tools exist** and what arguments they take (JSON Schema).  
The model does **not** execute Python. Your app does, via `dispatch_tool`.

That is **function calling**.

---

## 7.3 Offline vs Azure agent

**File:** `agent/graph.py`

- **No Azure:** `_offline_react` always runs a fixed useful sequence: search → list_dir → read_file → `ask()`  
- **With Azure:** model chooses tools dynamically up to `max_steps`

```python
resp = client.chat.completions.create(
    model=settings.azure_openai_chat_deployment,
    messages=messages,
    tools=TOOL_SCHEMAS,
    tool_choice="auto",
)
```

---

## 7.4 LangGraph / LangChain (don’t panic)

### LangGraph

A small state machine wrapper around the agent:

```
START → agent node → END
```

State holds `question`, `trace`, `answer`, etc.

### LangChain (in this project)

Mostly the **retriever adapter** in Phase 6 (`CodebaseRetriever`), so LangChain-style apps can call your search.

**Important for interviews:** you understand ReAct even without frameworks; frameworks are orchestration sugar.

**CLI:** `python scripts/run_agent.py "Where is the password checked?"`

### Say this in an interview

> “Phase 4 upgrades one-shot RAG into a ReAct agent with search/read/list tools, orchestrated by LangGraph, using Azure OpenAI function calling when configured.”

---

# 8. Phase 5 — Reranker (PyTorch + Azure ML)

## 8.1 Plain English

Vector search is fast but sometimes ranks a vaguely related chunk too high.

A **reranker** looks at `(question, chunk)` **together** and scores: relevant or not?

Typical production pattern:

```
retrieve top 50 with vectors → rerank → keep top 5 → send to LLM
```

---

## 8.2 How training works here

**Data** (`pairs.jsonl`): labeled examples

```json
{"query": "where is password hashed", "chunk": "def hash_password...", "label": 1}
{"query": "where is password hashed", "chunk": "def list_usernames...", "label": 0}
```

**PyTorch pieces:**

| Piece | Meaning |
|-------|---------|
| `Dataset` | Knows how to fetch one training example |
| `DataLoader` | Batches examples, shuffles |
| `TinyReranker` | Tiny neural net: embed tokens → pool → score |
| Loss `BCEWithLogitsLoss` | Binary yes/no relevance |

```python
class TinyReranker(nn.Module):
    def forward(self, x):
        # Embedding → mean pool → MLP → one logit
        ...
```

**Azure ML:** same training script can be submitted as a cloud job (`azure_ml_submit.py`).

**Honest limitation:** model trains and can `score_pair`, but is **not yet wired** into live `search_code`. Mention this — it shows maturity.

TensorFlow appears only as a short `tf.data` learning note, not a second production path.

**CLI:** `python scripts/train_reranker.py`

---

# 9. Phase 6 — Shipping surface (API, UI, Langflow)

## 9.1 FastAPI — backend door

**File:** `api/main.py`

| Endpoint | Meaning |
|----------|---------|
| `GET /health` | “Is server alive?” |
| `POST /ask` | Run Phase 3 RAG |
| `POST /agent` | Run Phase 4 agent |

CORS allows the React app on port 5173 to call the API from a browser.

Why API? So CLI, UI, and future clients share one brain.

```bash
uvicorn codebase_helper.api.main:app --reload
```

Swagger UI: `http://127.0.0.1:8000/docs`

---

## 9.2 React frontend — human door

**Folder:** `frontend/`

User picks **Ask** or **Agent**, types a question, sees:

- answer  
- reasoning steps  
- citations  
- agent tool trace (agent mode)

```typescript
// Talks to FastAPI through Vite proxy /api → :8000
await fetch(`${API_BASE}/ask`, {
  method: "POST",
  body: JSON.stringify({ question, k: 5, mode: "fewshot_cot" }),
});
```

---

## 9.3 LangChain retriever

Wraps `search_code` into LangChain’s `Document` format so other LC tools can plug in.

## 9.4 Langflow

`langflow/codebase_helper.json` is a **visual storyboard** of the agent. Good for explaining to non-coders. Runtime truth is still Python.

---

# 10. The toy repo you index (`samples/mini_repo`)

A tiny auth app so demos are predictable:

| File | Idea |
|------|------|
| `auth.py` | `hash_password`, `authenticate` |
| `users.py` | in-memory `UserStore` |
| `main.py` | FastAPI `/login` |

Practice questions:

- How does authentication work?  
- Where is the password hashed?  
- How are users stored?  

When answers cite `auth.py` / `users.py`, you can open those lines and verify — that’s the point of citations.

---

# 11. Two full journeys (trace them mentally)

## Journey A — Ask

1. User: “How does authentication work?”  
2. NLTK cleans query  
3. Embed query  
4. FAISS/Azure returns top chunks  
5. Prompt = system + few-shot examples + context + CoT instruction  
6. LLM (or offline stub) returns JSON  
7. UI shows answer + citations  

## Journey B — Agent

1. User: “Where is the password checked?”  
2. Agent decides to `search_code`  
3. Sees hit in `auth.py`  
4. Maybe `list_dir` / `read_file` for exact lines  
5. Final structured answer + **trace** of tool calls  

---

# 12. Which LLM is used?

- **Configured:** Azure OpenAI **chat deployment** name from `.env` (not hardcoded to a specific GPT version in code).  
- **Also:** Azure OpenAI **embedding deployment** when enabled.  
- **Local without keys:** no real chat LLM — offline synthesizers still return the same JSON shape so you can learn the flow.

---

# 13. Stretch topics (know they exist)

`vectorstore/STRETCH.md` explains how the same protocol could map to Pinecone/OpenSearch. Not primary runtime — Azure Search + FAISS are.

---

# 14. Commands to practice (do these while revising)

```powershell
.\.venv\Scripts\activate
python scripts/phase1_nlp.py --repo samples/mini_repo
python scripts/index_repo.py --path samples/mini_repo
python scripts/ask.py "How does authentication work?"
python scripts/run_agent.py "Where is the password checked?"
python scripts/train_reranker.py
uvicorn codebase_helper.api.main:app --reload
cd frontend; npm run dev
```

---

# 15. Interview Q&A (answer in your own words)

1. **What does the project do?** NL Q&A over a repo with citations.  
2. **Why RAG?** Ground answers in retrieved code; reduce hallucination.  
3. **Zero vs few-shot vs CoT?** No examples / with examples / step-by-step reasoning.  
4. **What is an embedding?** Vector representation of text meaning.  
5. **What is HNSW?** Fast approximate nearest-neighbor graph search.  
6. **FAISS vs Azure AI Search?** Local flat kNN vs cloud HNSW (+ hybrid).  
7. **Why AST chunking?** Function-level units + precise line citations.  
8. **spaCy vs NLTK here?** Enrich docs vs normalize queries.  
9. **What is ReAct?** Interleave reasoning and tool actions.  
10. **What is function calling?** Model proposes tool + args; app executes.  
11. **Structured output?** Schema’d JSON for answer/citations/confidence.  
12. **What is a reranker?** Re-scores (query, chunk) pairs; ours is trained, not fully integrated.  
13. **How do you secure file tools?** Resolve path; reject escapes outside repo root.  
14. **What would you improve next?** Wire reranker, eval metrics, better embeddings, streaming UI, auth.

---

# 16. Limitations (say these confidently)

- Offline answers are retrieval templates, not full LLM quality  
- `LocalHashEmbeddings` is pedagogical, not semantic SOTA  
- Reranker not in live retrieve path yet  
- Langflow is a mirror, not auto-deployed  
- Some legacy folders (`ingest/`, `sample_repo/`) still exist beside the main design  

Honesty about gaps often scores higher than overselling.

---

# 17. Final 60-second recap

> We **chunk** code, **embed** it, and store it in **FAISS/Azure HNSW**.  
> A question is **normalized**, embedded, and we **retrieve** top chunks.  
> **Ask mode** does one-shot **RAG** with few-shot + CoT and returns **cited JSON**.  
> **Agent mode** uses **ReAct tools** to dig deeper.  
> **FastAPI + React** expose it; **PyTorch** trains an optional **reranker** for Azure ML.

---

*Re-import this file into Notion after updates. Tick each phase when you can teach it without looking.*
