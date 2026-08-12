from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from codebase_helper.agent.graph import run_langgraph_agent
from codebase_helper.rag.pipeline import ask

app = FastAPI(title="Codebase Helper API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    k: int = 5
    mode: str = "fewshot_cot"


class AgentRequest(BaseModel):
    question: str
    max_steps: int = Field(default=6, ge=1, le=20)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask_endpoint(body: AskRequest) -> dict:
    result = ask(body.question, k=body.k, mode=body.mode)
    return result.model_dump()


@app.post("/agent")
def agent_endpoint(body: AgentRequest) -> dict:
    return run_langgraph_agent(body.question)
