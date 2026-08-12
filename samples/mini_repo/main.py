"""Mini FastAPI-style auth demo for indexing."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .auth import authenticate, hash_password
from .users import UserStore

app = FastAPI(title="Mini Repo Auth API")
store = UserStore()
store.add_user("alice", hash_password("secret"))


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    ok: bool
    message: str


@app.post("/login", response_model=LoginResponse)
def login(body: LoginRequest) -> LoginResponse:
    """Validate credentials against the in-memory user store."""
    if authenticate(store, body.username, body.password):
        return LoginResponse(ok=True, message="authenticated")
    raise HTTPException(status_code=401, detail="invalid credentials")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}
