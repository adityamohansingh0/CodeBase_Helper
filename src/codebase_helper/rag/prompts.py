from __future__ import annotations

FEW_SHOT_EXAMPLES = [
    {
        "question": "Where is the password hashed?",
        "context": "auth.py L10-12\ndef hash_password(password: str) -> str:\n    return hashlib.sha256(password.encode('utf-8')).hexdigest()",
        "answer": "Passwords are hashed in `auth.py` via `hash_password`, which uses SHA-256.",
        "citations": [{"path": "auth.py", "start_line": 10, "end_line": 12}],
        "reasoning": [
            "Located hash_password in retrieved auth.py chunk.",
            "Confirmed SHA-256 digest is returned.",
        ],
    },
    {
        "question": "How are users stored?",
        "context": "users.py\nclass UserStore:\n    def __init__(self):\n        self._users: dict[str, UserRecord] = {}",
        "answer": "Users live in an in-memory `UserStore` dict keyed by username.",
        "citations": [{"path": "users.py", "start_line": 14, "end_line": 18}],
        "reasoning": [
            "UserStore holds `_users` mapping.",
            "No database layer in context.",
        ],
    },
]


SYSTEM_PROMPT = """You are a codebase assistant.
Answer ONLY using the provided retrieved code context.
If the context is insufficient, say you cannot find it.
Always cite path and line ranges.
Think step-by-step (chain-of-thought) but keep reasoning grounded in the context.
Return a JSON object matching the schema:
{
  "answer": string,
  "reasoning": string[],
  "citations": [{"path": string, "start_line": number, "end_line": number}],
  "confidence": number
}
"""


def build_rag_messages(
    question: str,
    contexts: list[str],
    *,
    mode: str = "fewshot_cot",
) -> list[dict[str, str]]:
    """mode: zero | fewshot | fewshot_cot"""
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if mode in {"fewshot", "fewshot_cot"}:
        for ex in FEW_SHOT_EXAMPLES:
            user = f"Context:\n{ex['context']}\n\nQuestion: {ex['question']}"
            if mode == "fewshot_cot":
                user += "\nThink step by step using only the context."
            assistant = {
                "answer": ex["answer"],
                "reasoning": ex["reasoning"],
                "citations": ex["citations"],
                "confidence": 0.9,
            }
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": str(assistant).replace("'", '"')})

    ctx_block = "\n\n---\n\n".join(contexts) if contexts else "(no context)"
    user_q = f"Context:\n{ctx_block}\n\nQuestion: {question}"
    if mode in {"zero", "fewshot_cot"} or mode == "fewshot_cot":
        if mode != "fewshot":
            user_q += "\nThink step by step using only the context, then answer as JSON."
    if mode == "fewshot":
        user_q += "\nAnswer as JSON with citations."
    messages.append({"role": "user", "content": user_q})
    return messages


def format_hit_context(path: str, start: int, end: int, symbol: str | None, content: str) -> str:
    sym = f" symbol={symbol}" if symbol else ""
    return f"{path} L{start}-{end}{sym}\n{content}"
