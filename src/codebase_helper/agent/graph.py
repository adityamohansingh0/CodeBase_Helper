from __future__ import annotations

from pathlib import Path
from typing import Any, TypedDict

from codebase_helper.agent.tools import TOOL_SCHEMAS, dispatch_tool
from codebase_helper.config import get_settings
from codebase_helper.rag.pipeline import StructuredAnswer, ask


class AgentState(TypedDict, total=False):
    question: str
    messages: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    answer: dict[str, Any]


def _offline_react(question: str) -> AgentState:
    """Deterministic ReAct-style loop without Azure OpenAI."""
    trace: list[dict[str, Any]] = []
    search_obs = dispatch_tool("search_code", {"query": question, "k": 3})
    trace.append(
        {
            "thought": "Search the index for relevant code.",
            "action": "search_code",
            "observation": search_obs,
        }
    )
    path = search_obs[0]["path"] if search_obs else "."
    parent = str(Path(path).parent) if path not in {".", ""} else "."
    list_obs = dispatch_tool("list_dir", {"path": parent})
    trace.append(
        {
            "thought": "List nearby files for orientation.",
            "action": "list_dir",
            "observation": list_obs,
        }
    )
    if search_obs:
        read_obs = dispatch_tool(
            "read_file",
            {
                "path": search_obs[0]["path"],
                "start": search_obs[0]["start_line"],
                "end": search_obs[0]["end_line"],
            },
        )
        trace.append(
            {
                "thought": "Read the top hit for full detail.",
                "action": "read_file",
                "observation": read_obs,
            }
        )
    final = ask(question)
    return {
        "question": question,
        "messages": [],
        "trace": trace,
        "answer": final.model_dump(),
    }


def run_react_agent(question: str, *, max_steps: int = 6) -> AgentState:
    settings = get_settings()
    if not settings.has_azure_openai:
        return _offline_react(question)

    import json

    from openai import AzureOpenAI

    client = AzureOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a ReAct codebase agent. Use tools to search and read code. "
                "When done, respond with JSON: "
                '{"answer": str, "reasoning": [str], "citations": '
                '[{"path": str, "start_line": int, "end_line": int}], "confidence": float}'
            ),
        },
        {"role": "user", "content": question},
    ]
    trace: list[dict[str, Any]] = []

    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model=settings.azure_openai_chat_deployment,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=0.1,
        )
        msg = resp.choices[0].message
        if msg.tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments or "{}")
                obs = dispatch_tool(tc.function.name, args)
                trace.append(
                    {
                        "thought": msg.content,
                        "action": tc.function.name,
                        "arguments": args,
                        "observation": obs,
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(obs, default=str),
                    }
                )
            continue

        content = msg.content or "{}"
        try:
            answer = StructuredAnswer.model_validate_json(content).model_dump()
        except Exception:
            answer = ask(question).model_dump()
        return {"question": question, "messages": messages, "trace": trace, "answer": answer}

    return {
        "question": question,
        "messages": messages,
        "trace": trace,
        "answer": ask(question).model_dump(),
    }


def build_langgraph():
    """LangGraph ReAct: agent node produces final structured answer + tool trace."""
    from langgraph.graph import END, StateGraph

    def agent_node(state: AgentState) -> AgentState:
        return run_react_agent(state["question"])

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.set_entry_point("agent")
    graph.add_edge("agent", END)
    return graph.compile()


def run_langgraph_agent(question: str) -> AgentState:
    try:
        app = build_langgraph()
        return app.invoke({"question": question})
    except Exception:
        return run_react_agent(question)
