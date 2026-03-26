import json
import os
import uuid
from functools import lru_cache
from time import perf_counter
from typing import Any, Iterator, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from research_harness import build_structured_request

load_dotenv()

app = FastAPI(title="DeepResearch API Server", version="1.1.0")


@lru_cache(maxsize=1)
def get_agent_executor():
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("OPENAI_API_BASE"):
        missing.append("OPENAI_API_BASE")
    if missing:
        raise RuntimeError(f"Runtime configuration is incomplete: {', '.join(missing)}")

    try:
        from agent import create_research_agent
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"Missing runtime dependency: {exc.name}") from exc

    return create_research_agent()


class ResearchRequest(BaseModel):
    query: str
    thread_id: Optional[str] = None


class ResearchResponse(BaseModel):
    thread_id: str
    answer: str
    metrics: dict
    status: str


@app.get("/")
def read_root():
    return {"status": "Online", "service": "DeepResearch AI Engine"}


def _preflight_request(query: str) -> tuple[dict[str, Any], float]:
    started_at = perf_counter()
    heuristic_request = build_structured_request(query, {})
    latency = round(perf_counter() - started_at, 4)
    return heuristic_request, latency


def _base_agent_input(query: str, preflight_latency: float, thread_id: str) -> dict[str, Any]:
    from langchain_core.messages import HumanMessage

    return {
        "input": query,
        "thread_id": thread_id,
        "messages": [HumanMessage(content=query)],
        "metrics": {"00_Harness_Preflight": preflight_latency},
    }


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                parts.append(str(text) if text is not None else json.dumps(item, ensure_ascii=False))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content)


def _extract_final_answer(messages: list[Any]) -> str:
    from langchain_core.messages import AIMessage

    for message in reversed(messages or []):
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            text = _stringify_content(getattr(message, "content", ""))
            if text:
                return text
    return "Analysis completed."


def _truncate(text: str, limit: int = 1200) -> str:
    cleaned = " ".join(str(text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " ..."


def _sse_event(event: str, payload: dict[str, Any]) -> str:
    body = json.dumps(payload, ensure_ascii=False)
    return f"event: {event}\ndata: {body}\n\n"


def _stream_updates(current_thread_id: str, query: str, preflight_latency: float) -> Iterator[str]:
    metrics: dict[str, Any] = {"00_Harness_Preflight": preflight_latency}
    status = "success"
    final_answer = ""
    config = {"configurable": {"thread_id": current_thread_id}}
    stream_started = False

    yield _sse_event(
        "status",
        {
            "stage": "preflight",
            "label": "Harness preflight completed",
            "state": "running",
            "detail": f"thread_id={current_thread_id}",
        },
    )

    try:
        executor = get_agent_executor()
        for chunk in executor.stream(
            _base_agent_input(query, preflight_latency, current_thread_id),
            config=config,
            stream_mode="updates",
        ):
            stream_started = True
            if not isinstance(chunk, dict):
                continue

            for node_name, node_payload in chunk.items():
                if not isinstance(node_payload, dict):
                    continue

                node_metrics = node_payload.get("metrics", {})
                if isinstance(node_metrics, dict):
                    metrics.update(node_metrics)

                if node_name == "memory_router":
                    candidates = node_payload.get("memory_candidates", [])
                    recalled = node_payload.get("recalled_memories", [])
                    candidate_preview = ", ".join(
                        [
                            f"{item.get('memory_id')}({item.get('score', 0.0):.2f}/{item.get('storage_tier', 'salient')})"
                            for item in candidates[:3]
                        ]
                    ) or "none"
                    recalled_preview = ", ".join(item.get("memory_id", "unknown") for item in recalled[:2]) or "none"
                    yield _sse_event(
                        "update",
                        {
                            "node": "memory_router",
                            "label": "Memory router evaluated prior turns",
                            "detail": f"candidates={candidate_preview} | recalled={recalled_preview}",
                        },
                    )
                elif node_name == "planner":
                    yield _sse_event(
                        "update",
                        {
                            "node": "planner",
                            "label": "Planner normalized the request",
                            "detail": _truncate(
                                json.dumps(
                                    node_payload.get("normalized_request", {}),
                                    ensure_ascii=False,
                                ),
                                limit=1500,
                            ),
                        },
                    )
                elif node_name == "executor":
                    messages = node_payload.get("messages", [])
                    message = messages[-1] if messages else None
                    goal = _stringify_content(getattr(message, "content", ""))
                    tool_calls = getattr(message, "tool_calls", []) or []
                    tool_names = [call.get("name", "tool") for call in tool_calls if isinstance(call, dict)]
                    detail = goal or "Executor prepared the next step."
                    if tool_names:
                        detail = f"{detail} | tool_calls={', '.join(tool_names)}"
                    yield _sse_event(
                        "update",
                        {
                            "node": "executor",
                            "label": "Executor scheduled the next action",
                            "detail": _truncate(detail),
                        },
                    )
                elif node_name == "tools":
                    messages = node_payload.get("messages", [])
                    tool_message = messages[-1] if messages else None
                    preview = _truncate(_stringify_content(getattr(tool_message, "content", "")), limit=1600)
                    yield _sse_event(
                        "update",
                        {
                            "node": "tools",
                            "label": "Tool execution returned",
                            "detail": preview or "Tool execution completed.",
                        },
                    )
                elif node_name == "observer":
                    past_steps = node_payload.get("past_steps", [])
                    if past_steps:
                        yield _sse_event(
                            "update",
                            {
                                "node": "observer",
                                "label": "Observer recorded the latest result",
                                "detail": _truncate(str(past_steps[-1]), limit=1200),
                            },
                        )
                elif node_name == "synthesizer":
                    messages = node_payload.get("messages", [])
                    final_answer = _extract_final_answer(messages)
                    yield _sse_event(
                        "answer",
                        {
                            "answer": final_answer,
                        },
                    )
                elif node_name == "memory_writer":
                    yield _sse_event(
                        "update",
                        {
                            "node": "memory_writer",
                            "label": "Conversation memory stored",
                            "detail": "This turn was compacted and written to long-term memory.",
                        },
                    )
    except Exception as stream_exc:
        if not stream_started:
            try:
                executor = get_agent_executor()
                result = executor.invoke(_base_agent_input(query, preflight_latency, current_thread_id), config=config)
                metrics.update(result.get("metrics", {}))
                final_answer = _extract_final_answer(result.get("messages", []))
                yield _sse_event(
                    "update",
                    {
                        "node": "system",
                        "label": "Streaming fallback engaged",
                        "detail": _truncate(str(stream_exc), limit=300),
                    },
                )
            except Exception as fallback_exc:
                status = "error"
                yield _sse_event(
                    "error",
                    {
                        "detail": str(fallback_exc),
                    },
                )
        else:
            status = "error"
            yield _sse_event(
                "error",
                {
                    "detail": str(stream_exc),
                },
            )

    if not final_answer and status != "error":
        status = "partial"
        final_answer = "Analysis completed, but no final synthesized answer was captured from the stream."

    if status != "error":
        yield _sse_event(
            "final",
            {
                "thread_id": current_thread_id,
                "answer": final_answer,
                "metrics": metrics,
                "status": status,
            },
        )


def _invoke_once(req: ResearchRequest) -> ResearchResponse:
    current_thread_id = req.thread_id or str(uuid.uuid4())
    heuristic_request, preflight_latency = _preflight_request(req.query)
    config = {"configurable": {"thread_id": current_thread_id}}

    if heuristic_request["intent"] == "clarify":
        return ResearchResponse(
            thread_id=current_thread_id,
            answer=heuristic_request["response"],
            metrics={"00_Harness_Preflight": preflight_latency},
            status="clarify",
        )

    result = get_agent_executor().invoke(_base_agent_input(req.query, preflight_latency, current_thread_id), config=config)
    return ResearchResponse(
        thread_id=current_thread_id,
        answer=_extract_final_answer(result.get("messages", [])),
        metrics=result.get("metrics", {}),
        status="success",
    )


@app.post("/v1/chat", response_model=ResearchResponse)
async def chat_with_agent(req: ResearchRequest):
    try:
        return _invoke_once(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/v1/chat/stream")
async def chat_with_agent_stream(req: ResearchRequest):
    current_thread_id = req.thread_id or str(uuid.uuid4())
    heuristic_request, preflight_latency = _preflight_request(req.query)

    if heuristic_request["intent"] == "clarify":
        stream = iter(
            [
                _sse_event(
                    "status",
                    {
                        "stage": "preflight",
                        "label": "Clarification is required",
                        "state": "complete",
                        "detail": "The harness stopped before agent execution.",
                    },
                ),
                _sse_event(
                    "final",
                    {
                        "thread_id": current_thread_id,
                        "answer": heuristic_request["response"],
                        "metrics": {"00_Harness_Preflight": preflight_latency},
                        "status": "clarify",
                    },
                ),
            ]
        )
    else:
        stream = _stream_updates(current_thread_id, req.query, preflight_latency)

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
