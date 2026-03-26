import os
import uuid
from functools import lru_cache
from time import perf_counter
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from research_harness import build_structured_request

load_dotenv()

app = FastAPI(title="DeepResearch API Server", version="1.0.0")


@lru_cache(maxsize=1)
def get_agent_executor():
    missing = []
    if not os.getenv("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")
    if not os.getenv("OPENAI_API_BASE"):
        missing.append("OPENAI_API_BASE")
    if missing:
        raise RuntimeError(f"运行时配置不完整: {', '.join(missing)}")

    try:
        from agent import create_research_agent
    except ModuleNotFoundError as exc:
        raise RuntimeError(f"缺少运行依赖: {exc.name}") from exc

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


@app.post("/v1/chat", response_model=ResearchResponse)
async def chat_with_agent(req: ResearchRequest):
    from langchain_core.messages import AIMessage, HumanMessage

    current_thread_id = req.thread_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": current_thread_id}}

    preflight_started_at = perf_counter()
    heuristic_request = build_structured_request(req.query, {})
    preflight_latency = round(perf_counter() - preflight_started_at, 4)

    try:
        if heuristic_request["intent"] == "clarify":
            return ResearchResponse(
                thread_id=current_thread_id,
                answer=heuristic_request["response"],
                metrics={"00_Harness_Preflight": preflight_latency},
                status="clarify",
            )

        result = get_agent_executor().invoke(
            {
                "input": req.query,
                "messages": [HumanMessage(content=req.query)],
                "metrics": {"00_Harness_Preflight": preflight_latency},
            },
            config=config,
        )

        final_answer = next(
            (
                message.content
                for message in reversed(result["messages"])
                if isinstance(message, AIMessage) and not message.tool_calls
            ),
            "分析完成",
        )

        return ResearchResponse(
            thread_id=current_thread_id,
            answer=final_answer,
            metrics=result.get("metrics", {}),
            status="success",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
