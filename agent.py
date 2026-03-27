import atexit
import contextlib
import json
import operator
import os
import time
from typing import Annotated, Any, List
from uuid import uuid4

from typing_extensions import TypedDict

from conversation_memory import load_turn_memories, search_turn_memories, store_turn_memory
from research_harness import build_execution_plan, build_structured_request
from storage import build_agent_checkpointer

_CHECKPOINTER_STACK = contextlib.ExitStack()
atexit.register(_CHECKPOINTER_STACK.close)


class AgentState(TypedDict):
    input: str
    user_id: str
    thread_id: str
    normalized_request: dict
    approved_plan: List[dict]
    memory_candidates: list[dict]
    recalled_memories: list[dict]
    risk_flags: Annotated[List[str], operator.add]
    final_mode: str
    past_steps: Annotated[List[str], operator.add]
    messages: Annotated[List[Any], operator.add]
    metrics: Annotated[dict, operator.ior]

def create_research_agent():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_openai import ChatOpenAI
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import ToolNode

    from tools import arxiv_research_tool, query_research_db, summarize_paper_tool

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE")
    planner_llm = ChatOpenAI(
        model="Qwen/Qwen2.5-72B-Instruct",
        temperature=0.1,
        openai_api_key=api_key,
        base_url=base_url,
    )
    tools = [arxiv_research_tool, query_research_db, summarize_paper_tool]

    def _format_recent_dialogue(messages: list[Any], limit: int = 4) -> str:
        dialogue: list[str] = []
        for message in messages:
            if isinstance(message, HumanMessage):
                content = _stringify_content(getattr(message, "content", ""))
                if content:
                    dialogue.append(f"user: {content}")
            elif isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
                content = _stringify_content(getattr(message, "content", ""))
                if content:
                    dialogue.append(f"assistant: {content}")
        return "\n".join(dialogue[-limit:])

    def _format_memory_candidates(candidates: list[dict[str, Any]]) -> str:
        if not candidates:
            return "none"
        return "\n".join(
            [
                f"{item['memory_id']} | score={item['score']:.3f} | relevance={item.get('relevance_score', 0.0):.3f} | "
                f"importance={item.get('importance_score', 0.0):.3f} | recency={item.get('recency_score', 0.0):.3f} | "
                f"reuse={item.get('reuse_score', 0.0):.3f} | tier={item.get('storage_tier', 'salient')} | "
                f"kind={item.get('memory_kind', 'episodic')} | summary={item['summary']} | "
                f"keywords={', '.join(str(keyword) for keyword in item.get('keywords', []))}"
                for item in candidates
            ]
        )

    def _format_recalled_memories(memories: list[dict[str, Any]]) -> str:
        if not memories:
            return "none"

        rendered: list[str] = []
        for memory in memories:
            payload = memory.get("payload", {})
            compact_payload = memory.get("compact_payload", {}) if isinstance(memory.get("compact_payload"), dict) else {}
            tool_outputs = payload.get("tool_outputs", []) if isinstance(payload, dict) else []
            constraints = payload.get("constraints", []) if isinstance(payload, dict) else []
            decisions = payload.get("decisions", []) if isinstance(payload, dict) else []
            entities = payload.get("entities", []) if isinstance(payload, dict) else []
            open_loops = payload.get("open_loops", []) if isinstance(payload, dict) else []
            rendered.append(
                (
                    f"memory_id: {memory['memory_id']}\n"
                    f"tier: {memory.get('storage_tier', 'salient')} | kind: {memory.get('memory_kind', 'episodic')} | "
                    f"importance: {memory.get('importance_score', 0.0):.3f}\n"
                    f"summary: {memory.get('summary', '')}\n"
                    f"user_input: {payload.get('user_input', '') if isinstance(payload, dict) else ''}\n"
                    f"assistant_answer: {_truncate_text(payload.get('assistant_answer', ''), 900) if isinstance(payload, dict) else ''}\n"
                    f"goal: {payload.get('goal', '') if isinstance(payload, dict) else ''}\n"
                    f"constraints: {json.dumps(constraints or compact_payload.get('constraints', []), ensure_ascii=False)}\n"
                    f"decisions: {json.dumps(decisions or compact_payload.get('decisions', []), ensure_ascii=False)}\n"
                    f"entities: {json.dumps(entities or compact_payload.get('entities', []), ensure_ascii=False)}\n"
                    f"open_loops: {json.dumps(open_loops or compact_payload.get('open_loops', []), ensure_ascii=False)}\n"
                    f"normalized_request: {json.dumps(payload.get('normalized_request', {}) if isinstance(payload, dict) else {}, ensure_ascii=False)}\n"
                    f"tool_outputs: {json.dumps(tool_outputs[:2] if isinstance(tool_outputs, list) else [], ensure_ascii=False)}"
                )
            )
        return "\n\n".join(rendered)

    def memory_router_node(state: AgentState):
        start = time.time()
        latest_user_input = _get_latest_user_input(state)
        user_id = state.get("user_id")
        thread_id = state.get("thread_id") or "default"
        candidates = search_turn_memories(user_id, thread_id, latest_user_input, limit=4)
        recalled_memories: list[dict[str, Any]] = []

        if candidates:
            router_prompt = (
                "You are deciding whether the agent should recall long-term conversation memory.\n"
                "Return JSON only with keys: use_memory, selected_ids, reason.\n"
                "Use memory only when the current user turn depends on earlier decisions, unresolved tasks, "
                "references like 'continue', 'same as before', 'that paper', prior preferences, or earlier constraints.\n"
                "selected_ids must contain only ids from the candidate list.\n\n"
                f"recent_dialogue:\n{_format_recent_dialogue(state.get('messages', []), limit=4)}\n\n"
                f"latest_user_input:\n{latest_user_input}\n\n"
                f"candidate_memory_cards:\n{_format_memory_candidates(candidates)}"
            )
            try:
                router_response = planner_llm.invoke(
                    [
                        SystemMessage(content="You are a strict JSON memory router."),
                        HumanMessage(content=router_prompt),
                    ]
                )
                router_payload = _parse_json_object(getattr(router_response, "content", router_response))
            except Exception:
                router_payload = {}

            selected_ids = [
                str(memory_id)
                for memory_id in router_payload.get("selected_ids", [])
                if isinstance(memory_id, str) and any(item["memory_id"] == memory_id for item in candidates)
            ]
            if _looks_like_memory_reference(latest_user_input) and not selected_ids and candidates:
                selected_ids = [candidates[0]["memory_id"]]

            if router_payload.get("use_memory") or selected_ids:
                recalled_memories = load_turn_memories(user_id, thread_id, selected_ids[:2])

        return {
            "memory_candidates": candidates,
            "recalled_memories": recalled_memories,
            "metrics": {"00_Memory_Router": round(time.time() - start, 2)},
        }

    def planner_node(state: AgentState):
        start = time.time()
        raw_user_input = _get_latest_user_input(state)
        planning_instruction = (
            "Allowed intents: search_papers, query_local_db, summarize_paper, clarify.\n"
            "Return JSON with exactly these keys:\n"
            '{"intent":"","topic":null,"paper_title":null,"author":null,"year":null,'
            '"category":null,"citation_count":null,"count":null,"question":null,'
            '"clarification_question":null,"ignored_intents":[]}\n'
            "Rules:\n"
            "- Use null for missing fields.\n"
            "- Do not invent paper titles, authors, years, categories, or citation thresholds.\n"
            "- citation_count means the minimum desired citation threshold.\n"
            "- If the user asks for recent or latest work, keep year as null unless the user gave an explicit year.\n"
            "- category should prefer an arXiv code such as cs.CV or cs.CL when obvious.\n"
            "- If the request is mixed, keep the main research intent and place unrelated actions into ignored_intents.\n"
            "- If the request is not actionable, use intent=clarify."
        )
        memory_context = _format_recalled_memories(state.get("recalled_memories", []))
        response = planner_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a research request normalizer for a tool-using research agent. "
                        "Use conversation history and recalled memory only when needed to resolve references. "
                        "Output one strict JSON object only and never add prose. "
                        "Do not invent missing facts."
                    )
                ),
                HumanMessage(
                    content=(
                        f"recent_dialogue:\n{_format_recent_dialogue(state.get('messages', []), limit=4)}\n\n"
                        f"recalled_memory_context:\n{memory_context}\n\n"
                        f"{planning_instruction}\n\n"
                        f"user_request: {raw_user_input}"
                    )
                ),
            ]
        )

        planner_payload = _parse_json_object(getattr(response, "content", response))
        normalized_request = build_structured_request(raw_user_input, planner_payload)
        approved_plan = build_execution_plan(normalized_request)
        return {
            "normalized_request": normalized_request,
            "approved_plan": approved_plan,
            "risk_flags": normalized_request.get("risk_flags", []),
            "final_mode": normalized_request.get("final_mode", "synthesize"),
            "metrics": {"01_Planner_Logic": round(time.time() - start, 2)},
        }

    def executor_node(state: AgentState):
        start = time.time()
        current_step = state["approved_plan"][0]
        if current_step["step_type"] == "respond":
            return {
                "messages": [AIMessage(content=current_step["content"])],
                "metrics": {"02_Executor_Thought": round(time.time() - start, 2)},
            }

        tool_call = {
            "name": current_step["tool_name"],
            "args": current_step["args"],
            "id": f"call_{uuid4().hex[:8]}",
            "type": "tool_call",
        }
        return {
            "messages": [AIMessage(content=current_step["goal"], tool_calls=[tool_call])],
            "metrics": {"02_Executor_Thought": round(time.time() - start, 2)},
        }

    def timed_tool_node(state: AgentState):
        start = time.time()
        tool_output = ToolNode(tools).invoke(state)
        return {**tool_output, "metrics": {"03_Tools_IO": round(time.time() - start, 2)}}

    def observer_node(state: AgentState):
        current_step = state["approved_plan"][0] if state.get("approved_plan") else None
        remaining_plan = state["approved_plan"][1:] if state.get("approved_plan") else []
        last_message = state["messages"][-1]

        if isinstance(last_message, ToolMessage):
            tool_name = current_step["tool_name"] if current_step else "tool"
            snapshot = _truncate_text(getattr(last_message, "content", ""), 1500)
            past_steps = [f"{tool_name}: {snapshot}"]
        elif current_step and current_step["step_type"] == "respond":
            past_steps = [_truncate_text(getattr(last_message, "content", ""), 800)]
        else:
            past_steps = []

        return {"past_steps": past_steps, "approved_plan": remaining_plan}

    def synthesizer_node(state: AgentState):
        start = time.time()
        if state.get("final_mode") == "passthrough":
            return {"metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

        all_facts = "\n".join(state.get("past_steps", [])[-6:])
        normalized_request = state.get("normalized_request", {})
        risk_summary = ", ".join(state.get("risk_flags", [])) or "none"
        history_context = _format_recent_dialogue(state.get("messages", []), limit=6)
        memory_context = _format_recalled_memories(state.get("recalled_memories", []))

        response = planner_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a careful research assistant. "
                        "Answer using only the structured_request, explicit conversation context, recalled memory context, "
                        "and tool_facts. Treat tool_facts as the highest-priority evidence. "
                        "Recalled memory is secondary and may help with continuity, but it must not override direct tool evidence. "
                        "Do not invent papers, authors, dates, datasets, metrics, experimental results, or conclusions "
                        "that are not supported by the evidence. "
                        "If evidence is incomplete or missing, say so explicitly. "
                        "Distinguish clearly between supported facts and your own suggestions or inferences. "
                        "If you make a suggestion, label it as a suggestion."
                    )
                ),
                HumanMessage(
                    content=(
                        "Write a grounded answer for the user.\n"
                        "Requirements:\n"
                        "- First answer the user's actual request directly.\n"
                        "- Use only supported information from tool_facts and explicit conversation context.\n"
                        "- Use recalled_memory_context only for continuity, preferences, or prior confirmed decisions.\n"
                        "- If the tools did not provide enough evidence, say what is known and what remains uncertain.\n"
                        "- Never fabricate citations or missing details.\n"
                        "- Prefer concise, factual writing over generic filler.\n"
                        "- If helpful, end with one short next-step suggestion.\n\n"
                        f"conversation_context:\n{history_context}\n\n"
                        f"recalled_memory_context:\n{memory_context}\n\n"
                        f"structured_request:\n{json.dumps(normalized_request, ensure_ascii=False)}\n\n"
                        f"risk_flags:\n{risk_summary}\n\n"
                        f"tool_facts:\n{all_facts}\n\n"
                        f"latest_user_input:\n{_get_latest_user_input(state)}"
                    )
                ),
            ]
        )
        return {"messages": [response], "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

    def memory_writer_node(state: AgentState):
        start = time.time()
        latest_user_input = _get_latest_user_input(state)
        assistant_answer = _get_latest_assistant_answer(state)
        if not latest_user_input or not assistant_answer:
            return {"metrics": {"05_Memory_Write": round(time.time() - start, 2)}}

        user_id = state.get("user_id")
        thread_id = state.get("thread_id") or "default"
        tool_outputs = _collect_tool_outputs(state)
        conversation_excerpt = _collect_conversation_excerpt(state)
        store_turn_memory(
            user_id=user_id,
            thread_id=thread_id,
            user_input=latest_user_input,
            assistant_answer=assistant_answer,
            normalized_request=state.get("normalized_request", {}),
            tool_outputs=tool_outputs,
            conversation_excerpt=conversation_excerpt,
        )
        return {"metrics": {"05_Memory_Write": round(time.time() - start, 2)}}

    workflow = StateGraph(AgentState)
    workflow.add_node("memory_router", memory_router_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("tools", timed_tool_node)
    workflow.add_node("observer", observer_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("memory_writer", memory_writer_node)

    workflow.add_edge(START, "memory_router")
    workflow.add_edge("memory_router", "planner")
    workflow.add_conditional_edges("planner", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_conditional_edges("executor", lambda state: "tools" if state["messages"][-1].tool_calls else "observer")
    workflow.add_edge("tools", "observer")
    workflow.add_conditional_edges("observer", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_edge("synthesizer", "memory_writer")
    workflow.add_edge("memory_writer", END)

    return workflow.compile(checkpointer=build_agent_checkpointer(_CHECKPOINTER_STACK))


def _parse_json_object(raw_content: Any) -> dict:
    text = str(raw_content).strip()
    fenced = text.replace("```json", "").replace("```", "").strip()
    try:
        payload = json.loads(fenced)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        start = fenced.find("{")
        end = fenced.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                payload = json.loads(fenced[start : end + 1])
                return payload if isinstance(payload, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _get_latest_user_input(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        content = getattr(message, "content", None)
        if content and message.__class__.__name__ == "HumanMessage":
            return str(content)
    return state["input"]


def _stringify_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if text is not None:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content)


def _truncate_text(text: Any, limit: int = 1200) -> str:
    cleaned = " ".join(_stringify_content(text).split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit].rstrip() + " ..."


def _looks_like_memory_reference(text: str) -> bool:
    lowered = str(text or "").lower()
    hints = (
        "continue",
        "same",
        "before",
        "previous",
        "that paper",
        "those papers",
        "earlier",
        "刚才",
        "刚刚",
        "之前",
        "上次",
        "继续",
        "那个",
        "上述",
    )
    return any(hint in lowered or hint in text for hint in hints)


def _get_latest_assistant_answer(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        if message.__class__.__name__ == "AIMessage" and not getattr(message, "tool_calls", None):
            content = _stringify_content(getattr(message, "content", ""))
            if content:
                return content
    return ""


def _collect_tool_outputs(state: AgentState) -> list[str]:
    outputs: list[str] = []
    for message in state.get("messages", []):
        if message.__class__.__name__ == "ToolMessage":
            content = _truncate_text(getattr(message, "content", ""), limit=2200)
            if content:
                outputs.append(content)
    return outputs[-3:]


def _collect_conversation_excerpt(state: AgentState) -> list[dict[str, str]]:
    excerpt: list[dict[str, str]] = []
    for message in state.get("messages", []):
        role_name = message.__class__.__name__
        if role_name == "HumanMessage":
            excerpt.append({"role": "user", "content": _truncate_text(getattr(message, "content", ""), limit=900)})
        elif role_name == "AIMessage" and not getattr(message, "tool_calls", None):
            excerpt.append({"role": "assistant", "content": _truncate_text(getattr(message, "content", ""), limit=900)})
    return excerpt[-6:]
