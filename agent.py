import json
import operator
import os
import sqlite3
import time
from typing import Annotated, Any, List
from uuid import uuid4

from typing_extensions import TypedDict

from research_harness import build_execution_plan, build_structured_request


class AgentState(TypedDict):
    input: str
    normalized_request: dict
    approved_plan: List[dict]
    risk_flags: Annotated[List[str], operator.add]
    final_mode: str
    past_steps: Annotated[List[str], operator.add]
    messages: Annotated[List[Any], operator.add]
    metrics: Annotated[dict, operator.ior]


def create_research_agent():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langchain_openai import ChatOpenAI
    from langgraph.checkpoint.sqlite import SqliteSaver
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

    def planner_node(state: AgentState):
        start = time.time()
        raw_user_input = _get_latest_user_input(state)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a research request normalizer. Keep user context from recent conversation when needed. "
                    "Output only strict JSON and do not include explanations.",
                ),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{input}"),
            ]
        )
        history = state.get("messages", [])[-10:]
        planning_instruction = (
            "Allowed intents: search_papers, query_local_db, summarize_paper, clarify.\n"
            "Return JSON with exactly these keys:\n"
            '{"intent":"","topic":null,"paper_title":null,"author":null,"year":null,'
            '"category":null,"citation_count":null,"count":null,"question":null,'
            '"clarification_question":null,"ignored_intents":[]}\n'
            "Rules:\n"
            "- Use null for missing fields.\n"
            "- citation_count means the minimum desired citation threshold.\n"
            "- If the user asks for recent or latest work, keep year as null unless the user gave an explicit year.\n"
            "- category should prefer an arXiv code such as cs.CV or cs.CL when obvious.\n"
            "- If the request is mixed, keep the main research intent and place unrelated actions into ignored_intents.\n"
            "- If the request is not actionable, use intent=clarify."
        )
        response = (prompt | planner_llm).invoke(
            {
                "input": f"{planning_instruction}\n\nuser_request: {raw_user_input}",
                "history": history,
            }
        )

        planner_payload = _parse_planner_payload(response.content)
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
            snapshot = str(last_message.content)[:1500]
            past_steps = [f"{tool_name}: {snapshot}"]
        elif current_step and current_step["step_type"] == "respond":
            past_steps = [str(last_message.content)[:800]]
        else:
            past_steps = []

        return {"past_steps": past_steps, "approved_plan": remaining_plan}

    def synthesizer_node(state: AgentState):
        start = time.time()
        if state.get("final_mode") == "passthrough":
            return {"metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

        all_facts = "\n".join(state["past_steps"])
        normalized_request = state.get("normalized_request", {})
        risk_summary = ", ".join(state.get("risk_flags", [])) or "none"
        history_context = ""
        for message in state.get("messages", [])[-8:]:
            role = "user" if isinstance(message, HumanMessage) else "assistant"
            history_context += f"{role}: {message.content}\n"

        response = planner_llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are the final research assistant. Use the structured request, conversation context, "
                        "risk flags, and collected tool facts to write a clear answer."
                    )
                ),
                HumanMessage(
                    content=(
                        f"conversation_context:\n{history_context}\n\n"
                        f"structured_request:\n{json.dumps(normalized_request, ensure_ascii=False)}\n\n"
                        f"risk_flags:\n{risk_summary}\n\n"
                        f"tool_facts:\n{all_facts}\n\n"
                        f"latest_user_input:\n{_get_latest_user_input(state)}"
                    )
                ),
            ]
        )
        return {"messages": [response], "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("tools", timed_tool_node)
    workflow.add_node("observer", observer_node)
    workflow.add_node("synthesizer", synthesizer_node)

    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges("planner", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_conditional_edges("executor", lambda state: "tools" if state["messages"][-1].tool_calls else "observer")
    workflow.add_edge("tools", "observer")
    workflow.add_conditional_edges("observer", lambda state: "executor" if state["approved_plan"] else "synthesizer")
    workflow.add_edge("synthesizer", END)

    connection = sqlite3.connect("agent_memory.db", check_same_thread=False)
    return workflow.compile(checkpointer=SqliteSaver(connection))


def _parse_planner_payload(raw_content: str) -> dict:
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
