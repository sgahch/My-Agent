import json
import os
import time
import operator
import sqlite3
from uuid import uuid4
from typing import Any, List, Annotated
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
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langgraph.graph import StateGraph, START, END
    from langgraph.prebuilt import ToolNode
    from langgraph.checkpoint.sqlite import SqliteSaver
    from tools import arxiv_research_tool, query_research_db, summarize_paper_tool

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_API_BASE")
    planner_llm = ChatOpenAI(model="Qwen/Qwen2.5-72B-Instruct", temperature=0.1, openai_api_key=api_key, base_url=base_url)
    tools = [arxiv_research_tool, query_research_db, summarize_paper_tool]

    def planner_node(state: AgentState):
        start = time.time()
        raw_user_input = _get_latest_user_input(state)
        prompt = ChatPromptTemplate.from_messages([
            ("system", "你是一个科研主管。请记住用户的个人信息（如学校、专业等）。参考历史对话，将需求拆解为2-4步任务。"),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}")
        ])
        history = state.get("messages", [])[-10:]
        planning_instruction = (
            "先把用户请求转成严格 JSON，不要输出解释。\n"
            "只允许这些 intent: search_papers, query_local_db, summarize_paper, clarify。\n"
            "JSON 字段固定为: "
            '{"intent":"","topic":null,"count":null,"paper_title":null,"question":null,'
            '"clarification_question":null,"ignored_intents":[]}\n'
            "如果用户有混合意图，只保留科研相关主意图，把其他动作放到 ignored_intents。"
        )
        res = (prompt | planner_llm).invoke(
            {
                "input": f"{planning_instruction}\n\n用户请求：{raw_user_input}",
                "history": history,
            }
        )

        planner_payload = _parse_planner_payload(res.content)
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

    def synthesizer_node(state: AgentState):
        start = time.time()
        if state.get("final_mode") == "passthrough":
            return {"metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

        all_facts = "\n".join(state["past_steps"])
        normalized_request = state.get("normalized_request", {})
        risk_summary = ", ".join(state.get("risk_flags", [])) or "none"
        history_context = ""
        for m in state.get("messages", [])[-8:]:
            role = "用户" if isinstance(m, HumanMessage) else "助手"
            history_context += f"{role}: {m.content}\n"

        res = planner_llm.invoke([
            SystemMessage(content="你是首席科学家。请结合历史对话中的用户信息（如学校）和科研事实撰写报告。"),
            HumanMessage(
                content=(
                    f"--- 历史对话回溯 ---\n{history_context}\n\n"
                    f"--- 结构化请求 ---\n{json.dumps(normalized_request, ensure_ascii=False)}\n\n"
                    f"--- 风险标记 ---\n{risk_summary}\n\n"
                    f"--- 科研事实积累 ---\n{all_facts}\n\n"
                    f"当前用户需求：{_get_latest_user_input(state)}"
                )
            )
        ])
        return {"messages": [res], "metrics": {"04_Synthesizer_Final": round(time.time() - start, 2)}}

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
            past_steps = [f"{tool_name}: {str(last_message.content)[:500]}"]
        elif current_step and current_step["step_type"] == "respond":
            past_steps = [str(last_message.content)[:500]]
        else:
            past_steps = []

        return {"past_steps": past_steps, "approved_plan": remaining_plan}

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node); workflow.add_node("executor", executor_node)
    workflow.add_node("tools", timed_tool_node); workflow.add_node("observer", observer_node)
    workflow.add_node("synthesizer", synthesizer_node)
    
    workflow.add_edge(START, "planner")
    workflow.add_conditional_edges("planner", lambda x: "executor" if x["approved_plan"] else "synthesizer")
    workflow.add_conditional_edges("executor", lambda x: "tools" if x["messages"][-1].tool_calls else "observer")
    workflow.add_edge("tools", "observer")
    workflow.add_conditional_edges("observer", lambda x: "executor" if x["approved_plan"] else "synthesizer")
    workflow.add_edge("synthesizer", END)

    conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
    return workflow.compile(checkpointer=SqliteSaver(conn))


def _parse_planner_payload(raw_content: str) -> dict:
    text = str(raw_content).strip()
    fenced = text.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(fenced)
    except json.JSONDecodeError:
        start = fenced.find("{")
        end = fenced.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(fenced[start:end + 1])
            except json.JSONDecodeError:
                return {}
        return {}


def _get_latest_user_input(state: AgentState) -> str:
    for message in reversed(state.get("messages", [])):
        content = getattr(message, "content", None)
        if content and message.__class__.__name__ == "HumanMessage":
            return str(content)
    return state["input"]
