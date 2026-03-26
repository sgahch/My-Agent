import json
import os
from typing import Iterator

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("DEEPRESEARCH_API_URL", "http://localhost:8000/v1/chat")
STREAM_URL = os.getenv(
    "DEEPRESEARCH_STREAM_URL",
    API_URL.removesuffix("/v1/chat") + "/v1/chat/stream",
)
HEALTH_URL = os.getenv(
    "DEEPRESEARCH_HEALTH_URL",
    API_URL.removesuffix("/v1/chat") + "/",
)

st.set_page_config(page_title="DeepResearch Pro | API Client", page_icon="DR", layout="wide")

st.markdown(
    """
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {padding-top: 2rem;}
        .stChatMessage {border-radius: 12px; margin-bottom: 1rem;}
        div[data-testid="metric-container"] {
            background-color: #f8f9fa;
            border: 1px solid #e9ecef;
            padding: 1rem;
            border-radius: 12px;
            text-align: center;
        }
        .welcome-container {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            margin-top: 10vh;
        }
        .welcome-container h1 {
            font-size: 3.5rem;
            background: linear-gradient(90deg, #2c3e50, #4ca1af);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "workspace_id" not in st.session_state:
    st.session_state.workspace_id = "workspace_01"


def render_metrics(metrics: dict) -> None:
    if not metrics:
        return

    st.divider()
    columns = st.columns(len(metrics))
    for column, (name, value) in zip(columns, metrics.items()):
        label = name.split("_", 1)[-1].replace("_", " ")
        column.metric(label, f"{value}s")


def iter_sse_events(response: requests.Response) -> Iterator[tuple[str, dict]]:
    event_name = "message"
    data_lines: list[str] = []

    for raw_line in response.iter_lines(decode_unicode=True):
        if raw_line is None:
            continue
        line = raw_line.strip()

        if not line:
            if data_lines:
                payload_text = "\n".join(data_lines)
                try:
                    payload = json.loads(payload_text)
                except json.JSONDecodeError:
                    payload = {"raw": payload_text}
                yield event_name, payload
            event_name = "message"
            data_lines = []
            continue

        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line.partition(":")[2].strip() or "message"
            continue
        if line.startswith("data:"):
            data_lines.append(line.partition(":")[2].strip())

    if data_lines:
        payload_text = "\n".join(data_lines)
        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError:
            payload = {"raw": payload_text}
        yield event_name, payload


def render_message_history() -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_metrics(message.get("metrics", {}))


with st.sidebar:
    st.markdown("### DeepResearch Pro")
    st.caption("API-driven client with SSE streaming")
    st.divider()

    workspace_id = st.text_input("Workspace / Thread ID", key="workspace_id")
    if st.button("Clear current chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("#### Service Health")
    try:
        response = requests.get(HEALTH_URL, timeout=1)
        if response.status_code == 200:
            st.success("API Server: Online")
        else:
            st.error(f"API Server: {response.status_code}")
    except requests.RequestException:
        st.error("API Server: Offline")


if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-container">
            <h1>Hello!</h1>
            <p style="font-size:1.5rem; color:gray;">What can I do for you?</p>
            <p style="font-size:14px; color:#8693ab; margin-top:10px;">
                The frontend now streams planner, tool, and final answer events from FastAPI.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown("## DeepResearch Session")
    st.caption(f"chat={workspace_id} | sync={API_URL} | stream={STREAM_URL}")
    render_message_history()


if user_input := st.chat_input("Describe your research task..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        captured_answer = ""
        captured_metrics: dict = {}
        captured_status = "success"

        with st.status("Connecting to the research engine...", expanded=True) as status:
            try:
                with requests.post(
                    STREAM_URL,
                    json={"query": user_input, "thread_id": workspace_id},
                    timeout=(5, 300),
                    stream=True,
                ) as response:
                    if response.status_code != 200:
                        status.update(label="Streaming request failed", state="error")
                        st.error(f"Backend error: {response.text}")
                    else:
                        for event_name, payload in iter_sse_events(response):
                            if event_name == "status":
                                label = payload.get("label", "Working...")
                                detail = payload.get("detail", "")
                                state = payload.get("state", "running")
                                status.update(label=label, state=state if state in {"running", "complete", "error"} else "running")
                                if detail:
                                    status.write(detail)
                            elif event_name == "update":
                                node = payload.get("node", "agent")
                                label = payload.get("label", "Update")
                                detail = payload.get("detail", "")
                                status.write(f"[{node}] {label}")
                                if detail:
                                    status.write(detail)
                            elif event_name == "answer":
                                captured_answer = payload.get("answer", captured_answer)
                                if captured_answer:
                                    answer_placeholder.markdown(captured_answer)
                            elif event_name == "final":
                                captured_answer = payload.get("answer", captured_answer)
                                captured_metrics = payload.get("metrics", {})
                                captured_status = payload.get("status", "success")
                                if captured_answer:
                                    answer_placeholder.markdown(captured_answer)
                                if captured_status == "clarify":
                                    final_label = "Need clarification"
                                elif captured_status == "partial":
                                    final_label = "Streaming complete with partial capture"
                                else:
                                    final_label = "Streaming complete"
                                status.update(label=final_label, state="complete")
                            elif event_name == "error":
                                captured_status = "error"
                                status.update(label="Streaming interrupted", state="error")
                                st.error(payload.get("detail", "Unknown streaming error"))

                if captured_answer:
                    render_metrics(captured_metrics)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": captured_answer,
                            "metrics": captured_metrics,
                            "status": captured_status,
                        }
                    )
                elif captured_status != "error":
                    fallback_message = "The stream finished without a final answer."
                    answer_placeholder.markdown(fallback_message)
                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": fallback_message,
                            "metrics": captured_metrics,
                            "status": "partial",
                        }
                    )
            except requests.RequestException as exc:
                status.update(label="Connection interrupted", state="error")
                st.error(f"Could not reach the API service: {exc}")
