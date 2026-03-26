import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("DEEPRESEARCH_API_URL", "http://localhost:8000/v1/chat")
HEALTH_URL = os.getenv("DEEPRESEARCH_HEALTH_URL", API_URL.removesuffix("/v1/chat") + "/")

st.set_page_config(page_title="DeepResearch Pro | API Client", page_icon="🔬", layout="wide")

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


with st.sidebar:
    st.markdown("### DeepResearch Pro")
    st.caption("API-driven client")
    st.divider()

    workspace_id = st.text_input("工作区 (Thread ID)", key="workspace_id")
    if st.button("清空当前会话展示", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.markdown("#### 服务监控")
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
                当前前端只负责交互和展示，真正的 research pipeline 在 FastAPI 后端执行。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown("## 深度科研分析报告")
    st.caption(f"当前节点: {API_URL} | 会话: {workspace_id}")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

if user_input := st.chat_input("输入课题需求..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.status("正在请求远程引擎...", expanded=True) as status:
            try:
                response = requests.post(
                    API_URL,
                    json={"query": user_input, "thread_id": workspace_id},
                    timeout=180,
                )

                if response.status_code != 200:
                    status.update(label="计算出错", state="error")
                    st.error(f"后端返回错误: {response.text}")
                else:
                    payload = response.json()
                    answer = payload.get("answer", "后端没有返回答案。")
                    metrics = payload.get("metrics", {})
                    result_status = payload.get("status", "success")

                    status_label = "需要补充信息" if result_status == "clarify" else "计算完成"
                    status.update(label=status_label, state="complete")
                    st.markdown(answer)
                    render_metrics(metrics)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
            except requests.RequestException as exc:
                status.update(label="连接中断", state="error")
                st.error(f"无法连接到 API 服务: {exc}")
