import streamlit as st
import requests
import time
import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# 1. 页面级配置
st.set_page_config(page_title="DeepResearch Pro | API Client", page_icon="🔬", layout="wide")

# API 地址（确保你的 main.py 正在运行）
API_URL = "http://localhost:8000/v1/chat"

# 2. 注入商业化 CSS
st.markdown("""
    <style>
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {padding-top: 2rem;}
        .stChatMessage {border-radius: 12px; margin-bottom: 1rem;}
        div[data-testid="metric-container"] {
            background-color: #f8f9fa; border: 1px solid #e9ecef;
            padding: 1rem; border-radius: 12px; text-align: center;
        }
        .welcome-container {
            display: flex; flex-direction: column; align-items: center;
            justify-content: center; text-align: center; margin-top: 10vh;
        }
        .welcome-container h1 {
            font-size: 3.5rem; background: linear-gradient(90deg, #2c3e50, #4ca1af);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        }
    </style>
""", unsafe_allow_html=True)

# 3. 侧边栏：中控台
with st.sidebar:
    st.markdown("### DeepResearch Pro")
    st.caption("API-Driven Edition v3.0")
    st.divider()
    
    # 工作区管理：这里的 ID 会传给 FastAPI 查数据库
    workspace_id = st.text_input("工作区 (Thread ID)", value="workspace_01")
    if st.button("切换/刷新工作区", use_container_width=True):
        st.session_state.messages = [] # 清空本地缓存展示，从后端重新拉取逻辑建议后续加
        st.rerun()

    st.divider()
    st.markdown("#### 服务监控")
    try:
        # 心跳检测
        response = requests.get("http://localhost:8000/", timeout=1)
        if response.status_code == 200:
            st.success("API Server: Online 🟢")
        else:
            st.error("API Server: Error 🔴")
    except:
        st.error("API Server: Offline ⚪")

# 4. 初始化本地对话缓存
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 5. 主界面渲染 ---

if not st.session_state.messages:
    # 欢迎页
    st.markdown(f"""
        <div class="welcome-container">
            <h1>Hello!</h1>
            <p style="font-size:1.5rem; color:gray;">What can I do for you?</p>
            <p style="font-size:14px; color:#8693ab; margin-top:10px;">
                您正连接至远程计算节点。当前的科研任务将由分布式后端处理。
            </p>
        </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("## 深度科研分析报告")
    st.caption(f"当前节点: {API_URL} | 会话: {workspace_id}")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# --- 6. 交互逻辑 ---
if user_input := st.chat_input("输入课题需求..."):
    # 立即展示用户输入
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    
    with st.chat_message("assistant"):
        with st.status("正在请求远程引擎...", expanded=True) as status:
            try:
                # 💡 核心：调用 FastAPI 接口
                payload = {"query": user_input, "thread_id": workspace_id}
                response = requests.post(API_URL, json=payload, timeout=180) # 设置长超时
                
                if response.status_code == 200:
                    res_data = response.json()
                    answer = res_data["answer"]
                    metrics = res_data["metrics"]
                    
                    status.update(label="计算完成", state="complete")
                    
                    # 渲染报告
                    st.markdown(answer)
                    
                    # 渲染指标看板
                    if metrics:
                        st.divider()
                        cols = st.columns(len(metrics))
                        for col, (k, v) in zip(cols, metrics.items()):
                            col.metric(k.split('_')[-1], f"{v}s")
                    
                    # 存入缓存
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    status.update(label="计算出错", state="error")
                    st.error(f"后端返回错误: {response.text}")
            except Exception as e:
                status.update(label="连接中断", state="error")
                st.error(f"无法连接到 API 服务: {e}")