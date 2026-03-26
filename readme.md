# DeepResearch Agent

一个基于 LangGraph 的科研论文助手。项目的核心目标不是让模型自由发挥，而是先把模糊输入收束成结构化请求，再把 Agent 推进到一条更稳定、可审计的执行路径上。

## 项目特性
- **结构化 Harness**：先把用户请求归一化为 `search_papers`、`query_local_db`、`summarize_paper` 或 `clarify`，避免自由文本任务在执行阶段漂移。
- **Planner / Executor / Synthesizer**：大模型先做结构化理解，再由批准后的步骤驱动工具调用，最后统一生成回答。
- **API + UI 分层**：`main.py` 提供 FastAPI 服务，`ui.py` 作为 Streamlit 客户端调用后端，方便后续替换前端或部署。
- **Live LLM 评测**：`evaluation.py` 使用同一份标准数据集跑在线模型评测，默认只 stub 工具输出，聚焦比较工具选择与参数提取质量。

## 核心文件
- `research_harness.py`：输入归一化、参数截断、拒识和计划生成。
- `agent.py`：LangGraph 工作流，负责 planner、executor、observer、synthesizer 串联。
- `main.py`：FastAPI 入口，负责线程 ID、运行时配置检查和预检。
- `ui.py`：调用后端 API 的 Streamlit 界面。
- `evaluation.py`：统一的 live LLM 评测脚本。
- `debug.py`：原生 OpenAI SDK 连通性与 function calling 烟雾测试。
- `test.py`：LangChain 并发工具调用烟雾测试。

## 环境配置
在根目录准备 `.env`：

```env
OPENAI_API_KEY=你的密钥
OPENAI_API_BASE=你的代理地址
DEEPRESEARCH_API_URL=http://localhost:8000/v1/chat
```

`DEEPRESEARCH_API_URL` 是可选项，只在你想让 `ui.py` 指向非本机后端时需要覆盖。

## 快速启动
1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 启动后端：

```bash
python main.py
```

3. 启动前端：

```bash
streamlit run ui.py
```

## 调试与验证
检查底层模型连接和 function calling：

```bash
python debug.py
```

检查 LangChain 侧的并行工具调用：

```bash
python test.py
```

## Live LLM 评测
默认评测命令：

```bash
python evaluation.py
```

说明：
- 数据集固定使用 `eval_dataset/standard_research_eval.json`。
- 默认会 stub 掉真实工具执行，避免论文下载和数据库状态影响评测稳定性。
- 如果你要跑真实工具链路，可以使用：

```bash
python evaluation.py --real-tools
```
