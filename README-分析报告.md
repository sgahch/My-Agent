# DeepResearch Agent — 完整代码分析报告

---

## 1. 项目整体认知

### 这是什么项目？

**DeepResearch Agent** 是一个基于大语言模型（LLM）的**科研论文智能助手**。它不是一个简单的"ChatGPT 套壳"，而是一个精心设计的**多阶段 Agent 系统**，专门解决科研文献检索、总结和管理的问题。

### 核心功能

| 功能 | 说明 |
| --- | --- |
| **论文搜索** | 用户用自然语言描述需求 → Agent 自动结构化 → 跨多个数据源搜索论文 |
| **论文总结** | 下载 PDF 全文 → 语义分块 → 本地索引 → 生成 grounded summary |
| **本地知识库查询** | 基于混合检索（稠密向量 + BM25 稀疏检索）从已索引论文中检索 |
| **多轮对话记忆** | 自动提取约束、偏好、决策等"长时记忆"，支持跨轮次上下文继承 |
| **流式输出** | SSE 实时推送 Agent 各阶段的执行进度 |

### 适用场景

- 研究人员快速查找某个领域的相关论文
- 对特定论文进行深度理解和总结
- 跨多个论文进行对比分析
- 构建自己的论文知识库

### 技术定位

这是一个 **LLM Agent 框架**的经典实现，定位介于"简单 Chatbot"和"全自动研究助手"之间。它的设计哲学是：**不信任 LLM 自由发挥，而是将 LLM 约束在结构化的流水线里**。

---

## 2. 项目架构分析

### 目录结构

```
my-first-project/
├── main.py                  # FastAPI 后端入口 — HTTP API 服务
├── ui.py                    # Streamlit 前端 — 用户界面
├── agent.py                 # LangGraph 工作流 — Agent 核心编排引擎  ← ★最核心
├── research_harness.py      # 请求归一化 — 模糊输入 → 结构化参数 ← ★核心
├── tools.py                 # 工具实现 — 论文搜索/总结/本地查询   ← ★核心
├── rag_pipeline.py          # RAG 管道 — PDF解析/语义分块/混合检索
├── conversation_memory.py   # 对话记忆 — 长时记忆的存储与召回
├── storage.py               # 存储层 — SQLite/PostgreSQL 抽象
├── database.py              # 向量数据库 — Chroma + BGE-M3 Embedding
├── evaluation.py            # 评测脚本 — 自动化工具选择评测
├── debug.py                 # 连通性测试
├── test.py                  # 并发工具调用测试
├── litsearch_eval.py        # 文献检索专项评测
├── eval_dataset/            # 评测数据集
├── research_papers/         # 下载的论文 PDF 存放目录
└── requirements.txt         # 依赖
```

### 模块关系架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                         用户界面层                                │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  ui.py (Streamlit)                                        │  │
│  │  - 登录 / 注册 / 会话管理                                    │  │
│  │  - SSE 流式渲染                                            │  │
│  │  - 聊天线程管理                                             │  │
│  └───────────────────────┬───────────────────────────────────┘  │
│                          │ HTTP + SSE                            │
├──────────────────────────┼──────────────────────────────────────┤
│                          ▼            API 网关层                  │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │  main.py (FastAPI)                                        │  │
│  │  - POST /v1/chat         同步调用                          │  │
│  │  - POST /v1/chat/stream  流式调用 ← 推荐                   │  │
│  │  - /auth/*               用户认证                          │  │
│  │  - /v1/threads/*         会话线程管理                       │  │
│  └───────────────────────┬───────────────────────────────────┘  │
│                          │                                       │
│     ┌────────────────────┼───────────────────┐                  │
│     ▼                    ▼                    ▼                  │
│  ┌──────────────────────────────────────────────────┐          │
│  │           前置处理 (Preflight)                     │          │
│  │  research_harness.py                              │          │
│  │  - 正则提取 topic / author / year / category       │          │
│  │  - 参数归一化 / 截断 / 合法性校验                    │          │
│  │  - 意图分类: search / query_local / summarize      │          │
│  │  - 上下文继承 (跨轮次)                              │          │
│  └───────────────────────┬──────────────────────────┘          │
│                          ▼                                       │
│  ┌──────────────────────────────────────────────────┐          │
│  │          Agent 编排引擎 (agent.py)                 │          │
│  │                                                   │          │
│  │  memory_router → planner → executor               │          │
│  │       ▲                          │                │          │
│  │       │                          ▼                │          │
│  │  memory_writer ← synthesizer ← observer           │          │
│  │                          ↑         │               │          │
│  │                          │   tools (ToolNode)     │          │
│  │                          │         │               │          │
│  │                          └─────────┘               │          │
│  └───────────────────────┬──────────────────────────┘            │
│                          │                                       │
│     ┌────────────────────┼───────────────┬──────────────┐       │
│     ▼                    ▼               ▼              ▼       │
│  ┌────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────┐   │
│  │ arxiv  │  │  OpenAlex    │  │  CrossRef    │  │ DuckDuckGo│  │
│  │  API   │  │    API       │  │    API       │  │  (Web)    │  │
│  └───┬────┘  └──────┬───────┘  └──────┬───────┘  └─────┬────┘   │
│      │              │                 │                 │       │
│      └──────────────┴─────────────────┴─────────────────┘       │
│                              │                                  │
│                              ▼                                  │
│  ┌──────────────────────────────────────────────────┐           │
│  │           候选排序 & 重写循环                       │          │
│  │  tools.py: _score_candidates                      │          │
│  │  - 向量语义分 + BM25 词覆盖 + 焦点短语匹配           │          │
│  │  - 时间 / 引用 / 来源权重加权                       │          │
│  │  - LLM 辅助重排序 (针对复杂查询)                    │          │
│  │  - 自动重写查询 (最多 2 轮)                         │          │
│  └───────────────────────┬──────────────────────────┘           │
│                          ▼                                       │
│  ┌──────────────────────────────────────────────────┐           │
│  │          RAG 管道 (rag_pipeline.py)                │          │
│  │  - PDF 下载 → 文本提取 → 语义分块                   │          │
│  │  - Chroma 向量存储 + 稀疏索引 (BM25)                │          │
│  │  - 混合检索: Dense + Sparse → RRF 融合             │          │
│  └──────────────────────────────────────────────────┘           │
│                                                                  │
├──────────────────────────────────────────────────────────────────┤
│                         存储层                                    │
│  ┌────────────────────────────────────────────────────────────┐  │
│  │  storage.py / database.py / conversation_memory.py         │  │
│  │  - SQLite / PostgreSQL: 用户 / 会话 / 线程 / 消息 / 记忆     │  │
│  │  - Chroma: 向量存储 + BGE-M3 Embedding                      │  │
│  │  - LangGraph Checkpointer: Agent 状态持久化                 │  │
│  └────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

### 核心设计决策

**为什么用两层 "Harness"？**

项目有两层输入处理：

1. **`main.py` 的 `_preflight_request`** — 用纯正则 + 规则做快速预检，能在 Agent 启动前就拦截无意义的请求（比如空输入、无法解析的请求），避免浪费 LLM 调用。
2. **`agent.py` 的 `planner_node`** — 用 LLM 做深度语义理解，补全正则难以处理的模糊表达。

这是一个**"快速规则 → 慢速 LLM"**的两级漏斗。

---

## 3. 技术栈分析

### 核心技术一览

| 技术 | 承担角色 | 选型理由 |
| --- | --- | --- |
| **LangGraph** | Agent 编排框架 | 提供有状态的多节点工作流，支持条件分支和检查点持久化 |
| **LangChain** | LLM 工具链 | 提供 ChatOpenAI、Tool、Document 等基础抽象 |
| **Streamlit** | 前端 UI | 纯 Python 快速构建数据应用，无需前后端分离 |
| **FastAPI** | HTTP 服务 | 高性能异步 Python Web 框架，原生支持 SSE 流式响应 |
| **Chroma** | 向量数据库 | 轻量级本地向量存储，无需额外部署服务 |
| **BGE-M3** | Embedding 模型 | 多语言支持（中英文），8192 token 上下文，高性价比 |
| **Qwen2.5** | LLM | 通过 OpenAI 兼容 API 调用，支持 function calling |
| **SQLAlchemy** | ORM | 统一的 SQLite / PostgreSQL 抽象层 |
| **arXiv / OpenAlex / CrossRef / Semantic Scholar** | 论文数据源 | 多源交叉检索，互补覆盖 |
| **PyPDF** | PDF 解析 | 轻量级纯 Python PDF 解析器 |
| **BM25（自实现）** | 稀疏检索 | 关键词级精确匹配，补充向量检索的语义漂移 |

### 初学者需要补的知识

如果你想完全理解这个项目，建议按顺序学习：

1. **LangGraph 基础** — `StateGraph`、`Node`、`Edge`、`ConditionalEdge`、`Checkpointer`，这是 Agent 骨架
2. **LangChain 的 Message 体系** — `HumanMessage`、`AIMessage`、`ToolMessage`、`SystemMessage`，这是信息载体
3. **RAG（检索增强生成）** — Dense Retrieval（向量相似度）+ Sparse Retrieval（BM25）+ RRF 融合
4. **SSE（Server-Sent Events）** — 服务端推送技术
5. **Embedding 模型原理** — 文本转向量的数学原理
6. **Function Calling** — LLM 如何选择和调用工具

---

## 4. 项目运行流程

### 完整调用链路

以用户输入 _"帮我找 3 篇关于自动驾驶的论文"_ 为例：

```
用户输入: "帮我找3篇关于自动驾驶的论文"
    │
    ▼
┌─ STEP 0: main.py — 前置预检 ──────────────────────────────────┐
│  _preflight_request(query)                                       │
│  1. 调用 research_harness.build_structured_request()             │
│  2. 正则提取: count=3, topic="自动驾驶"                           │
│  3. 意图分类: intent="search_papers"                             │
│  4. 输出: 结构化请求 {intent, topic, count, ...}                 │
│  5. 检查是否是跨轮次 follow-up → 从历史继承上下文                  │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 1: agent.py — memory_router ─────────────────────────────┐
│  检查用户是否在引用之前的对话                                      │
│  - 搜索 turn_memories 表 → 候选记忆列表                           │
│  - LLM 决策: use_memory? selected_ids?                          │
│  - 如果是 follow-up (如"继续"、"刚才那篇") → 自动加载记忆          │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 2: agent.py — planner ───────────────────────────────────┐
│  1. 构造 planning_instruction (JSON schema 约束)                  │
│  2. 输入: 用户原始请求 + 对话历史 + 召回记忆                        │
│  3. LLM 输出: {"intent":"search_papers","topic":"autonomous     │
│     driving","count":3,...}                                      │
│  4. build_structured_request() — 参数归一化、校验、截断            │
│  5. build_execution_plan() — 生成执行计划列表                     │
│     计划: [{step_type:"tool", tool_name:"arxiv_research_        │
│            tool", args:{topic,count,...}}]                       │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 3: agent.py — executor ──────────────────────────────────┐
│  从 approved_plan 取第一个步骤                                    │
│  构造 AIMessage(tool_calls=[{name:"arxiv_research_tool",        │
│                               args:{...}}])                      │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 4: tools.py — arxiv_research_tool ───────────────────────┐
│  1. bootstrap_search_filters() — LLM 辅助查询扩展                 │
│     - 生成 query_variants (多种查询表述)                           │
│     - 生成 latent_clues (隐含线索词)                               │
│  2. 并行搜索 4 个数据源:                                          │
│     - arXiv API (python-arxiv 库)                                │
│     - OpenAlex API (REST)                                        │
│     - CrossRef API (REST)                                        │
│     - DuckDuckGo Web 搜索                                         │
│  3. _merge_candidate_sources() — 去重合并                        │
│  4. 候选不足时的条件补充查询 (category 松弛等)                     │
│  5. Semantic Scholar API — 补充引用计数                          │
│  6. _score_candidates() — 多维评分                               │
│     - 向量语义分 (Chroma embedding → cosine)                      │
│     - 词覆盖分 (BM25-style token overlap)                        │
│     - 焦点短语分 (focus_phrase_score)                             │
│     - 时间 / 引用 / 来源 / 领域加分                                │
│  7. LLM 重排序 (_llm_rerank_candidates) — 仅对复杂查询            │
│  8. 检查是否需要重写查询 (_should_rewrite)                        │
│     - 如果 top_semantic < 阈值 → _rewrite_search_filters         │
│     - 最多重试 bounded_rewrite_limit 次                           │
│  9. PDF 下载 → 语义分块 → Chroma 入库                             │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 5: agent.py — observer ──────────────────────────────────┐
│  1. 获取工具执行结果                                               │
│  2. 截断输出 (防 token 爆炸)                                      │
│  3. 追加到 past_steps                                             │
│  4. 从 approved_plan 移除已执行步骤                                │
│  5. 如果还有剩余步骤 → 回到 executor (循环)                         │
│     如果计划为空 → 进入 synthesizer                                │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 6: agent.py — synthesizer ───────────────────────────────┐
│  1. 收集所有 past_steps (工具输出)                                 │
│  2. 构建 grounded answer:                                        │
│     - 纯搜索 → _build_grounded_search_answer (格式化结果列表)       │
│     - 搜索+总结 → _build_grounded_search_summary_answer           │
│     - 复杂 → LLM synthesizer (严格约束不可编造)                    │
│  3. 输出 final_answer                                             │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 7: agent.py — memory_writer ─────────────────────────────┐
│  1. 提取本轮的 user_input + assistant_answer                      │
│  2. _generate_memory_card() — LLM 生成记忆卡片                    │
│     {summary, keywords, importance_score, memory_kind,           │
│      compact_payload: {goal, constraints, entities, ...}}        │
│  3. 向量化 summary + keywords                                     │
│  4. 写入 turn_memories 表                                         │
│  5. 分级存储: critical > salient > trace                          │
└─────────────────────────────────────────────────────────────────┘
    │
    ▼
┌─ STEP 8: main.py — 流式返回 ───────────────────────────────────┐
│  SSE 事件流:                                                      │
│  event: status  → "Harness preflight completed"                  │
│  event: update  → {node:"memory_router", ...}                    │
│  event: update  → {node:"planner", ...}                          │
│  event: update  → {node:"executor", ...}                         │
│  event: update  → {node:"tools", ...}                            │
│  event: update  → {node:"observer", ...}                         │
│  event: answer  → {answer: "..."}                                │
│  event: final   → {thread_id, answer, metrics, status}           │
└─────────────────────────────────────────────────────────────────┘
```

### 关键入口文件

| 文件 | 行号 | 作用 |
| --- | --- | --- |
| [main.py](main.py#L840-L843) | 启动入口 | `uvicorn.run(app, host="0.0.0.0", port=8000)` |
| [main.py](main.py#L781-L837) | SSE 流式 API | `POST /v1/chat/stream` 端点 |
| [agent.py](agent.py#L301-L680) | Agent 构建 | `create_research_agent()` — 定义 StateGraph 工作流 |
| [agent.py](agent.py#L436-L516) | Planner 节点 | 请求理解和计划生成 |
| [agent.py](agent.py#L559-L638) | Synthesizer 节点 | 最终回答生成 |
| [tools.py](tools.py#L1811-L1981) | 核心工具 | `arxiv_research_tool` — 搜索 + 排序 + 下载 |

---

## 5. 核心代码深入分析

### 文件 1: [agent.py](agent.py) — Agent 编排引擎

**职责**: 用 LangGraph 的 `StateGraph` 定义 7 个节点的有向图工作流。

**为什么要用 LangGraph 而不是简单的链式调用？**

简单类比：如果你要做一个"订餐助手"，最朴素的做法是 `step1() → step2() → step3()`。但如果 step2 失败需要重试，或者某些情况下要跳过 step3，代码就会越来越复杂。

LangGraph 的本质是**把 Agent 的决策流建模成状态机**。每个节点是一个纯函数 `state → state_update`，边定义了状态转移规则。这带来了 3 个好处：

- **可检查点** — 任何时刻的状态都可以持久化，用户断线重连后继续
- **可观测** — 每个节点的输入输出都可以被监控（体现在 SSE 事件里）
- **可组合** — 可以轻松插入新节点而不影响现有逻辑

**核心设计 — AgentState**：

```python
class AgentState(TypedDict):
    input: str                        # 用户原始输入
    normalized_request: dict          # 结构化后的请求 (由 planner 填充)
    approved_plan: List[dict]         # 执行计划 (由 planner 生成, observer 消费)
    memory_candidates: list[dict]     # 记忆候选 (由 memory_router 填充)
    recalled_memories: list[dict]     # 实际召回的记忆
    risk_flags: Annotated[List[str], operator.add]  # ← 累加器! 各节点追加
    past_steps: Annotated[List[str], operator.add]  # ← 累加器!
    messages: Annotated[List[Any], operator.add]    # ← 累加器! 消息历史
    metrics: Annotated[dict, operator.ior]          # ← 累加器! 性能指标
```

`Annotated[type, operator.add]` 是 LangGraph 的 **Reducer** 机制——不是替换整个字段，而是**追加**。这解决了并发节点写入冲突的问题。

**工作流的条件边**:

```python
# planner → executor 或 synthesizer (无计划时直接回答)
workflow.add_conditional_edges("planner",
    lambda state: "executor" if state["approved_plan"] else "synthesizer")

# observer → executor 或 synthesizer (计划还有剩余步骤 → 继续)
workflow.add_conditional_edges("observer",
    lambda state: "executor" if state["approved_plan"] else "synthesizer")
```

这是关键的循环机制：`executor → tools → observer → executor → ...`，直到 `approved_plan` 为空。

---

### 文件 2: [research_harness.py](research_harness.py) — 请求结构化

**职责**: 将自然语言请求转换为结构化的搜索参数。

**设计思想 — "规则引擎 + 启发式"而非纯 LLM**:

这个文件约 830 行，但没有一次 LLM 调用。它用：

- **正则表达式** 提取年份、作者、论文标题、引用数
- **关键词黑名单** 过滤停用词和噪音
- **类别别名映射** 将 `"computer vision"` → `"cs.CV"`
- **中文数字解析** `"三篇"` → `3`

**为什么要这样做？**

| 维度 | 规则引擎 | LLM |
| --- | --- | --- |
| 成本 | 零 | 每次调用都有 token 成本 |
| 速度 | 微秒级 | 秒级 |
| 确定性 | 不会"幻觉" | 可能输出不一致的结果 |

对于年份、数字等结构化信息，规则比 LLM 更可靠。

**关键函数 `build_structured_request()`**（[research_harness.py:120](research_harness.py#L120)）：

```python
def build_structured_request(raw_query, planner_payload=None):
    # 1. 从原始查询做正则提取 (纯本地计算)
    count = _extract_requested_count(query)      # "3篇" → 3
    year = _extract_year(query)                    # "2024" → 2024
    author = _extract_author(query)                # "by Hinton" → "Hinton"
    paper_title = _extract_paper_title(query)      # "《Attention Is All You Need》"
    topic = _extract_topic(query)                  # "自动驾驶" → "自动驾驶"

    # 2. 如果 planner (LLM) 提供了结果，做合并和冲突处理
    topic = _choose_topic(planner_topic, heuristic_topic, query, risk_flags)
    # → 启发式 topic 更具体时保留启发式

    # 3. 根据意图分支返回不同的结构化请求
```

---

### 文件 3: [tools.py](tools.py) — 核心工具

**职责**: 实现三大工具（论文搜索、本地查询、论文总结），其中 `arxiv_research_tool` 是核心。

**论文搜索的"重写循环"设计**（[tools.py:1860](tools.py#L1860)）：

```python
for attempt in range(bounded_rewrite_limit + 1):  # 最多重试 2 次
    query, candidates = _search_candidates(filters, pool_size)
    ranked = _score_candidates(question, filters, candidates)

    if not _should_rewrite(ranked, filters, min_relevance):
        break  # 结果够好了，停止

    # 结果不够好 → 重新构造查询
    rewritten_filters = _rewrite_search_filters(question, filters, ranked)
    if rewritten_filters == filters:
        break  # 没有新变化，停止
    filters = rewritten_filters
```

这是一个**渐进式检索**策略：

1. **第一轮**：用 LLM bootstrapped 的初始查询搜索
2. 如果结果语义分不高 → 从 top candidates 的标题中提取"线索词"
3. 用线索词构造新的查询变体
4. 重复，直到结果满意或用完重试次数

**候选评分系统**（[tools.py:1266](tools.py#L1266)）：

```
overall_score =
    semantic_score      × 0.44   (向量余弦相似度)
  + coverage_score      × 0.18   (关键术语匹配率)
  + title_overlap_score × 0.10   (标题术语重叠)
  + focus_phrase_score  × 0.06   (焦点短语精确匹配)
  + latent_clue_score   × 0.08   (隐含线索词匹配)
  + time_score          × 0.12   (时间新鲜度 / 经典度)
  + citation_score      × 0.04   (引用数达标度)
  + source_rank_score   × 0.02   (在 API 结果中的排名)
  + capability_bonus              (查询类型专项加分)
  + agent_domain_bonus            (AI 领域专项加分)
```

---

### 文件 4: [rag_pipeline.py](rag_pipeline.py) — RAG 管道

**职责**: PDF 处理全流程 — 下载 → 文本提取 → 语义分块 → 混合检索。

**语义分块算法**（[rag_pipeline.py:172](rag_pipeline.py#L172)）：

传统分块是按固定长度切（每 500 字一块），但这会把一个观点撕成两半。语义分块的做法是：

1. 把全文拆成句子
2. 用 Embedding 模型计算相邻句子的语义相似度
3. 计算所有相邻相似度的均值和标准差
4. **自适应阈值** = `max(0.42, 均值 - 0.35 × 标准差)`
5. 当相邻相似度低于阈值 → 在此处切分

> 类比：就像读文章时，话题转换的地方自然会产生一个"断点"。

**混合检索 (Hybrid Retrieval)**（[rag_pipeline.py:491](rag_pipeline.py#L491)）：

```
Dense Retrieval (向量)              Sparse Retrieval (BM25)
        │                                  │
        ▼                                  ▼
  Chroma similarity_search           BM25 关键词计分
  (语义相似 "自动驾驶" ≈ "self-       (精确匹配 "ResNet" ≠ "CNN")
   driving car")
        │                                  │
        └──────────────┬───────────────────┘
                       ▼
                RRF 融合 (Reciprocal Rank Fusion)
                fusion_score = Σ 1 / (k + rank)
                       │
                       ▼
                二次 Rerank (语义 + 关键词 + 时间)
                       │
                       ▼
                  Top-K 结果
```

---

### 文件 5: [conversation_memory.py](conversation_memory.py) — 对话记忆

**职责**: 跨轮次的长时记忆系统。

**记忆的生命周期**：

```
存储: 每轮对话结束 → memory_writer_node
     ↓
     生成记忆卡片 (LLM):
     {summary, keywords, importance_score, memory_kind,
      compact_payload: {goal, constraints, entities, open_loops}}
     ↓
     向量化 → 写入 turn_memories 表
     ↓
     分级: critical (>0.80) > salient (>0.55) > trace

召回: 新对话开始 → memory_router_node
     ↓
     1. 向量检索 + 关键词检索 → 候选记忆列表
     2. LLM 判断: use_memory? selected_ids?
     3. 根据 storage_tier 选择 payload 详细度:
        critical → full_payload (完整)
        salient  → compact_payload (精简)
        trace    → summary only (仅摘要)
```

**记忆分级的意义**: 不是所有对话都同等重要。用户说"帮我找论文"产生的记忆是 `trace` 级（低价值），而"以后默认引用数至少 100"是 `constraint` 级 → `critical` 级（高价值，永久保留完整信息）。

---

## 6. 设计思想分析

### 使用的设计模式

| 模式 | 所在位置 | 选型理由 |
| --- | --- | --- |
| **状态机 (State Machine)** | [agent.py](agent.py) LangGraph | Agent 执行流的多分支控制 |
| **管道 (Pipeline)** | [agent.py](agent.py) 节点链 | 数据依次通过处理阶段 |
| **策略 (Strategy)** | [storage.py](storage.py) 多后端 | SQLite / PostgreSQL 可切换 |
| **观察者 (Observer)** | [agent.py](agent.py) observer_node | 记录每步执行结果 |
| **装饰器 (Decorator)** | `@tool`, `@lru_cache` | 工具注册、结果缓存 |
| **模板方法 (Template)** | [research_harness.py](research_harness.py) | 固定流程 + 可变参数提取 |
| **建造者 (Builder)** | `_build_*_query` 系列函数 | 逐步构造复杂查询 |
| **适配器 (Adapter)** | `_*_result_to_candidate` 系列函数 | 不同 API 结果统一格式 |

### 优秀工程实践

**1. 分级降级策略**

- Embedding 失败 → 退化为 token overlap 评分
- 向量 DB 不可用 → 退化为纯 BM25
- 流式失败 → 退化为同步 invoke 模式
- PostgreSQL 不可用 → 自动降为 SQLite

**2. 风险标记 (Risk Flags)**

每个处理阶段都会追加 `risk_flags`，如 `"category_defaulted_to_cs.AI"`、`"year_out_of_range_reset"`。这让 Synthesizer 知道哪些信息可能不可靠，从而在回答中加入适当的免责声明。

**3. 参数合法性校验**

- `year < 1991 or year > current_year + 1` → 重置
- `count > 10` → 截断为 10
- `citation_count > 100000` → 截断
- `topic > 260 chars` → 截断 + 标记

**4. 上下文继承 (Context Inheritance)**

当检测到 follow-up 请求（"继续"、"然后呢"、"这篇论文的优缺点"），自动从上一轮继承 `paper_title` / `topic`，不需要用户重复。

**5. SSE 流式事件分级**

| 事件类型 | 用途 |
| --- | --- |
| `status` | 元信息和阶段状态 |
| `update` | 各节点的进度日志 |
| `answer` | 实时回答流 |
| `error` | 错误信息 |
| `final` | 最终结果和完整 metrics |

---

## 7. 学习路线

### 第一阶段：理解系统骨架（1–2 天）

**目标**: 理解"用户输入进来了，经历了什么，最终输出了什么"。

| 顺序 | 文件 | 重点看什么 | 跳过什么 |
| --- | --- | --- | --- |
| 1 | [readme.md](readme.md) | 项目概述 | — |
| 2 | [main.py](main.py#L781-L837) | `chat_with_agent_stream` — 完整的流式处理流程 | 认证相关代码 |
| 3 | [agent.py](agent.py#L301-L680) | `create_research_agent()` — 7 个节点的图和边 | 辅助函数 |
| 4 | [agent.py](agent.py#L662-L680) | `StateGraph` 图的构建过程 | — |

**检验标准**: 能画出 7 个节点的执行流程图，说出每个节点的输入输出。

### 第二阶段：理解数据处理（2–3 天）

**目标**: 理解每条数据是如何被处理、转换和存储的。

| 顺序 | 文件 | 重点看什么 |
| --- | --- | --- |
| 5 | [research_harness.py](research_harness.py#L120-L242) | `build_structured_request` — 如何从自然语言提取结构化参数 |
| 6 | [tools.py](tools.py#L1811-L1981) | `arxiv_research_tool` — 完整搜索流程 |
| 7 | [tools.py](tools.py#L1266-L1397) | `_score_candidates` — 多维度评分系统 |
| 8 | [rag_pipeline.py](rag_pipeline.py#L491-L527) | `hybrid_retrieve` — Dense + Sparse 混合检索 |
| 9 | [storage.py](storage.py#L118-L138) | `get_structured_store_url` — SQLite / PostgreSQL 自动切换 |

**检验标准**: 能解释"从用户输入到论文列表返回"的完整数据流。

### 第三阶段：理解高级设计（3–5 天）

**目标**: 理解为什么这样设计，以及工程化思想。

| 顺序 | 文件 | 重点看什么 |
| --- | --- | --- |
| 10 | [agent.py](agent.py#L378-L434) | `memory_router_node` + `memory_writer` — 记忆系统 |
| 11 | [conversation_memory.py](conversation_memory.py#L462-L575) | `search_turn_memories` — 记忆召回评分 |
| 12 | [tools.py](tools.py#L1723-L1788) | `_rewrite_search_filters` — 查询重写策略 |
| 13 | [tools.py](tools.py#L622-L664) | `_bootstrap_search_filters` — LLM 辅助查询扩展 |
| 14 | [rag_pipeline.py](rag_pipeline.py#L172-L223) | `_semantic_chunk_sentences` — 自适应语义分块 |

**检验标准**: 能解释为什么项目选择"规则引擎 + LLM 双层架构"而不是纯 LLM。

### 可以跳过的代码

- [litsearch_eval.py](litsearch_eval.py) — 专项评测脚本，学习价值较低
- [debug.py](debug.py) / [test.py](test.py) — 仅用于连通性验证
- [storage.py](storage.py#L269-L406) — 旧版数据迁移逻辑
- [ui.py](ui.py) 中的 CSS 样式 — 纯展示

---

## 8. 总结

### 最值得学习的 10 个知识点

1. **LangGraph 的状态机式 Agent 设计** — 比 LangChain 的 AgentExecutor 更可控
2. **规则引擎 + LLM 双层输入处理** — 又快又准又能处理模糊表达
3. **多维论文评分系统** — 不仅是向量相似度，还有术语覆盖、焦点短语、时间新鲜度等
4. **渐进式检索 + 自动重写** — 从失败结果中提取线索，迭代改进查询
5. **语义分块 (Semantic Chunking)** — 不是固定长度，而是按语义边界切分
6. **混合检索 (Hybrid Retrieval)** — Dense + Sparse + RRF 融合，各取所长
7. **分层记忆系统** — critical > salient > trace，根据重要性选择存储粒度
8. **多源交叉检索** — arXiv + OpenAlex + CrossRef + Web，互补覆盖
9. **分级降级策略** — 每一步都有 fallback，保证系统永远可用
10. **SSE 流式事件协议** — `status` / `update` / `answer` / `error` / `final` 五类事件清晰分层

### 如果要自己实现类似项目，需要的能力

- **LangGraph 熟练使用** — StateGraph、Node、ConditionalEdge、Checkpointer
- **信息检索基础** — BM25、向量检索、RRF 融合、重排序
- **Prompt Engineering** — 如何约束 LLM 输出结构化 JSON
- **Python 异步编程** — FastAPI + SSE 流式响应
- **数据库设计** — SQLAlchemy、多表关联、索引优化
- **API 集成** — 多数据源并行请求、超时处理、错误重试

### 推荐下一步

1. **跑起来** — 配置 `.env` 中的 API key，启动后端和前端，实际体验
2. **修改一个节点** — 比如在 `synthesizer_node` 中加入自己的回答格式
3. **添加一个新工具** — 比如添加一个"论文引用链分析"工具
4. **阅读 LangGraph 官方文档** — 理解 checkpoint 和 interrupt 机制
5. **研究 arXiv API / Semantic Scholar API** — 了解学术数据生态

---

> **这个项目的精髓在于**：它不是让 LLM "自由发挥"，而是用工程化手段将 LLM 约束在一个可控的流水线里。每一步都有输入校验、输出截断、风险标记和降级策略。这种"不信任 AI 的工程化思维"是构建生产级 AI 应用最重要的品质。
