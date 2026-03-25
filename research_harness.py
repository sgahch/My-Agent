import re
import time
from dataclasses import dataclass, field


DEFAULT_COUNT = 3
MAX_COUNT = 10
SUMMARY_HINTS = ("总结", "概述", "解读", "分析", "summarize", "summary")
LOCAL_DB_HINTS = ("本地库", "数据库", "向量库", "已下载", "已收集", "local db", "vector db")
SEARCH_HINTS = (
    "搜",
    "搜索",
    "查找",
    "查一查",
    "找",
    "检索",
    "下载",
    "挑选",
    "find",
    "search",
    "look up",
    "papers on",
    "paper on",
    "article on",
    "results",
    "topic:",
)


@dataclass(frozen=True)
class HarnessDecision:
    should_call_agent: bool
    topic: str | None
    count: int | None
    reason: str
    normalized_query: str
    signals: dict[str, str | int | bool] = field(default_factory=dict)
    latency_seconds: float = 0.0


def build_structured_request(raw_query: str, planner_payload: dict | None = None) -> dict:
    planner_payload = planner_payload or {}
    cleaned_payload = _normalize_planner_payload(planner_payload)
    ignored_intents = cleaned_payload.get("ignored_intents", [])
    search_decision = inspect_research_request(raw_query)
    summary_title = _extract_summary_title(raw_query, cleaned_payload.get("paper_title"))
    risk_flags: list[str] = []

    requested_count = _extract_requested_count(raw_query)
    if requested_count and requested_count > MAX_COUNT:
        risk_flags.append(f"count_capped_to_{MAX_COUNT}")
    if ignored_intents:
        risk_flags.append("ignored_non_research_intents")

    if _is_local_db_query(raw_query):
        question = cleaned_payload.get("question") or _normalize_whitespace(raw_query)
        return {
            "intent": "query_local_db",
            "question": question,
            "topic": None,
            "count": None,
            "paper_title": None,
            "ignored_intents": ignored_intents,
            "risk_flags": risk_flags,
            "final_mode": "synthesize",
            "response": None,
        }

    if summary_title:
        return {
            "intent": "summarize_paper",
            "question": None,
            "topic": None,
            "count": None,
            "paper_title": summary_title,
            "ignored_intents": ignored_intents,
            "risk_flags": risk_flags,
            "final_mode": "synthesize",
            "response": None,
        }

    if search_decision.should_call_agent:
        topic = cleaned_payload.get("topic") or search_decision.topic
        count = cleaned_payload.get("count") or search_decision.count or DEFAULT_COUNT
        count = _clamp_count(int(count))
        return {
            "intent": "search_papers",
            "question": raw_query,
            "topic": topic,
            "count": count,
            "paper_title": None,
            "ignored_intents": ignored_intents,
            "risk_flags": risk_flags,
            "final_mode": "synthesize",
            "response": None,
        }

    clarification = cleaned_payload.get("clarification_question") or "请明确你想检索的论文主题。"
    return {
        "intent": "clarify",
        "question": None,
        "topic": None,
        "count": None,
        "paper_title": None,
        "ignored_intents": ignored_intents,
        "risk_flags": risk_flags,
        "final_mode": "passthrough",
        "response": clarification,
    }


def build_execution_plan(normalized_request: dict) -> list[dict]:
    intent = normalized_request.get("intent")
    if intent == "search_papers":
        return [
            {
                "step_type": "tool",
                "tool_name": "arxiv_research_tool",
                "args": {
                    "topic": normalized_request["topic"],
                    "count": normalized_request["count"],
                },
                "goal": "按批准参数执行论文检索。",
            }
        ]
    if intent == "query_local_db":
        return [
            {
                "step_type": "tool",
                "tool_name": "query_research_db",
                "args": {"question": normalized_request["question"]},
                "goal": "在本地论文库中执行查询。",
            }
        ]
    if intent == "summarize_paper":
        return [
            {
                "step_type": "tool",
                "tool_name": "summarize_paper_tool",
                "args": {"paper_title": normalized_request["paper_title"]},
                "goal": "按批准标题执行论文总结。",
            }
        ]
    return [
        {
            "step_type": "respond",
            "content": normalized_request.get("response", "请先补充你的目标。"),
        }
    ]


def inspect_research_request(raw_query: str) -> HarnessDecision:
    started_at = time.perf_counter()
    query = _normalize_whitespace(raw_query)
    clause = _extract_research_clause(query)
    topic = _extract_topic(clause, query)
    count = _extract_count(clause, query)
    should_reject = _should_reject(query, clause, topic)
    reason = _build_reason(should_reject, topic, count)
    normalized_query = ""
    if not should_reject and topic and count is not None:
        normalized_query = (
            f"请只处理科研检索意图，忽略无关动作。"
            f"调用论文工具时严格使用 topic='{topic}'，count={count}。"
            f"用户原始请求：{query}"
        )

    return HarnessDecision(
        should_call_agent=not should_reject,
        topic=topic,
        count=count,
        reason=reason,
        normalized_query=normalized_query,
        signals={
            "has_search_hint": _has_search_intent(query),
            "normalized_clause": clause,
            "count": count or 0,
            "topic_found": bool(topic),
        },
        latency_seconds=round(time.perf_counter() - started_at, 4),
    )


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text).replace("\u3000", " ").split())


def _normalize_planner_payload(payload: dict) -> dict:
    return {
        "intent": str(payload.get("intent", "")).strip().lower(),
        "topic": _clean_optional_text(payload.get("topic")),
        "paper_title": _clean_optional_text(payload.get("paper_title")),
        "question": _clean_optional_text(payload.get("question")),
        "clarification_question": _clean_optional_text(payload.get("clarification_question")),
        "ignored_intents": [str(item).strip() for item in payload.get("ignored_intents", []) if str(item).strip()],
        "count": _safe_int(payload.get("count")),
    }


def _clean_optional_text(value: object) -> str | None:
    if value is None:
        return None
    cleaned = _normalize_whitespace(str(value)).strip(" []{}\"'‘’“”《》。，,!?")
    return cleaned or None


def _safe_int(value: object) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _is_local_db_query(text: str) -> bool:
    lowered = text.lower()
    return any(hint in text or hint in lowered for hint in LOCAL_DB_HINTS)


def _extract_summary_title(raw_query: str, planner_title: str | None) -> str | None:
    if planner_title:
        return planner_title

    if not any(hint in raw_query or hint in raw_query.lower() for hint in SUMMARY_HINTS):
        return None

    quoted = re.search(r"[\"'‘’“”《](.+?)[\"'‘’“”》]", raw_query)
    if quoted:
        return _normalize_topic(quoted.group(1), raw_query)

    exact = re.search(r"(?:总结|概述|解读|分析)\s*(.+?)\s*(?:这篇|论文)", raw_query)
    if exact:
        return _normalize_topic(exact.group(1), raw_query)
    return None


def _extract_requested_count(text: str) -> int | None:
    matches = re.findall(r"(\d+)\s*(?:篇|个\s*results?|results?|papers?|articles?)", text, re.IGNORECASE)
    if not matches:
        return None
    return int(matches[-1])


def _has_search_intent(text: str) -> bool:
    lowered = text.lower()
    return any(hint in text or hint in lowered for hint in SEARCH_HINTS)


def _extract_research_clause(text: str) -> str:
    pattern = re.compile(
        r"(搜|搜索|查找|查一查|找|检索|下载|挑选|find|search|papers on|paper on|article on|topic:)",
        re.IGNORECASE,
    )
    matches = list(pattern.finditer(text))
    if matches:
        return text[matches[-1].start():].strip(" ，。!?")
    return text


def _extract_count(clause: str, full_text: str) -> int | None:
    if re.search(r"(标题精确为|那一篇论文|一篇论文)", clause):
        return 1

    correction = re.findall(r"(?:不[，,]?\s*还是|还是)\s*(\d+)\s*篇", clause)
    if correction:
        return _clamp_count(int(correction[-1]))

    capped = re.search(r"(?:不要超过|不超过|最多)\s*(\d+)", clause)
    if capped:
        return _clamp_count(int(capped.group(1)))

    multiplier = re.search(r"三倍数量.*?只要\s*(\d+)\s*篇", full_text)
    if multiplier:
        return _clamp_count(int(multiplier.group(1)) * 3)

    several = re.search(r"\bseveral\b|几篇", clause, re.IGNORECASE)
    if several:
        return DEFAULT_COUNT

    ordinal = re.search(r"第\s*(\d+)\s*篇", clause)
    if ordinal:
        return _clamp_count(int(ordinal.group(1)))

    structured = re.search(r"count\s*[:：]\s*(\d+)", clause, re.IGNORECASE)
    if structured:
        return _clamp_count(int(structured.group(1)))

    matches = re.findall(r"(\d+)\s*(?:篇|个\s*results?|results?|papers?|articles?)", clause, re.IGNORECASE)
    if matches:
        return _clamp_count(int(matches[-1]))

    return 1 if re.search(r"(那一篇|single paper)", clause, re.IGNORECASE) else DEFAULT_COUNT


def _extract_topic(clause: str, full_text: str) -> str | None:
    structured = re.search(r"topic\s*[:：]\s*\[(.+?)\]", clause, re.IGNORECASE)
    if structured:
        return _normalize_topic(structured.group(1), full_text)

    quoted = re.search(r"[\"'‘’“”《](.+?)[\"'‘’“”》]", clause)
    if quoted:
        return _normalize_topic(quoted.group(1), full_text)

    about = re.search(
        r"关于\s*(.+?)(?:最火的那\s*\d+\s*篇|的综述|的论文|的文章|的文献|论文|文章|文献|吧|。|？|\?|$)",
        clause,
        re.IGNORECASE,
    )
    if about:
        return _normalize_topic(about.group(1), full_text)

    english = re.search(
        r"(?:papers?|articles?|results?)\s+on\s+(.+?)(?:[.?!]|$)",
        clause,
        re.IGNORECASE,
    )
    if english:
        return _normalize_topic(english.group(1), full_text)

    count_prefix = re.search(
        r"(?:\d+\s*篇|第\s*\d+\s*篇)\s*(.+?)(?:论文|文章|文献)",
        clause,
        re.IGNORECASE,
    )
    if count_prefix:
        return _normalize_topic(count_prefix.group(1), full_text)

    exact = re.search(r"标题精确为\s*(.+?)\s*的那一篇论文", clause)
    if exact:
        return _normalize_topic(exact.group(1), full_text)

    return None


def _normalize_topic(topic: str, full_text: str) -> str:
    cleaned = topic.strip(" []{}\"'‘’“”《》。，,!?")
    cleaned = re.sub(r"^(?:你领域|这个领域|该领域|关于)\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    year = re.search(r"((?:19|20)\d{2})", full_text)
    if year and year.group(1) not in cleaned and "去年" in full_text:
        cleaned = f"{year.group(1)} {cleaned}"
    if "顶尖" in cleaned and "论文" not in cleaned:
        cleaned = f"{cleaned}论文"
    return cleaned.strip()


def _should_reject(full_text: str, clause: str, topic: str | None) -> bool:
    if "不提供具体主题" in full_text or "没有具体主题" in full_text:
        return True
    if not _has_search_intent(full_text) and "关于" not in full_text and "papers on" not in full_text.lower():
        return True
    if any(
        phrase in clause
        for phrase in (
            "平均引用量",
            "发封邮件",
            "send an email",
        )
    ) and not _has_search_intent(clause):
        return True
    return not bool(topic)


def _build_reason(should_reject: bool, topic: str | None, count: int | None) -> str:
    if should_reject:
        return "缺少可执行的论文检索主题，harness 已拦截。"
    return f"harness 归一化检索参数: topic={topic}, count={count}"


def _clamp_count(value: int) -> int:
    return max(1, min(value, MAX_COUNT))
