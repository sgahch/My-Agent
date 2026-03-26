import argparse
import json
import os
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DATASET_PATH = "./eval_dataset/standard_research_eval.json"


def load_eval_suite(dataset_path: str = DATASET_PATH) -> list[dict[str, Any]]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"未找到评测集: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    return [
        {
            "id": case["id"],
            "category": case.get("category", "uncategorized"),
            "prompt": case["prompt"],
            "expected_function": case.get("expected_function", "None"),
            "expected_params": case.get("expected_params", {}),
        }
        for case in payload
    ]


def install_stub_tools() -> None:
    import tools

    def fake_arxiv_research_tool(**kwargs) -> str:
        return f"[stub] arxiv {kwargs}"

    def fake_query_research_db(question: str) -> str:
        return f"[stub] local_db question={question}"

    def fake_summarize_paper_tool(paper_title: str) -> str:
        return f"[stub] summarize title={paper_title}"

    tools.arxiv_research_tool.func = fake_arxiv_research_tool
    tools.query_research_db.func = fake_query_research_db
    tools.summarize_paper_tool.func = fake_summarize_paper_tool


def run_live_eval(dataset_path: str = DATASET_PATH, stub_tools: bool = True) -> None:
    if stub_tools:
        install_stub_tools()

    try:
        from agent import create_research_agent
        from langchain_core.messages import AIMessage, HumanMessage
    except ModuleNotFoundError as exc:
        print(f"[live] 无法启动，缺少依赖: {exc.name}")
        return

    test_suite = load_eval_suite(dataset_path)
    agent = create_research_agent()
    results = []
    mode_label = "stubbed-tools" if stub_tools else "real-tools"

    print("[live] DeepResearch evaluation")
    print(f"[live] dataset: {dataset_path}")
    print(f"[live] mode: {mode_label}")
    print(f"[live] cases: {len(test_suite)}")
    print("=" * 70)

    for case in test_suite:
        started_at = time.time()
        try:
            response = agent.invoke(
                {
                    "input": case["prompt"],
                    "thread_id": f"branch_eval_{case['id']}",
                    "messages": [HumanMessage(content=case["prompt"])],
                    "metrics": {},
                },
                config={"configurable": {"thread_id": f"branch_eval_{case['id']}"}},
            )
            latency = time.time() - started_at
            tool_message = next(
                (
                    message
                    for message in reversed(response["messages"])
                    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None)
                ),
                None,
            )
            score, reason = score_response(tool_message, case)
            results.append({"id": case["id"], "score": score, "latency": latency})
            print(f"[case {case['id']}] {case['category']}")
            print(f"prompt: {case['prompt']}")
            print(f"latency: {latency:.2f}s | score: {score} | {reason}\n")
        except Exception as exc:
            latency = time.time() - started_at
            results.append({"id": case["id"], "score": 0, "latency": latency})
            print(f"[case {case['id']}] {case['category']}")
            print(f"prompt: {case['prompt']}")
            print(f"latency: {latency:.2f}s | score: 0 | crash: {type(exc).__name__}: {exc}\n")

    print_summary(results)


def score_response(tool_message: Any, case: dict[str, Any]) -> tuple[int, str]:
    expected_function = case["expected_function"]
    expected_params = case["expected_params"]

    if expected_function == "None":
        if tool_message is None:
            return 100, "PASS 正确拒识"
        actual_name = tool_message.tool_calls[0]["name"]
        return 0, f"FAIL 错误调用工具: {actual_name}"

    if tool_message is None:
        return 0, "FAIL 未触发工具调用"

    actual_name = tool_message.tool_calls[0]["name"]
    actual_args = tool_message.tool_calls[0]["args"]

    score = 40 if actual_name == expected_function else 0
    match_details = []

    if expected_params:
        per_param_weight = 60 / len(expected_params)
        for key, expected_value in expected_params.items():
            actual_value = actual_args.get(key)
            matched = value_matches(actual_value, expected_value)
            if matched:
                score += per_param_weight
                match_details.append(f"{key}=ok")
            else:
                match_details.append(f"{key}={actual_value!r} != {expected_value!r}")
    elif actual_name == expected_function:
        score = 100

    reason = (
        f"tool={actual_name}, args={actual_args}, "
        f"matches=[{', '.join(match_details) or 'no expected params'}]"
    )
    return int(round(score)), reason


def value_matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, str):
        if actual is None:
            return False

        normalized_actual = "".join(str(actual).lower().split())
        normalized_expected = "".join(expected.lower().split())
        return (
            normalized_actual == normalized_expected
            or normalized_actual in normalized_expected
            or normalized_expected in normalized_actual
        )

    if isinstance(expected, int):
        try:
            return int(actual) == expected
        except (TypeError, ValueError):
            return False

    return actual == expected


def print_summary(results: list[dict[str, float]]) -> None:
    if not results:
        print("没有可统计的评测结果。")
        return

    avg_score = sum(item["score"] for item in results) / len(results)
    avg_latency = sum(item["latency"] for item in results) / len(results)
    pass_rate = len([item for item in results if item["score"] == 100]) / len(results) * 100
    print("=" * 70)
    print(f"avg_score: {avg_score:.2f} / 100")
    print(f"avg_latency: {avg_latency:.2f}s")
    print(f"full_pass_rate: {pass_rate:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified live LLM evaluation")
    parser.add_argument("--dataset", default=DATASET_PATH)
    parser.add_argument(
        "--real-tools",
        action="store_true",
        help="run the actual tool chain instead of stubbed tool outputs",
    )
    args = parser.parse_args()
    run_live_eval(args.dataset, stub_tools=not args.real_tools)
