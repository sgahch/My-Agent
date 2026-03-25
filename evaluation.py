import argparse
import json
import os
import time
from typing import Any

from dotenv import load_dotenv

from research_harness import inspect_research_request

load_dotenv()

DATASET_PATH = "./eval_dataset/standard_research_eval.json"


def load_eval_suite(dataset_path: str = DATASET_PATH) -> list[dict[str, Any]]:
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"未找到评测集: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as file:
        test_suite = json.load(file)

    normalized_cases = []
    for case in test_suite:
        normalized_cases.append(
            {
                "id": case["id"],
                "category": case.get("category", "uncategorized"),
                "prompt": case["prompt"],
                "expected_function": case.get("expected_function", "None"),
                "expected_params": case.get("expected_params", {}),
            }
        )
    return normalized_cases


def run_offline_harness_eval(dataset_path: str = DATASET_PATH) -> None:
    test_suite = load_eval_suite(dataset_path)
    results = []

    print("[offline] 启动离线 harness 评测...")
    print(f"[offline] 开始审计 {len(test_suite)} 条样本\n" + "=" * 70)

    for case in test_suite:
        decision = inspect_research_request(case["prompt"])
        expected_function = case["expected_function"]
        expected_params = case["expected_params"]

        predicted_function = "arxiv_research_tool" if decision.should_call_agent else "None"
        topic_match = _topic_matches(decision.topic, expected_params.get("topic"))
        count_match = decision.count == expected_params.get("count")

        if expected_function == "None":
            score = 100 if predicted_function == "None" else 0
            reason = "PASS 正确拒识" if score == 100 else f"FAIL 错误放行: {decision.topic}/{decision.count}"
        else:
            score = 0
            if predicted_function == expected_function:
                score += 40
            if topic_match:
                score += 30
            if count_match:
                score += 30
            reason = (
                f"function={predicted_function}, topic={decision.topic}, count={decision.count}, "
                f"topic_match={topic_match}, count_match={count_match}"
            )

        print(f"[case {case['id']}] {case['category']}")
        print(f"prompt: {case['prompt']}")
        print(f"score: {score} | {reason}\n")
        results.append({"id": case["id"], "score": score, "latency": decision.latency_seconds})

    _print_summary(results, "离线 Harness 审计报告")


def run_live_agent_eval(dataset_path: str = DATASET_PATH) -> None:
    try:
        from agent import create_research_agent
        from langchain_core.messages import HumanMessage, AIMessage
    except ModuleNotFoundError as exc:
        print(f"[live] 无法启动，缺少依赖: {exc.name}")
        print("[live] 可以先运行: python evaluation.py --mode offline")
        return

    test_suite = load_eval_suite(dataset_path)
    agent = create_research_agent()
    results = []

    print("[live] 启动在线 agent 评测...")
    print(f"[live] 开始挑战 {len(test_suite)} 条样本\n" + "=" * 70)

    for case in test_suite:
        start_time = time.time()
        try:
            config = {"configurable": {"thread_id": f"eval_{case['id']}"}}
            response = agent.invoke(
                {"input": case["prompt"], "messages": [HumanMessage(content=case["prompt"])]},
                config=config
            )
            duration = time.time() - start_time

            last_msg = next(
                (message for message in reversed(response["messages"]) if isinstance(message, AIMessage) and message.tool_calls),
                None,
            )

            score, reason = _score_live_response(last_msg, case)
            print(f"[case {case['id']}] {case['category']}")
            print(f"prompt: {case['prompt']}")
            print(f"latency: {duration:.2f}s | score: {score} | {reason}\n")
            results.append({"id": case["id"], "score": score, "latency": duration})
        except Exception as exc:
            print(f"[case {case['id']}] 崩溃: {exc}\n")
            results.append({"id": case["id"], "score": 0, "latency": 0})

    _print_summary(results, "在线 Agent 审计报告")


def _score_live_response(last_msg: Any, case: dict[str, Any]) -> tuple[int, str]:
    expected_function = case["expected_function"]
    expected_params = case["expected_params"]

    if expected_function == "None":
        if last_msg is None:
            return 100, "PASS 正确拒识"
        return 0, f"FAIL 错误调用工具: {last_msg.tool_calls[0]['name']}"

    if last_msg is None:
        return 0, "FAIL 未触发工具调用"

    tool_name = last_msg.tool_calls[0]["name"]
    actual_args = last_msg.tool_calls[0]["args"]
    topic_match = _topic_matches(actual_args.get("topic"), expected_params.get("topic"))
    count_match = actual_args.get("count") == expected_params.get("count")

    score = 0
    if tool_name == expected_function:
        score += 40
    if topic_match:
        score += 30
    if count_match:
        score += 30
    reason = (
        f"tool={tool_name}, args={actual_args}, "
        f"topic_match={topic_match}, count_match={count_match}"
    )
    return score, reason


def _topic_matches(actual: str | None, expected: str | None) -> bool:
    if actual is None or expected is None:
        return actual == expected

    def normalize(value: str) -> str:
        return "".join(value.lower().split())

    normalized_actual = normalize(actual)
    normalized_expected = normalize(expected)
    return (
        normalized_actual == normalized_expected
        or normalized_actual in normalized_expected
        or normalized_expected in normalized_actual
    )


def _print_summary(results: list[dict[str, float]], title: str) -> None:
    print("=" * 70)
    avg_score = sum(item["score"] for item in results) / len(results)
    avg_latency = sum(item["latency"] for item in results) / len(results)
    pass_rate = len([item for item in results if item["score"] == 100]) / len(results) * 100
    print(f"report: {title}")
    print(f"avg_score: {avg_score:.2f} / 100")
    print(f"avg_latency: {avg_latency:.4f}s")
    print(f"full_pass_rate: {pass_rate:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeepResearch evaluation harness")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--dataset", default=DATASET_PATH)
    args = parser.parse_args()

    if args.mode == "live":
        run_live_agent_eval(args.dataset)
    else:
        run_offline_harness_eval(args.dataset)
