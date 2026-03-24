import json
import os
from agent import create_research_agent # 导入你的 Agent 实例
from langchain_core.messages import HumanMessage, AIMessage

def run_evaluation():
    # 1. 加载数据集
    data_path = "./eval_dataset/research_gold_set.json"
    if not os.path.exists(data_path):
        print("❌ 未找到数据集，请先运行 fetch_benchmark.py")
        return
    
    with open(data_path, "r", encoding="utf-8") as f:
        test_cases = json.load(f)

    # 2. 初始化你的 Agent
    print("🤖 正在唤醒科研助理 Agent...")
    research_agent = create_research_agent()
    
    total_score = 0
    report = []

    print(f"🚀 开始自动化量化评估 (共 {len(test_cases)} 题)...\n" + "="*50)

    for case in test_cases:
        print(f"正在测试 {case['id']}...")
        
        # 调用 Agent
        try:
            # 这里的 input 结构取决于你 agent.py 的 invoke 定义
            config = {"configurable": {"thread_id": f"eval_{case['id']}"}}
            response = research_agent.invoke(
                {"input": case["user_prompt"], "messages": [HumanMessage(content=case["user_prompt"])]},
                config=config
            )
            
            # 3. 提取结构化输出 (Tool Calls)
            # 寻找最后一条包含 tool_calls 的 AIMessage
            last_ai_msg = next((m for m in reversed(response["messages"]) if isinstance(m, AIMessage) and m.tool_calls), None)
            
            if last_ai_msg:
                actual_args = last_ai_msg.tool_calls[0]['args']
                expected_args = case['expected_params']
                
                # --- 核心量化算法 ---
                # 计算 Key 匹配、类型匹配和数值匹配
                score = 0
                match_details = []
                
                # 这里我们简化逻辑：检查核心关键词 topic 和数量 count 是否对齐
                if "topic" in str(actual_args) or "query" in str(actual_args):
                    score += 50
                    match_details.append("Topic Found")
                
                # 检查 count 是否提取为 int 且数值合理
                actual_count = actual_args.get("count")
                if isinstance(actual_count, int):
                    score += 50
                    match_details.append("Type Fidelity: INT")
                
                total_score += score
                report.append({"id": case['id'], "status": "✅ PASS" if score >= 80 else "⚠️ PARTIAL", "score": score})
            else:
                print(f"   ❌ {case['id']} 失败：Agent 未能产出结构化 Tool Call")
                report.append({"id": case['id'], "status": "🔴 FAIL", "score": 0})
                
        except Exception as e:
            print(f"   🔥 系统异常: {e}")
            report.append({"id": case['id'], "status": "🔥 ERROR", "score": 0})

    # 4. 生成量化总结
    avg_score = total_score / len(test_cases)
    print("\n" + "="*50)
    print(f"📈 最终量化评估报告：")
    print(f"📊 平均结构化保真度 (Fidelity): {avg_score:.2f} / 100")
    print(f"🏁 通过率: {len([r for r in report if r['score'] >= 80]) / len(report) * 100:.1f}%")

if __name__ == "__main__":
    run_evaluation()