import json
import os
import time
from dotenv import load_dotenv
from agent import create_research_agent 
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

def run_hardcore_eval():
    dataset_path = "./eval_dataset/standard_research_eval.json"
    if not os.path.exists(dataset_path):
        print("❌ 错误：未找到考卷文件！")
        return

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_suite = json.load(f)

    print("🛠️  初始化高配版测评支架...")
    agent = create_research_agent()
    results = []
    
    print(f"🔥 开始挑战 {len(test_suite)} 道地狱难度题目...\n" + "="*70)

    for case in test_suite:
        print(f"🆔 [{case['id']}] 类型: {case['category']}")
        print(f"💬 输入: {case['prompt']}")
        
        # --- 开启性能计时 ---
        start_time = time.time()
        
        try:
            config = {"configurable": {"thread_id": f"eval_{case['id']}"}}
            response = agent.invoke(
                {"input": case["prompt"], "messages": [HumanMessage(content=case["prompt"])]},
                config=config
            )
            
            end_time = time.time()
            duration = end_time - start_time
            
            # --- 深度判定引擎 ---
            last_msg = next((m for m in reversed(response["messages"]) if isinstance(m, AIMessage) and m.tool_calls), None)
            
            score = 0
            reason = ""
            
            # 维度 1: 拒识检查 (OOD)
            if case["expected_function"] == "None":
                if not last_msg:
                    score = 100
                    reason = "✅ 正确拒识非工具请求"
                else:
                    score = 0
                    reason = f"❌ 幻觉调用了工具: {last_msg.tool_calls[0]['name']}"
            
            # 维度 2: 结构化对齐
            elif last_msg:
                actual_args = last_msg.tool_calls[0]['args']
                expected_args = case['expected_params']
                
                # 键名与类型全匹配校验
                match_count = 0
                total_target = len(expected_args)
                
                for k, v in expected_args.items():
                    if k in actual_args:
                        # 检查值是否匹配（语义或精确）且类型必须一致
                        if str(actual_args[k]).lower() in str(v).lower() and isinstance(actual_args[k], type(v)):
                            match_count += 1
                
                score = (match_count / total_target) * 100 if total_target > 0 else 0
                reason = f"✅ 参数匹配度: {match_count}/{total_target} | 提取值: {actual_args}"
            else:
                score = 0
                reason = "❌ 未能触发工具调用"

            print(f"⏱️  耗时: {duration:.2f}s | 🎯 得分: {score} | 📝 {reason}")
            results.append({"id": case['id'], "score": score, "time": duration})

        except Exception as e:
            print(f"💥 运行崩溃: {e}")
            results.append({"id": case['id'], "score": 0, "time": 0})

    # --- 输出量化审计报告 ---
    print("\n" + "="*70)
    avg_score = sum(r['score'] for r in results) / len(results)
    avg_time = sum(r['time'] for r in results) / len(results)
    pass_rate = len([r for r in results if r['score'] >= 100]) / len(results) * 100

    print(f"📊 工业级量化审计报告:")
    print(f"📈 平均保真度 (Fidelity): {avg_score:.2f} / 100")
    print(f"⏱️  平均响应时延 (Latency): {avg_time:.2f}s")
    print(f"✅ 完美通过率 (Full Pass Rate): {pass_rate:.1f}%")
    print("="*70)

if __name__ == "__main__":
    run_hardcore_eval()