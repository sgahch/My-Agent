import os
import json
from huggingface_hub import hf_hub_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

def extract_safe_prompt(raw_data):
    """终极防弹提取器：专门对付各种畸形的脏数据"""
    if isinstance(raw_data, str):
        return raw_data
    if isinstance(raw_data, list):
        if len(raw_data) == 0:
            return "" # 遇到空列表，直接返回空字符串
        
        # 应对 ["我要搜论文"]
        if isinstance(raw_data[0], str):
            return raw_data[0]
            
        # 应对 [["user", "我要搜论文"]]
        if isinstance(raw_data[0], list) and len(raw_data[0]) > 1:
            return str(raw_data[0][1])
            
        # 应对 [{"role": "user", "content": "我要搜论文"}]
        if isinstance(raw_data[0], dict) and "content" in raw_data[0]:
            return str(raw_data[0]["content"])
            
    # 如果全都不按套路出牌，直接底层强转，保证程序不死
    return str(raw_data)

def fetch_bfcl_standard_set():
    repo_id = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
    filename = "BFCL_v3_simple.json"
    target_dir = "./eval_dataset"
    os.makedirs(target_dir, exist_ok=True)

    print(f"[fetch] 正在定位官方仓库文件: {repo_id}/{filename}...")
    try:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset"
        )
        
        gold_set = []
        keywords = ["search", "find", "research", "paper", "article", "arxiv"]
        
        with open(local_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                raw_question = item.get("question", "")
                
                # 核心修复：通过防弹拦截器洗数据
                clean_prompt = extract_safe_prompt(raw_question)
                
                if any(kw in clean_prompt.lower() for kw in keywords):
                    gold_set.append({
                        "id": f"BFCL-V3-{len(gold_set)+1}",
                        "category": "bfcl_v3_sample",
                        "prompt": clean_prompt,
                        "expected_function": "arxiv_research_tool", 
                        "expected_params": item.get("expected_params", {}),
                        "expected_schema": item.get("function", {})
                    })
                if len(gold_set) >= 15: break 

        output_file = f"{target_dir}/standard_research_eval.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(gold_set, f, ensure_ascii=False, indent=2)
            
        print(f"[fetch] 成功生成标准化考卷: {output_file}")
    except Exception as e:
        print(f"[fetch] 获取失败: {e}")

if __name__ == "__main__":
    fetch_bfcl_standard_set()
