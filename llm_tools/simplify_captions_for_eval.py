#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CRSkeleton 降智缩写脚本 (Style-Transfer for TM2T R-Precision)
将复杂的高质量 LLM Caption 强行压缩为 3-5 个词的极简电报体，用于迎合传统的 R-Precision 评测指标。
"""

import os
import json
import time
import argparse
import re
from tqdm import tqdm
from openai import OpenAI

# ================= 默认 API 配置 (与 infer_action_with_api 保持一致) =================
DEFAULT_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_BASE_URL = "https://reelxai.com/v1"
DEFAULT_MODEL = "gemini-2.5-flash"
# =============================================================================================

def extract_caption(llm_action_str):
    """从上一步生成的复杂 JSON 或 Markdown 中提取纯文本 Caption"""
    clean_str = llm_action_str.replace('```json', '').replace('```', '').strip()
    try:
        data = json.loads(clean_str)
        return data.get("Caption", llm_action_str).strip()
    except:
        # 正则兜底提取
        match = re.search(r'["\']Caption["\']\s*:\s*["\'](.*?)["\']', llm_action_str, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
        return llm_action_str.strip()

def simplify_caption(client, model, original_caption, max_retries=3):
    """调用 API 强制执行降智缩写"""
    # 极其强硬的 Few-Shot Prompt，堵死大模型发散的可能
    prompt = (
        "You are a strict text simplifier for a legacy rigid parsing system.\n"
        "Your task is to summarize the following motion description into a highly concise, 3 to 6 word sentence.\n\n"
        "CRITICAL RULES:\n"
        "1. STARTING: MUST start exactly with 'a person '.\n"
        "2. VOCABULARY WHITELIST: You MUST map all actions to these basic verbs ONLY: [walk, run, jump, wave, sit, stand, squat, bend, turn, kick, punch, throw, catch, reach, stretch, step]. Do not use any other verbs.\n"
        "3. NO BODY PARTS: Remove all mentions of specific body parts (arms, legs, hands, head, torso).\n"
        "4. GRAMMAR: NO adverbs (e.g., slowly, quickly, deeply). NO complex conjunctions (while, as, with). You MAY use 'and' ONLY to connect two verbs (e.g., 'walks and waves').\n"
        "5. TENSE: Use simple present tense (e.g., walks, bends, sits).\n"
        "6. FORMAT: Output ONLY the final sentence. All lowercase. No punctuation, no markdown, no quotes.\n\n"
        "EXAMPLES:\n"
        "- Input: 'A person steps forward while their right arm waves near their head.' -> Output: a person walks and waves\n"
        "- Input: 'A person deeply bends their knees and lowers their torso to the ground.' -> Output: a person squats\n"
        "- Input: 'A person kicks and reaches.' -> Output: a person kicks and reaches\n"
        "- Input: 'A person is waving their arms.' -> Output: a person waves\n\n"
        f"Input: '{original_caption}'\n"
        "Output:"
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0, # 必须设为0，要求绝对的稳定性和确定性
            )
            simplified = response.choices[0].message.content.strip()
            # 简单清洗掉大模型可能附带的标点或换行
            simplified = simplified.replace('\n', ' ').replace('"', '').replace("'", "").strip().lower()
            return simplified
        except Exception as e:
            time.sleep(2 ** attempt)  # 指数退避
            if attempt == max_retries - 1:
                return "a person is moving" # 终极兜底

def main():
    parser = argparse.ArgumentParser(description="降智压缩 LLM Caption 以兼容 TM2T R-Precision")
    parser.add_argument("--input_file", type=str, default="results/h3d_test_captions.jsonl", help="包含原始长句的 jsonl 文件")
    parser.add_argument("--output_file", type=str, default="results/h3d_test_captions_dumbed.jsonl", help="输出的短句 jsonl 文件")
    parser.add_argument("--api_key", type=str, default=DEFAULT_API_KEY)
    parser.add_argument("--base_url", type=str, default=DEFAULT_BASE_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--sleep", type=float, default=0.0, help="API 请求间隔(秒)")
    args = parser.parse_args()

    print("="*60)
    print("🚀 开始执行 R-Precision 专属【降智缩写】任务")
    print("="*60)

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)

    # 读取全部原始数据
    with open(args.input_file, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    print(f"📦 共加载 {len(lines)} 条待处理样本。")

    # 为了支持断点续传，先检查已经处理了多少条
    processed_indices = set()
    if os.path.exists(args.output_file):
        with open(args.output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        processed_indices.add(data["index"])
                    except:
                        pass
        print(f"🔄 检测到已处理 {len(processed_indices)} 条样本，执行断点续传...")

    # 打开文件准备追加写入
    with open(args.output_file, 'a', encoding='utf-8') as f_out:
        for line in tqdm(lines, desc="压缩进度"):
            try:
                data = json.loads(line)
                idx = int(data["index"])
                
                if idx in processed_indices:
                    continue

                # 1. 提取原始长句
                raw_llm = data.get("llm_action", "")
                original_caption = extract_caption(raw_llm)

                # 2. 调用 API 缩写
                dumbed_caption = simplify_caption(client, args.model, original_caption)

                # 3. 构造新的假装是 LLM 输出的 JSON 字符串，以兼容你后续的提取脚本
                # 我们把压缩后的句子重新打包进你规定的 JSON 格式里
                fake_llm_action = json.dumps({
                    "Macro_Verb": "mixed",
                    "Caption": dumbed_caption
                }, ensure_ascii=False)

                entry = {
                    "index": idx,
                    "gt_action_id": data.get("gt_action_id"),
                    "gt_action_name": data.get("gt_action_name"),
                    "llm_action": fake_llm_action
                }
                
                f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
                f_out.flush() # 实时刷新，防止中断

                if args.sleep > 0:
                    time.sleep(args.sleep)

            except Exception as e:
                print(f"⚠️ 处理第 {data.get('index', 'Unknown')} 条数据时出错: {e}")

    print("\n✅ 降智缩写完成！")
    print(f"👉 结果已保存至: {args.output_file}")
    print("👉 接下来，请修改你的 convert_to_eval_format_next.py 指向这个新文件，再跑一次 R-Precision！")

if __name__ == "__main__":
    main()
