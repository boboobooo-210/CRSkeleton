import os
import json
import re
import numpy as np
from tqdm import tqdm

import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

# 尝试导入 COCO 官方 CIDEr 计算包
try:
    from pycocoevalcap.cider.cider import Cider
    HAS_CIDER = True
except ImportError:
    print("⚠️ 未检测到 pycocoevalcap，CIDEr 指标将不会被计算。")
    print("👉 请运行: pip install pycocoevalcap")
    HAS_CIDER = False

# 确保 NLTK 分词器已下载
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

def extract_caption_from_llm_response(raw_text):
    """
    鲁棒地从 LLM 的各种输出格式中提取 Caption 纯文本
    """
    if not raw_text:
        return ""
        
    # 尝试解析 Markdown JSON 块
    clean_str = raw_text.replace('```json', '').replace('```', '').strip()
    try:
        parsed_json = json.loads(clean_str)
        # 优先读取 Caption 字段
        if "Caption" in parsed_json:
            return parsed_json["Caption"].strip()
    except json.JSONDecodeError:
        pass
        
    # 如果 JSON 解析失败，或者是直接输出的纯文本，使用正则强行提取 Caption
    match = re.search(r'"Caption"\s*:\s*"([^"]+)"', raw_text)
    if match:
        return match.group(1).strip()
        
    # 最差情况：当做纯文本返回
    return raw_text.strip()

def main():
    jsonl_path = "results/h3d_test_captions.jsonl"
    
    if not os.path.exists(jsonl_path):
        print(f"❌ 找不到结果文件: {jsonl_path}")
        return

    print(f"📄 正在加载评测数据: {jsonl_path}")
    
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
                
    print(f"✅ 成功加载 {len(results)} 条推理记录，开始计算指标...\n")

    # 初始化 NLP 算分器
    smoothie = SmoothingFunction().method4
    rouge_scorer_inst = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    # 存储分数的列表
    bleu_scores = {1: [], 2: [], 3: [], 4: []}
    rouge_l_scores = []
    
    # 为 CIDEr 准备 COCO 格式的数据字典 (dict of lists)
    cider_gts = {}
    cider_res = {}

    for i, res in enumerate(tqdm(results, desc="Processing Metrics")):
        # 1. 提取 Ground Truth (转小写，去标点)
        gt_text = res.get('gt_action_name', "").lower().strip()
        
        # 2. 提取并清洗模型预测的 Caption
        raw_llm = res.get('llm_action', "")
        pred_text = extract_caption_from_llm_response(raw_llm).lower().strip()
        
        if not pred_text:
            pred_text = "empty response"

        # === 准备 BLEU / ROUGE 数据 ===
        reference_tokens = [gt_text.split()]
        candidate_tokens = pred_text.split()
        
        # 计算 BLEU 1-4
        b1 = sentence_bleu(reference_tokens, candidate_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
        b2 = sentence_bleu(reference_tokens, candidate_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
        b3 = sentence_bleu(reference_tokens, candidate_tokens, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
        b4 = sentence_bleu(reference_tokens, candidate_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
        
        bleu_scores[1].append(b1)
        bleu_scores[2].append(b2)
        bleu_scores[3].append(b3)
        bleu_scores[4].append(b4)
        
        # 计算 ROUGE-L
        r_score = rouge_scorer_inst.score(gt_text, pred_text)['rougeL'].fmeasure
        rouge_l_scores.append(r_score)
        
        # === 准备 CIDEr 数据 ===
        img_id = str(i) # 借用 COCO 的 img_id 概念作为样本 ID
        # COCO 格式要求 value 是包含字符串的 list
        cider_gts[img_id] = [gt_text] 
        cider_res[img_id] = [pred_text]

    # === 计算整体平均分 ===
    print("\n" + "="*40)
    print("🏆 HumanML3D Text Generation Metrics 🏆")
    print("="*40)
    
    print(f"BLEU@1 : {np.mean(bleu_scores[1]) * 100:.2f}")
    print(f"BLEU@2 : {np.mean(bleu_scores[2]) * 100:.2f}")
    print(f"BLEU@3 : {np.mean(bleu_scores[3]) * 100:.2f}")
    print(f"BLEU@4 : {np.mean(bleu_scores[4]) * 100:.2f}")
    print(f"ROUGE-L: {np.mean(rouge_l_scores) * 100:.2f}")

    if HAS_CIDER:
        print("\n⏳ 正在计算 CIDEr 分数 (TF-IDF 加权矩阵)...")
        cider_scorer = Cider()
        cider_score, cider_scores_array = cider_scorer.compute_score(cider_gts, cider_res)
        # CIDEr 分数通常在 0 ~ 10 之间，不需要乘以 100
        print(f"CIDEr  : {cider_score:.4f}")
    
    print("="*40)
    
    # 💡 提示性输出：找出 CIDEr 得分最高/最低的样本（非常有学术价值）
    if HAS_CIDER and len(results) > 0:
        top_idx = np.argmax(cider_scores_array)
        worst_idx = np.argmin(cider_scores_array)
        print("\n[Case Study] 🌟 表现最好的样本:")
        print(f"GT:   {cider_gts[str(top_idx)][0]}")
        print(f"Pred: {cider_res[str(top_idx)][0]}")
        
        print("\n[Case Study] 💔 表现最差的样本:")
        print(f"GT:   {cider_gts[str(worst_idx)][0]}")
        print(f"Pred: {cider_res[str(worst_idx)][0]}")

if __name__ == "__main__":
    main()