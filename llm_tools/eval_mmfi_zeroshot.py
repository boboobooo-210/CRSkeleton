import json
import argparse
import sys
import os
import re

# ================= 新增：NLP 评测库 =================
try:
    import nltk
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    from nltk.translate.meteor_score import meteor_score
    from rouge_score import rouge_scorer
    
    # METEOR 需要下载 wordnet 语料库
    nltk.download('wordnet', quiet=True)
    nltk.download('punkt', quiet=True)
    NLP_METRICS_AVAILABLE = True
except ImportError:
    print("⚠️ 警告: 未安装 nltk 或 rouge-score。NLP 指标(METEOR/BLEU)将不会被计算。")
    print("👉 请运行: pip install nltk rouge-score")
    NLP_METRICS_AVAILABLE = False
# ====================================================

UNSEEN_LABELS = [3, 10, 15, 16, 20] 

UNSEEN_NAMES = {
    3: "Z01 (Twist left)",
    10: "Z02 (Both limb ext)",
    15: "Z03 (Right side lunge)",
    16: "Z04 (Waving left hand)",
    20: "Z05 (Right throwing)"
}

# ================= 新增：未见动作的 Ground Truth 文本 =================
# 这些是 MM-Fi 数据集标准的动作文本描述，用于和 LLM 生成的 Reasoning 算 METEOR/BLEU
UNSEEN_GT_CAPTIONS = {
    3: "A person is twisting their torso and upper body to the left side.",
    10: "A person is simultaneously extending both their upper and lower limbs.",
    15: "A person is stepping to the right side into a lateral lunge.",
    16: "A person is waving their left hand back and forth in the air.",
    20: "A person is performing a throwing motion towards the right side with their arm."
}
# =======================================================================

TENT_BASELINES = {
    "cross_subject_split": 43.10,
    "cross_scene_split": 40.50, 
    "random_split": 55.40
}

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MM-Fi Zero-Shot Performance (Classification + Captioning)")
    parser.add_argument('--results_file', type=str, required=True, 
                        help='Path to the JSONL results file')
    parser.add_argument('--split_type', type=str, default='cross_subject_split', 
                        choices=['cross_subject_split', 'cross_scene_split', 'random_split', 'unknown'])
    return parser.parse_args()

# def extract_prediction_and_reasoning(llm_action_str):
#     """从 LLM 输出的字符串中提取预测 ID 和 Reasoning 文本"""
#     pred_id = -1
#     reasoning_text = ""
#     try:
#         clean_json_str = llm_action_str.replace('```json', '').replace('```', '').strip()
#         parsed_json = json.loads(clean_json_str)
#         pred_id = int(parsed_json.get("Top_1_ID", -1))
#         # 提取 Reasoning 作为生成的 Caption
#         reasoning_text = parsed_json.get("Reasoning", "").lower().strip()
#     except Exception:
#         pass
#     return pred_id, reasoning_text

def extract_prediction_and_reasoning(llm_action_str):
    pred_id = -1
    caption_text = ""
    try:
        clean_json_str = llm_action_str.replace('```json', '').replace('```', '').strip()
        parsed_json = json.loads(clean_json_str)
        pred_id = int(parsed_json.get("Top_1_ID", -1))
        
        # ⚠️ 致命修复：必须优先读取 Action_Caption！
        caption_text = parsed_json.get("Action_Caption", "")
        # 如果找不到，才退回到 Reasoning
        if not caption_text:
            caption_text = parsed_json.get("Reasoning", "")
            
        caption_text = caption_text.lower().strip()
    except Exception:
        pass
    return pred_id, caption_text

def main():
    args = parse_args()
    
    if not os.path.exists(args.results_file):
        print(f"❌ 找不到文件: {args.results_file}")
        sys.exit(1)

    zero_shot_samples = []
    with open(args.results_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                data = json.loads(line)
                gt_id = data.get("gt_action_id")
                # 兼容旧版本格式
                if gt_id is None: gt_id = data.get("gt_id")
                
                if gt_id in UNSEEN_LABELS:
                    zero_shot_samples.append(data)
            except Exception as e:
                pass

    print(f"✅ 成功加载 {len(zero_shot_samples)} 个 Zero-Shot 测试样本！")
    if len(zero_shot_samples) == 0:
        print("❌ 未找到未见类别样本！")
        return

    # ================= 1. 计算 Top-1 准确率 (分类任务) =================
    correct_top1 = 0
    total = len(zero_shot_samples)
    class_correct = {label: 0 for label in UNSEEN_LABELS}
    class_total = {label: 0 for label in UNSEEN_LABELS}
    
    # 用于计算 NLP 指标的列表
    nlp_predictions = []
    nlp_references = []
    
    for sample in zero_shot_samples:
        gt_id = sample.get("gt_action_id", sample.get("gt_id"))
        llm_action = sample.get("llm_action", "")
        
        # 提取 ID 和 文本
        pred_id, pred_text = extract_prediction_and_reasoning(llm_action)
        
        class_total[gt_id] += 1
        if pred_id == gt_id:
            correct_top1 += 1
            class_correct[gt_id] += 1
            
        # 收集 NLP 文本
        gt_text = UNSEEN_GT_CAPTIONS.get(gt_id, "").lower()
        if gt_text and pred_text:
            nlp_references.append(gt_text)
            nlp_predictions.append(pred_text)
            
    top1_accuracy = (correct_top1 / total) * 100
    baseline_acc = TENT_BASELINES.get(args.split_type, 0.0)
    
    print(f"\n==============================================")
    print(f"🏆 MM-Fi 零样本分类 (Zero-Shot Classification) Top-1 Acc: {top1_accuracy:.2f}%")
    if baseline_acc > 0:
        print(f"🎯 对标基线 (TENT - {args.split_type}): {baseline_acc}%")
        diff = top1_accuracy - baseline_acc
        print(f"📈 与 Baseline 差距: {'+' if diff>0 else ''}{diff:.2f}%")
    print(f"----------------------------------------------")
    print(f"📊 纯净 ID 直出分动作评测报告 (Direct Accuracy):")
    for label in UNSEEN_LABELS:
        tot = class_total[label]
        cor = class_correct[label]
        acc = (cor / tot * 100) if tot > 0 else 0
        print(f"  - {UNSEEN_NAMES[label]:<25}: {acc:6.2f}%  (命中: {cor}/{tot})")

    # ================= 2. 计算 Action Caption 指标 (生成任务) =================
    if NLP_METRICS_AVAILABLE and nlp_predictions:
        print(f"==============================================")
        print(f"📝 零样本动作描述 (Zero-Shot Action Captioning) 评测:")
        
        smoothie = SmoothingFunction().method4
        scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
        
        bleu1_scores, bleu4_scores, rouge_scores, meteor_scores = [], [], [], []
        
        for ref_text, pred_text in zip(nlp_references, nlp_predictions):
            ref_tokens = nltk.word_tokenize(ref_text)
            pred_tokens = nltk.word_tokenize(pred_text)
            
            # BLEU
            b1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
            b4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
            bleu1_scores.append(b1)
            bleu4_scores.append(b4)
            
            # ROUGE-L
            r_score = scorer.score(ref_text, pred_text)['rougeL'].fmeasure
            rouge_scores.append(r_score)
            
            # METEOR (HoloLLM 核心指标)
            m_score = meteor_score([ref_tokens], pred_tokens)
            meteor_scores.append(m_score)
            
        print(f"  - METEOR Score  : {sum(meteor_scores)/len(meteor_scores) * 100:.2f}% (HoloLLM 对标指标)")
        print(f"  - BLEU@1 Score  : {sum(bleu1_scores)/len(bleu1_scores) * 100:.2f}%")
        print(f"  - BLEU@4 Score  : {sum(bleu4_scores)/len(bleu4_scores) * 100:.2f}%")
        print(f"  - ROUGE-L Score : {sum(rouge_scores)/len(rouge_scores) * 100:.2f}%")
        print(f"==============================================")

if __name__ == "__main__":
    main()

# import json
# import argparse
# import sys
# import os
# import re

# # ================= 新增：NLP 评测库 =================
# try:
#     import nltk
#     from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
#     from nltk.translate.meteor_score import meteor_score
#     from rouge_score import rouge_scorer
    
#     # 将下面两行注释掉：
#     # nltk.download('wordnet', quiet=True)
#     # nltk.download('punkt', quiet=True)
#     NLP_METRICS_AVAILABLE = True
# # except ImportError:
# # try:
# #     import nltk
# #     from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
# #     from nltk.translate.meteor_score import meteor_score
# #     from rouge_score import rouge_scorer
    
# #     nltk.download('wordnet', quiet=True)
# #     nltk.download('punkt', quiet=True)
# #     NLP_METRICS_AVAILABLE = True

    
# except ImportError:
#     print("⚠️ 警告: 未安装 nltk 或 rouge-score。NLP 指标(METEOR/BLEU)将不会被计算。")
#     NLP_METRICS_AVAILABLE = False
# # ====================================================

# UNSEEN_LABELS = [3, 10, 15, 16, 20] 

# UNSEEN_NAMES = {
#     3: "Z01 (Twist left)",
#     10: "Z02 (Both limb ext)",
#     15: "Z03 (Right side lunge)",
#     16: "Z04 (Waving left hand)",
#     20: "Z05 (Right throwing)"
# }

# UNSEEN_GT_CAPTIONS = {
#     3: "A person is twisting their torso and upper body to the left side.",
#     10: "A person is simultaneously extending both their upper and lower limbs.",
#     15: "A person is stepping to the right side into a lateral lunge.",
#     16: "A person is waving their left hand back and forth in the air.",
#     20: "A person is performing a throwing motion towards the right side with their arm."
# }

# TENT_BASELINES = {
#     "cross_subject_split": 43.10,
#     "cross_scene_split": 40.50, 
#     "random_split": 55.40
# }

# # ================= 新增：五部位先验规则典 (Class-Level Priors) =================
# # 定义每个动作必须出现的部位活跃特征（小写关键词匹配）
# CLASS_KINEMATIC_PRIORS = {
#     3:  {"Torso": ["twist", "rotat", "asynchron"], "Left_Arm": ["adduct", "inward", "chest", "flex"]}, 
#     10: {"Left_Arm": ["extend", "rais", "reach", "elevat", "abduct", "forward", "up", "outward"],
#          "Right_Arm": ["extend", "rais", "reach", "elevat", "abduct", "forward", "up", "outward"]},
#     15: {"Right_Leg": ["flex", "step", "lunge", "abduct", "bend"]}, 
#     16: {"Left_Arm": ["wav", "elevat", "rais", "up", "flex", "abduct"]}, 
#     20: {"Right_Arm": ["reach", "flex", "strik", "throw", "forward", "elevat", "abduct"]} 
# }
# # =======================================================================

# def parse_args():
#     parser = argparse.ArgumentParser(description="Evaluate MM-Fi Zero-Shot Performance")
#     parser.add_argument('--results_file', type=str, required=True, help='Path to JSONL results')
#     parser.add_argument('--split_type', type=str, default='cross_subject_split', choices=['cross_subject_split', 'cross_scene_split', 'random_split', 'unknown'])
#     return parser.parse_args()

# def extract_prediction_and_reasoning(llm_action_str):
#     pred_id = -1
#     caption_text = ""
#     five_part_state = {}
    
#     try:
#         clean_json_str = llm_action_str.replace('```json', '').replace('```', '').strip()
#         parsed_json = json.loads(clean_json_str)
#         pred_id = int(parsed_json.get("Top_1_ID", -1))
        
#         caption_text = parsed_json.get("Action_Caption", "")
#         if not caption_text:
#             caption_text = parsed_json.get("Reasoning", "")
#         caption_text = caption_text.lower().strip()
        
#         # ⚠️ 新增：提取五部位状态字典
#         five_part_state = parsed_json.get("Five_Part_Kinematic_State", {})
        
#     except Exception:
#         pass
#     return pred_id, caption_text, five_part_state

# def evaluate_kinematic_fidelity(gt_id, five_part_state):
#     """评估五部位状态是否符合先验知识"""
#     if gt_id not in CLASS_KINEMATIC_PRIORS or not five_part_state:
#         return False, False, False # Arm_Correct, Leg_Correct, Overall_Correct
        
#     priors = CLASS_KINEMATIC_PRIORS[gt_id]
    
#     arm_correct = True
#     leg_correct = True
#     overall_correct = True
    
#     for part, keywords in priors.items():
#         # 获取模型对该部位的描述，转小写
#         part_desc = five_part_state.get(part, "").lower()
        
#         # 检查是否命中至少一个特征关键词
#         match_found = any(kw in part_desc for kw in keywords)
        
#         if not match_found:
#             overall_correct = False
#             if "Arm" in part: arm_correct = False
#             if "Leg" in part: leg_correct = False

#     # 对于不需要特定验证的部位（比如类别15主要看右腿），默认认为是正确的
#     if gt_id in [15]: arm_correct = True
#     if gt_id in [10, 16, 20]: leg_correct = True
#     if gt_id == 3: leg_correct = True # Twist主要看躯干和手臂
            
#     return arm_correct, leg_correct, overall_correct

# def main():
#     args = parse_args()
#     if not os.path.exists(args.results_file):
#         print(f"❌ 找不到文件: {args.results_file}")
#         sys.exit(1)

#     zero_shot_samples = []
#     with open(args.results_file, 'r', encoding='utf-8') as f:
#         for line in f:
#             if not line.strip(): continue
#             try:
#                 data = json.loads(line)
#                 gt_id = data.get("gt_action_id", data.get("gt_id"))
#                 if gt_id in UNSEEN_LABELS:
#                     zero_shot_samples.append(data)
#             except Exception:
#                 pass

#     print(f"✅ 成功加载 {len(zero_shot_samples)} 个 Zero-Shot 测试样本！")
#     if len(zero_shot_samples) == 0: return

#     correct_top1 = 0
#     total = len(zero_shot_samples)
    
#     # KDF 统计变量
#     kdf_total = 0
#     arm_hits, leg_hits, overall_kdf_hits = 0, 0, 0

#     nlp_predictions = []
#     nlp_references = []
    
#     for sample in zero_shot_samples:
#         gt_id = sample.get("gt_action_id", sample.get("gt_id"))
#         pred_id, pred_text, five_part_state = extract_prediction_and_reasoning(sample.get("llm_action", ""))
        
#         if pred_id == gt_id:
#             correct_top1 += 1
            
#         # ================= KDF 细粒度部位评估 =================
#         # if five_part_state:
#         #     arm_corr, leg_corr, overall_corr = evaluate_kinematic_fidelity(gt_id, five_part_state)
#         #     kdf_total += 1
#         #     if arm_corr: arm_hits += 1
#         #     if leg_corr: leg_hits += 1
#         #     if overall_corr: overall_kdf_hits += 1

#         # ================= KDF 细粒度部位评估 (严谨的科学统计) =================
#         # 无论模型是否输出了五部位状态，只要它参与了测试，分母必须 +1
#         kdf_total += 1 
        
#         if five_part_state:
#             # 如果有状态 (如 5p 模型)，则进入严格的物理特征校验
#             arm_corr, leg_corr, overall_corr = evaluate_kinematic_fidelity(gt_id, five_part_state)
#             if arm_corr: arm_hits += 1
#             if leg_corr: leg_hits += 1
#             if overall_corr: overall_kdf_hits += 1
#         else:
#             # 如果没有状态 (如 1p 消融模型)，分子全部 +0 (自动视为解耦失败)
#             pass
#         # ====================================================
#         # ====================================================
            
#         gt_text = UNSEEN_GT_CAPTIONS.get(gt_id, "").lower()
#         if gt_text and pred_text:
#             nlp_references.append(gt_text)
#             nlp_predictions.append(pred_text)

#     top1_accuracy = (correct_top1 / total) * 100
    
#     print(f"\n==============================================")
#     print(f"🏆 零样本分类 (Zero-Shot Classification) Top-1 Acc: {top1_accuracy:.2f}%")
#     print(f"==============================================")
    
#     # 输出 KDF 细粒度部位保真度报告
#     if kdf_total > 0:
#         print(f"🦾 细粒度部位解耦保真度 (Kinematic Decoupling Fidelity, KDF):")
#         print(f"  - 上肢动作保真度 (P_arm) : {(arm_hits/kdf_total)*100:.2f}%")
#         print(f"  - 下肢动作保真度 (P_leg) : {(leg_hits/kdf_total)*100:.2f}%")
#         print(f"  - 全局五部位解耦率 (KDF) : {(overall_kdf_hits/kdf_total)*100:.2f}%")
#         print(f"    (注: 该指标量化了模型对目标动作核心发力部位特征提取的准确性)")
#         print(f"==============================================")

#     if NLP_METRICS_AVAILABLE and nlp_predictions:
#         print(f"📝 零样本动作描述 (Zero-Shot Action Captioning) 评测:")
#         smoothie = SmoothingFunction().method4
#         scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
#         bleu1_scores, bleu4_scores, rouge_scores, meteor_scores = [], [], [], []
        
#         for ref_text, pred_text in zip(nlp_references, nlp_predictions):
#             ref_tokens = nltk.word_tokenize(ref_text)
#             pred_tokens = nltk.word_tokenize(pred_text)
#             b1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
#             b4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
#             bleu1_scores.append(b1)
#             bleu4_scores.append(b4)
#             rouge_scores.append(scorer.score(ref_text, pred_text)['rougeL'].fmeasure)
#             meteor_scores.append(meteor_score([ref_tokens], pred_tokens))
            
#         print(f"  - METEOR Score  : {sum(meteor_scores)/len(meteor_scores) * 100:.2f}%")
#         print(f"  - BLEU@1 Score  : {sum(bleu1_scores)/len(bleu1_scores) * 100:.2f}%")
#         print(f"==============================================")

# if __name__ == "__main__":
#     main()
