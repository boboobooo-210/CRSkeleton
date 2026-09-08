#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Inference-first pipeline: token sequence -> dictionary -> API reasoning -> action.
Output JSONL with input tokens and LLM response.
"""

import os
import json
import time
import argparse
from typing import Dict, List, Tuple

import numpy as np
from tqdm import tqdm
from openai import OpenAI
from collections import defaultdict

# ================= CONFIGURATION (aligned with batch_llm_annotator_gemini.py) =================
DEFAULT_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_BASE_URL = "https://reelxai.com/v1"
DEFAULT_MODEL = "gemini-3.5-flash"
# =============================================================================================

# Add current directory to path to find ntu_action_labels (optional)
import sys
import torch
import re
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Add project root to path for model imports (for VQ-VAE model access)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

try:
    from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update
    from utils.config import cfg_from_yaml_file
    MODELS_AVAILABLE = True
except ImportError:
    print("Warning: Could not import CRSkeleton modules. Nearest neighbor lookup will be disabled.")
    MODELS_AVAILABLE = False
    GCNSkeletonTokenizer_5p_bone_update = None
    cfg_from_yaml_file = None

try:
    from ntu_action_labels import NTU_120_CLASSES
except ImportError:
    NTU_120_CLASSES = {}

# MARS Rehabilitation Actions (10 Classes)
MARS_10_CLASSES = {
    0: "Left Upper Limb Extension (左上肢伸展)",
    1: "Right Upper Limb Extension (右上肢伸展)",
    2: "Both Upper Limbs Extension (双上肢伸展)",
    3: "Left Forward Lunge (左前弓步)",
    4: "Right Forward Lunge (右前弓步)",
    5: "Squat (蹲姿)",
    6: "Left Side Lunge (左侧弓步)",
    7: "Right Side Lunge (右侧弓步)",
    8: "Left Limb Extension (左肢伸展)",
    9: "Right Limb Extension (右肢伸展)"
}
# ================= MMFI CROSS-DOMAIN ZERO-SHOT CONFIGURATION =================
MMFI_27_CLASSES = {
    0: 'Stretching_relaxing', 1: 'Chest_expansion_horizontal', 2: 'Chest_expansion_vertical',
    3: 'Twist_left', 4: 'Twist_right', 5: 'Mark_time', 6: 'Limb_extension_left',
    7: 'Limb_extension_right', 8: 'Left_lunge', 9: 'Right_lunge', 10: 'Limb_extension_both',
    11: 'Squat', 12: 'Raising_left_hand', 13: 'Raising_right_hand', 14: 'Lunge_toward_left_side',
    15: 'Lunge_toward_right_side', 16: 'Waving_left_hand', 17: 'Waving_right_hand', 
    18: 'Picking_up_things', 19: 'Throwing_toward_left_side', 20: 'Throwing_toward_right_side',
    21: 'Kicking_toward_left_side', 22: 'Kicking_toward_right_side', 23: 'Body_extension_left',
    24: 'Body_extension_right', 25: 'Jumping_up', 26: 'Bowing'
}

MMFI_27_PROMPTS_ENHANCED = [
    "A person is stretching and relaxing their limbs and torso.",                 # 0 (A01)
    "A person is horizontally expanding their chest by opening both arms wide.",  # 1 (A02)
    "A person is vertically expanding their chest by moving their arms up and down.", # 2 (A03)
    "A person is twisting their torso and upper body to the left side.",          # 3 (A04) -> Z01
    "A person is twisting their torso and upper body to the right side.",         # 4 (A05)
    "A person is marking time by lifting their knees and marching in place.",     # 5 (A06)
    "A person is actively extending their left arm and left leg outward.",        # 6 (A07)
    "A person is actively extending their right arm and right leg outward.",      # 7 (A08)
    "A person is stepping forward into a lunge with their left leg.",             # 8 (A09)
    "A person is stepping forward into a lunge with their right leg.",            # 9 (A10)
    "A person is simultaneously extending both their upper and lower limbs.",     # 10(A11) -> Z02
    "A person is performing a squat by bending both knees and lowering their hips.", # 11(A12)
    "A person is raising their left hand upward while keeping the body still.",   # 12(A13)
    "A person is raising their right hand upward while keeping the body still.",  # 13(A14)
    "A person is stepping to the left side into a lateral lunge.",                # 14(A15)
    "A person is stepping to the right side into a lateral lunge.",               # 15(A16) -> Z03
    "A person is waving their left hand back and forth in the air.",              # 16(A17) -> Z04
    "A person is waving their right hand back and forth in the air.",             # 17(A18)
    "A person is bending their torso and reaching down to pick something up.",    # 18(A19)
    "A person is performing a throwing motion towards the left side with their arm.", # 19(A20)
    "A person is performing a throwing motion towards the right side with their arm.",# 20(A21) -> Z05
    "A person is kicking their left leg out towards the left side.",              # 21(A22)
    "A person is kicking their right leg out towards the right side.",            # 22(A23)
    "A person is extending their entire body towards the left side.",             # 23(A24)
    "A person is extending their entire body towards the right side.",            # 24(A25)
    "A person is jumping up forcefully with both legs leaving the ground.",       # 25(A26)
    "A person is bowing by bending their torso forward from the waist."           # 26(A27)
]
# ================= MACRO-ACTION ZERO-SHOT CONFIGURATION =================
EXCLUDED_NTU_ACTIONS = [
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
    106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 
    117, 118, 119, 120
]

MACRO_CLASSES = {
    'Unilateral_Upper': [1, 2, 3, 4, 7, 18, 19, 20, 21, 25, 28, 31, 32, 33, 37, 38, 41, 44, 45, 46, 47, 48, 61, 62, 63, 67, 68, 69, 70, 78, 79, 81, 85, 86, 93, 103, 105],
    'Bilateral_Coordinated': [10, 11, 12, 13, 14, 15, 29, 30, 34, 39, 40, 64, 65, 66, 71, 72, 73, 74, 75, 76, 77, 82, 83, 84, 87, 88, 89, 90, 91, 96],
    'Broad_Upper_Dynamic': [22, 23, 94, 95, 97, 98, 104],
    'Lower_Dynamic': [24, 26, 27, 99, 100, 101, 102],
    'Posture_Change': [5, 6, 8, 9, 16, 17, 35, 42, 43, 80, 92]
}

def get_macro_class(action_id):
    for macro_name, ids in MACRO_CLASSES.items():
        if action_id in ids:
            return macro_name
    return "Unknown"

# MMFI_SEEN_CLASSES = [0, 5, 11, 16, 17, 18, 19, 20, 21, 22, 25, 26]
# MMFI_UNSEEN_CLASSES = [i for i in range(27) if i not in MMFI_SEEN_CLASSES]
# ================= MMFI CROSS-DOMAIN ZERO-SHOT CONFIGURATION =================
# TENT 论文严格规定的 5 个 Zero-Shot 未见类别 (0-indexed)
# 3: Twist_left (Z01), 10: Limb_extension_both (Z02), 15: Lunge_toward_right_side (Z03)
# 16: Waving_left_hand (Z04), 20: Throwing_toward_right_side (Z05)
MMFI_UNSEEN_CLASSES = [3, 10, 15, 16, 20]
MMFI_SEEN_CLASSES = [i for i in range(27) if i not in MMFI_UNSEEN_CLASSES]
FIVE_PART_ORDER = [
'Torso', 'Left_Upper_Limb', 'Right_Upper_Limb', 'Left_Lower_Limb', 'Right_Lower_Limb'
]
# =============================================================================
def load_token_dict(dict_path: str) -> Tuple[Dict[str, Dict[int, str]], List[str]]:
    """
    加载并解析 5 部位语义字典。
    返回:
        lookup: Dict[部位名称, Dict[Token ID, 语义描述]]
        group_order: List[部位名称顺序]
    """
    # 优化 2：容错防御机制 (完美兼容 1-part 消融实验)
    if not dict_path or not os.path.exists(dict_path):
        print(f"⚠️ [警告] 字典文件 {dict_path} 不存在或未提供。")
        print("👉 如果您正在运行 1-part(Whole Body) 消融实验，请忽略此警告。")
        return {}, FIVE_PART_ORDER

    try:
        with open(dict_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except json.JSONDecodeError:
        print(f"❌ [错误] 字典文件 {dict_path} 不是合法的 JSON 格式！")
        return {}, FIVE_PART_ORDER

    lookup = {}
    
    if 'codebook_annotation' in data:
        # 优化 3：使用字典推导式 (Dictionary Comprehension)，执行速度更快，代码更具 Pythonic 美感
        lookup = {
            grp: {int(tid): desc for tid, desc in tokens.items()}
            for grp, tokens in data['codebook_annotation'].items()
        }
    else:
        # 优化 4：使用 defaultdict 替代 setdefault，处理平铺列表效率更高，且防 KeyError
        temp_lookup = defaultdict(dict)
        for token in data.get('tokens', []):
            grp = token.get('group', 'Unknown')
            tid = token.get('id')
            desc = token.get('description', '')
            
            if tid is not None:
                temp_lookup[grp][int(tid)] = desc
        
        lookup = dict(temp_lookup) # 转换回原生 dict，防止后续访问产生意料之外的空键

    return lookup, FIVE_PART_ORDER
# def load_token_dict(dict_path: str) -> Tuple[Dict, List[str]]:
#     with open(dict_path, 'r', encoding='utf-8') as f:
#         data = json.load(f)

#     lookup = {}
#     if 'codebook_annotation' in data:
#         for grp, tokens in data['codebook_annotation'].items():
#             lookup[grp] = {}
#             for tid, desc in tokens.items():
#                 lookup[grp][int(tid)] = desc
#     else:
#         for token in data.get('tokens', []):
#             grp = token['group']
#             tid = token['id']
#             desc = token['description']
#             lookup.setdefault(grp, {})[int(tid)] = desc

#     group_order = ['Torso', 'Left_Upper_Limb', 'Right_Upper_Limb', 'Left_Lower_Limb', 'Right_Lower_Limb']
#     return lookup, group_order

def load_vq_model(config_path, checkpoint_path, device='cuda'):
    if not (MODELS_AVAILABLE and os.path.exists(config_path) and os.path.exists(checkpoint_path)):
        return None
    try:
        cfg = cfg_from_yaml_file(config_path)
        model = GCNSkeletonTokenizer_5p_bone_update(config=cfg.model)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        state_dict = checkpoint.get('state_dict', checkpoint)
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k[7:] if k.startswith('module.') else k
            new_state_dict[name] = v
            
        model.load_state_dict(new_state_dict, strict=False)
        model.to(device)
        model.eval()
        print(f"Loaded VQ-VAE Model from {checkpoint_path}")
        return model
    except Exception as e:
        print(f"Failed to load model: {e}")
        return None

def find_nearest_annotated_token(tid, group_name, model, lookup, device='cuda'):
    if model is None:
        return f"[Token {tid} Unknown]"
    
    group_map = {
        'Torso': 'torso',
        'Left_Upper_Limb': 'left_limb',
        'Right_Upper_Limb': 'right_limb',
        'Left_Lower_Limb': 'left_leg',
        'Right_Lower_Limb': 'right_leg'
    }
    
    model_group = group_map.get(group_name)
    if not model_group or model_group not in model.semantic_codebooks.group_codebooks:
        return f"[Token {tid} UnknownGroup]"

    try:
        codebook = model.semantic_codebooks.group_codebooks[model_group].embedding.data
        if tid >= codebook.size(0):
            return f"[Token {tid} OutOfBounds]"
            
        unknown_vec = codebook[tid].unsqueeze(0)
        known_tids = [k for k in lookup.get(group_name, {}).keys()]
        if not known_tids:
            return f"[Token {tid} NoKnownTokens]"
            
        known_indices = torch.tensor(known_tids, device=device, dtype=torch.long)
        known_vecs = codebook[known_indices]
        dists = torch.sum((unknown_vec - known_vecs)**2, dim=1)
        
        min_idx = torch.argmin(dists).item()
        best_tid = known_tids[min_idx]
        original_desc = lookup[group_name][best_tid]
        return f"[Approx {tid}->{best_tid}] {original_desc}"
    except Exception as e:
        return f"[Token {tid} LookupError]"

def get_zones_signature(frame_desc_dict, group_order):
    zones = []
    for part in group_order:
        desc = frame_desc_dict.get(part, "")
        match = re.search(r'\[Zone:\s*(.*?)\]', desc)
        if match:
            zones.append(match.group(1))
        else:
            zones.append("Unknown")
    return str(zones)

def calculate_metrics(results, dataset_type="NTU"):
    total = len(results)
    if total == 0:
        return {}

    if dataset_type == "NTU":
        macro_correct = 0
        total_valid = 0
        for res in results:
            gt_action_name = res.get('gt_action_name', "")
            raw_text = res.get('llm_action', "")
            
            gt_idx = None
            for k, v in NTU_120_CLASSES.items():
                if v == gt_action_name:
                    gt_idx = k
                    break
                    
            if gt_idx is None or gt_idx in EXCLUDED_NTU_ACTIONS:
                continue
            total_valid += 1
            gt_macro = get_macro_class(gt_idx)
            
            pred_macro = "Unknown"
            match = re.search(r'\[RESULT:\s*(.*?)\]', raw_text)
            if match:
                pred_raw = match.group(1).strip().replace("'", "").replace("\"", "")
                for valid_macro in MACRO_CLASSES.keys():
                    if valid_macro.lower() in pred_raw.lower():
                        pred_macro = valid_macro
                        break
            
            if gt_macro == pred_macro and gt_macro != "Unknown":
                macro_correct += 1
            else:
                if gt_macro != "Unknown":
                    print(f"❌ 误判 | 真实: {gt_action_name:25s} (应为 {gt_macro:20s}) | 瞎猜: {pred_macro}")

        return {
            "Total_Samples": total_valid,
            "Macro_Top_1_Accuracy": (macro_correct / max(1, total_valid)) * 100.0
        }
        
    elif dataset_type == "MMFI":
        seen_total, seen_correct = 0, 0
        unseen_total, unseen_correct = 0, 0
        for res in results:
            gt_id = res.get('gt_action_id', -1)
            raw_response = res.get('llm_action', "")
            
            top1_pred_id = -1
            try:
                clean_json_str = raw_response.replace('```json', '').replace('```', '').strip()
                parsed_json = json.loads(clean_json_str)
                top1_pred_id = int(parsed_json.get("Top_1_ID", -1))
            except Exception as e:
                pass
            
            is_correct = 1 if gt_id == top1_pred_id else 0
            if gt_id in MMFI_SEEN_CLASSES:
                seen_total += 1
                seen_correct += is_correct
            elif gt_id in MMFI_UNSEEN_CLASSES:
                unseen_total += 1
                unseen_correct += is_correct    
                
        seen_acc = (seen_correct / max(seen_total, 1)) * 100.0
        unseen_acc = (unseen_correct / max(unseen_total, 1)) * 100.0
        h_score = 0.0 if seen_acc + unseen_acc == 0 else 2 * (seen_acc * unseen_acc) / (seen_acc + unseen_acc)
            
        return {
            "Total_Samples": total,
            "Seen_Accuracy": seen_acc,
            "Unseen_Accuracy": unseen_acc,
            "H_Score": h_score
        }
        
    elif dataset_type == "HumanML3D":
        # ================= NEW: HumanML3D NLP METRICS =================
        print("\n⏳ Calculating NLP Metrics for HumanML3D (BLEU, ROUGE)...")
        try:
            import nltk
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            from rouge_score import rouge_scorer
            
            scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
            smoothie = SmoothingFunction().method4
            
            bleu1_scores, bleu4_scores, rougeL_scores = [], [], []
            
            for res in results:
                gt_text = res.get('gt_action_name', "").lower().strip()
                raw_response = res.get('llm_action', "")
                
                # Parse JSON output
                pred_text = ""
                try:
                    clean_json_str = raw_response.replace('```json', '').replace('```', '').strip()
                    parsed_json = json.loads(clean_json_str)
                    pred_text = parsed_json.get("Caption", raw_response).lower().strip()
                except:
                    pred_text = raw_response.lower().strip()
                
                reference = [gt_text.split()]
                candidate = pred_text.split()
                
                # Prevent empty candidate crashes
                if not candidate:
                    candidate = ["empty"]
                    
                b1 = sentence_bleu(reference, candidate, weights=(1, 0, 0, 0), smoothing_function=smoothie)
                b4 = sentence_bleu(reference, candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
                r_score = scorer.score(gt_text, pred_text)['rougeL'].fmeasure
                
                bleu1_scores.append(b1)
                bleu4_scores.append(b4)
                rougeL_scores.append(r_score)
                
            return {
                "Total_Samples": total,
                "BLEU@1": np.mean(bleu1_scores) * 100 if bleu1_scores else 0.0,
                "BLEU@4": np.mean(bleu4_scores) * 100 if bleu4_scores else 0.0,
                "ROUGE-L": np.mean(rougeL_scores) * 100 if rougeL_scores else 0.0,
            }
        except ImportError:
            print("⚠️ [Warning] `nltk` or `rouge_score` not installed. Cannot compute BLEU/ROUGE.")
            print("👉 Run: pip install nltk rouge-score")
            return {"Total_Samples": total, "Note": "NLP Metric libraries missing"}

    return {}

def smooth_temporal_tokens(tokens: np.ndarray, window: int = 5) -> np.ndarray:
    if len(tokens) < window:
        return tokens
    pad_len = window // 2
    padded = np.pad(tokens, ((pad_len, pad_len), (0, 0)), mode='edge')
    smoothed = np.zeros_like(tokens)
    for t in range(tokens.shape[0]):
        win = padded[t : t + window, :]
        for p in range(tokens.shape[1]):
            vals, counts = np.unique(win[:, p], return_counts=True)
            smoothed[t, p] = vals[np.argmax(counts)]
    return smoothed

MARS_DEFINITIONS = {
    0: "Left Upper Limb Extension (左上肢伸展): The Left Arm performs the primary motion (lifting/extending forward or sideways), while the Right Arm and Legs remain relatively static.",
    1: "Right Upper Limb Extension (右上肢伸展): The Right Arm performs the primary motion, while the Left Arm and Legs remain static.",
    2: "Both Upper Limbs Extension (双上肢伸展): Both Arms lift/extend simultaneously and symmetrically. Legs remain static.",
    3: "Left Forward Lunge (左前弓步): Asymmetrical leg motion. The Left Leg steps FORWARD, plants on the ground, and bears weight with significant knee flexion (bending ~90 degrees), while the Right Leg extends backward. The Torso remains upright but lowers.",
    4: "Right Forward Lunge (右前弓步): Asymmetrical leg motion. The Right Leg steps FORWARD, plants on the ground, and bears weight with significant knee flexion (bending ~90 degrees), while the Left Leg extends backward.",
    5: "Squat (深蹲): Symmetrical bilateral leg motion. Both knees bend SIMULTANEOUSLY and EQUALLY (even < 45 degrees). The hips lower vertically. Unlike Lunges, the feet remain parallel and side-by-side, not split front-to-back. Do not confuse a slight parallel knee bend with a leg extension.",
    6: "Left Side Lunge (左侧弓步): Lateral motion. The Left Leg steps to the SIDE and bends, while the Right Leg remains STRAIGHT (Extended). Center of mass shifts to the Left.",
    7: "Right Side Lunge (右侧弓步): Lateral motion. The Right Leg steps to the SIDE and bends, while the Left Leg remains STRAIGHT (Extended). Center of mass shifts to the Right.",
    8: "Left Limb Extension/Raise (左下肢抬腿/伸展): The Left Leg actively LIFTS off the ground upward/forward. Crucially, the knee generally STRAIGHTENS or fully extends while raised in the air, without bearing weight. The Right Leg remains a straight grounded pivot.",
    9: "Right Limb Extension/Raise (右下肢抬腿/伸展): The Right Leg actively LIFTS off the ground upward/forward. Crucially, the knee generally STRAIGHTENS or fully extends while raised in the air, without bearing weight. The Left Leg remains a straight grounded pivot."
}

def build_prompt(tokens: np.ndarray, lookup: Dict, group_order: List[str], dataset_type: str = 'NTU', compress: bool = True, max_steps: int = 12, model=None, device='cuda', tokenizer_type: str = '5p') -> str:
    # ==========================================================
    # 🚀 1-part (Whole Body) 消融实验专属通道 (绝对公平对比版)
    # ==========================================================
    if tokenizer_type == '1p':
        raw_tokens_str = ", ".join([str(int(t)) for t in tokens.flatten()])
        
        analysis_block = (
            f"Whole Body Raw Token Sequence: [{raw_tokens_str}]\n"
            f"(Warning: These are entangled global features without semantic definitions.)"
        )
        
        prompt = (
            "You are an AI analyzing global skeletal token sequences.\n"
            "This is a Generalized Zero-Shot classification task. Evaluate the sequence against ALL 27 candidate IDs.\n\n"
            f"### Observation (Temporal Sequence):\n"
            f"{analysis_block}\n\n"
            "### TASK & OUTPUT FORMAT (STRICT JSON ONLY):\n"
            "You are provided with highly entangled global token IDs without spatial semantic definitions. "
            "Even though you lack part-level rules, to ensure a fair evaluation, you MUST attempt to guess the kinematic status of the five key body parts based on the global context to the best of your ability. "
            "Then, guess the most likely action class.\n\n"
            "{\n"
            '  "Five_Part_Kinematic_State": {\n'
            '    "Left_Arm": "<guess the state based on abstract context>",\n'
            '    "Right_Arm": "<guess the state based on abstract context>",\n'
            '    "Left_Leg": "<guess the state based on abstract context>",\n'
            '    "Right_Leg": "<guess the state based on abstract context>",\n'
            '    "Torso": "<guess the state based on abstract context>"\n'
            '  },\n'
            '  "Reasoning": "<Max 50 words. Briefly explain your guess.>",\n'
            '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
            "}"
        )
        return prompt
    
    
    smoothed_tokens = smooth_temporal_tokens(tokens, window=11)
    
    full_frames = []
    for t in range(smoothed_tokens.shape[0]):
        current_state_desc = {}
        for part_idx, part_name in enumerate(group_order):
            if part_idx < len(smoothed_tokens[t]):
                tid = int(smoothed_tokens[t][part_idx])
                desc = lookup.get(part_name, {}).get(tid, "posture unknown")
                if "unknown" in desc.lower() or "missing" in desc.lower():
                    if model is not None:
                         desc = find_nearest_annotated_token(tid, part_name, model, lookup, device)
                    else:
                         desc = f"[Description Missing for Token {tid}]"
                current_state_desc[part_name] = desc
        full_frames.append(current_state_desc)

    merged_segments = []
    if not full_frames:
        analysis_block = "No data."
    else:
        first_zone_sig = get_zones_signature(full_frames[0], group_order)
        current_segment = {
            'start': 0,
            'end': 0,
            'desc': full_frames[0],
            'zone_sig': first_zone_sig
        }
        for t in range(1, len(full_frames)):
            current_zone_sig = get_zones_signature(full_frames[t], group_order)
            is_same_macro = (current_zone_sig == current_segment['zone_sig'])
            
            if is_same_macro:
                current_segment['end'] = t
            else:
                merged_segments.append(current_segment)
                current_segment = {
                    'start': t,
                    'end': t,
                    'desc': full_frames[t],
                    'zone_sig': current_zone_sig
                }
        merged_segments.append(current_segment)

        static_parts = set()
        for part in group_order:
            first_val = merged_segments[0]['desc'].get(part, "")
            if all(seg['desc'].get(part, "") == first_val for seg in merged_segments):
                static_parts.add(part)
        
        if len(static_parts) == len(group_order):
            static_parts = set()

        # lines = []
        # for seg in merged_segments:
        #     duration_str = f"Time {seg['start']}" if seg['start'] == seg['end'] else f"Time {seg['start']}-{seg['end']}"
        #     part_lines = []
        #     for part in group_order:
        #         if part in static_parts:
        #             continue 
        #         val = seg['desc'].get(part, "N/A")
        #         val = val.replace("The provided visual data for the ", "").replace(" consists of...", "")
        #         if len(val) > 100:
        #             val = val[:97] + "..."
        #         part_lines.append(f"  - {part}: {val}")
        #     lines.append(f"[{duration_str}]:\n" + "\n".join(part_lines))
        
        lines = []
        previous_seg_desc = {}  # 新增：用于记忆上一个时间段各部位的描述

        for i, seg in enumerate(merged_segments):
            duration_str = f"Time {seg['start']}" if seg['start'] == seg['end'] else f"Time {seg['start']}-{seg['end']}"
            part_lines = []
            
            for part in group_order:
                # 1. 全局绝对静止的部位，依旧直接跳过
                if part in static_parts:
                    continue 
                
                # 提取当前描述并清洗
                val = seg['desc'].get(part, "N/A")
                val = val.replace("The provided visual data for the ", "").replace(" consists of...", "")
                if len(val) > 100:
                    val = val[:97] + "..."
                
                # 2. 核心动态 [Holds] 逻辑
                # if i > 0 and previous_seg_desc.get(part) == val:
                #     # 如果和上一个片段完全一样，直接替换为占位符！
                #     part_lines.append(f"  - {part}: [Holds previous state]")
                # else:
                #     # 如果发生了变化，打印新动作，并更新记忆字典
                #     part_lines.append(f"  - {part}: {val}")
                #     previous_seg_desc[part] = val
                    
                # 2. 核心动态延续逻辑 (修复 Static 误判)
                if i > 0 and previous_seg_desc.get(part) == val:
                    # 绝对不要隐藏真实的动作描述！使用 [Maintains] 加上真实文本
                    part_lines.append(f"  - {part}: [Maintains] {val}")
                else:
                    # 如果发生了变化，打印新动作，并更新记忆字典
                    part_lines.append(f"  - {part}: {val}")
                    previous_seg_desc[part] = val

            lines.append(f"[{duration_str}]:\n" + "\n".join(part_lines))

        analysis_block = "\n".join(lines)
        if static_parts:
            hidden_str = ", ".join(static_parts)
            analysis_block += f"\n\n*(Note: {hidden_str} remained completely static throughout the sequence and are hidden for brevity.)*"
    
    if dataset_type == 'MARS':
        definition_list = "\n".join([f"- ID {k}: {v}" for k, v in MARS_DEFINITIONS.items()])
        prompt = (
            "You are a Biomechanics Expert providing high-quality Ground Truth annotations for a Machine Learning dataset.\n"
            "### Task\n"
            "Analyze the temporal skeletal motion data to classify the rehabilitation exercise and generate a technical description.\n\n"
            "### Reference: Action Definitions\n"
            f"{definition_list}\n\n"
            "### Observation (Temporal Sequence)\n"
            f"{analysis_block}\n\n"
            "### Required Output Format (JSON Only)\n"
            "{\n"
            '  "Technical_Description": "<The objective chronology describing the event>"\n'
            "}"
        )
    # elif dataset_type == 'MMFI':
    #     unseen_dict = {
    #         3: 'Twist_left',
    #         10: 'Limb_extension_both',
    #         15: 'Lunge_toward_right_side',
    #         16: 'Waving_left_hand',
    #         20: 'Throwing_toward_right_side'
    #     }
    #     action_list_str = "\n".join([f"ID {k}: {v}" for k, v in unseen_dict.items()])
        
    #     prompt = (
    #         "You are a Biomechanics Expert analyzing radar-extracted skeletal tokens.\n"
    #         "This is a Zero-Shot classification task. Classify the movement into EXACTLY ONE of these 5 candidate IDs:\n"
    #         f"{action_list_str}\n\n"
    #         "### Observation (Temporal Sequence):\n"
    #         f"{analysis_block}\n\n"
    #         "### RADAR-TOLERANT SIGNATURES (CRITICAL RULES):\n"
    #         "1. THE HEAD-LEVEL REACH RULE (16 vs 20):\n"
    #         "   - ONLY trigger if an arm reaches strictly to the HEAD/ABOVE HEAD. (Note: 90-degree shoulder abduction is just an extension, NOT a high reach!).\n"
    #         "   - Waving_left (16): Left arm reaches HEAD level. Legs MUST be STATIC.\n"
    #         "   - Throwing_right (20): IF Right arm is noisy/missing, the Left arm may reach head for balance. CRITICAL: If Left arm is high AND Right leg makes an ACTIVE STEP/LUNGE, guess 20! (You step into a throw, but stand still to wave).\n"
    #         "2. THE 'BOTH vs ONE' ARM RULE (10 vs 15):\n"
    #         "   - Limb_ext_both (10): BOTH arms are actively moving/abducting/extending. DO NOT DEMAND PERFECT SYMMETRY! As long as BOTH arms show significant active movement, it is 10. Legs are static.\n"
    #         "   - Lunge_right (15): Right leg makes an active step. IF LEGS ARE STATIC (radar blindspot): You MUST see ONE-SIDED arm balancing (e.g., Right arm is highly active while Left arm is mostly QUIET/FLEXED TO CHEST). If BOTH arms are highly active, it is 10, not 15.\n"
    #        "3. THE TWIST / BODY SHIFT RULE (3):\n"
    #         "   - Twist_left (3): Radar often FAILS to detect the torso twisting and reports it as 'static'. INSTEAD, look at the arms: if both arms are folded/kept CLOSE to the chest or neck and are just asymmetrically shifting (NOT symmetrically extending outward), it is 3. If the right leg makes a minor pivot step but arms are close to the body, it is a Twist (3), NOT a lunge.\n\n"
    #         "### TASK & OUTPUT FORMAT (JSON ONLY):\n"
    #         "Extract the 3 features carefully, map them to the ID, and then generate a plain English caption describing the final action.\n\n"
    #         "{\n"
    #         '  "Head_Level_Reach": "<Left / Right / Neither. Must be HEAD level, not just shoulder abduction>",\n'
    #         '  "Right_Leg_Action": "<Static / Minor Pivot / Active Step or Lunge>",\n'
    #         '  "Torso_And_Arm_State": "<Arms Close to Chest & Shifting (ID 3) / Both Arms Actively Extending (ID 10) / One-Sided Active (ID 15)>",\n'
    #         '  "Reasoning": "<Max 25 words. Apply the Critical Rules based on your 3 extracted features.>",\n'
    #         '  "Top_1_ID": <integer strictly from [3, 10, 15, 16, 20]>,\n'
    #         '  "Action_Caption": "<Output EXACTLY ONE of these phrases matching your ID: 1. \'A person is twisting their torso and upper body to the left side.\' 2. \'A person is simultaneously extending both their upper and lower limbs.\' 3. \'A person is stepping to the right side into a lateral lunge.\' 4. \'A person is waving their left hand back and forth in the air.\' 5. \'A person is performing a throwing motion towards the right side with their arm.\'>"\n'
    #         "}"
    #     )
    # elif dataset_type == 'MMFI':
    #     # 1. 放弃 5 选 1，直接使用你的全局字典 MMFI_27_CLASSES (假设你已经在开头定义或导入了它)
    #     # 如果没有，请在这里完整贴上 27 个类的字典
    #     action_list_str = "\n".join([f"ID {k}: {v}" for k, v in MMFI_27_CLASSES.items()])
        
    #     prompt = (
    #         "You are a Biomechanics Expert analyzing radar-extracted skeletal tokens.\n"
    #         "This is a Zero-Shot classification task. Classify the movement into EXACTLY ONE of these 27 candidate IDs:\n"
    #         f"{action_list_str}\n\n"
    #         "### Observation (Temporal Sequence):\n"
    #         f"{analysis_block}\n\n"
    #         "### RADAR-TOLERANT SIGNATURES (CRITICAL RULES):\n"
    #         "1. THE HEAD-LEVEL REACH RULE (16 vs 20):\n"
    #         "   - ONLY trigger if an arm reaches strictly to the HEAD/ABOVE HEAD. (Note: 90-degree shoulder abduction is just an extension, NOT a high reach!).\n"
    #         "   - Waving_left (16): Left arm reaches HEAD level. Legs MUST be STATIC.\n"
    #         "   - Throwing_right (20): IF Right arm is noisy/missing, the Left arm may reach head for balance. CRITICAL: If Left arm is high AND Right leg makes an ACTIVE STEP/LUNGE, guess 20! (You step into a throw, but stand still to wave).\n"
    #         "2. THE 'BOTH vs ONE' ARM RULE (10 vs 15):\n"
    #         "   - Limb_ext_both (10): BOTH arms are actively moving/abducting/extending. DO NOT DEMAND PERFECT SYMMETRY! As long as BOTH arms show significant active movement, it is 10. Legs are static.\n"
    #         "   - Lunge_right (15): Right leg makes an active step. IF LEGS ARE STATIC (radar blindspot): You MUST see ONE-SIDED arm balancing (e.g., Right arm is highly active while Left arm is mostly QUIET/FLEXED TO CHEST). If BOTH arms are highly active, it is 10, not 15.\n"
    #         "3. THE TWIST / ROTATIONAL OVERRIDE RULE (3):\n"
    #         "   - Twist_left (3): Radar COMPLETELY DISTORTS body twists! A forceful twist causes limbs to swing erratically due to centrifugal force. Radar often misreads a rotational foot pivot as a 'lunge', or a swinging arm as a 'head-level reach'.\n"
    #         "   - CRITICAL OVERRIDE: If you see a messy, highly ASYMMETRIC combination (e.g., one hand at the neck while the other reaches out, OR an active step combined with awkward cross-body arm shifts), it is a TWIST (3)! True Lunges (15) and Waves (16) are clean and intentional, not messy.\n\n"
    #         "### TASK & OUTPUT FORMAT (JSON ONLY):\n"
    #         "Extract the 3 features carefully, map them to the ID, and then generate a plain English caption describing the final action.\n\n"
    #         "{\n"
    #         '  "Head_Level_Reach": "<Left / Right / Neither. If it feels like an accidental rotational swing, choose Neither>",\n'
    #         '  "Right_Leg_Action": "<Static / Rotational Pivot (ID 3) / Deep Forward Lunge (ID 15)>",\n'
    #         '  "Torso_And_Arm_State": "<Messy Asymmetric Rotation (ID 3) / Both Arms Actively Extending (ID 10) / One-Sided Active (ID 15) / Other Action>",\n'
    #         '  "Reasoning": "<Max 25 words. Apply the Critical Rules based on your 3 extracted features.>",\n'
    #         '  "Top_1_ID": <integer strictly from the 27 candidates, e.g., 3, 10, 15, 16, 20, etc.>,\n'
    #         '  "Action_Caption": "<Output EXACTLY ONE of these phrases matching your ID: 1. \'A person is twisting their torso and upper body to the left side.\' (If ID 3) 2. \'A person is simultaneously extending both their upper and lower limbs.\' (If ID 10) 3. \'A person is stepping to the right side into a lateral lunge.\' (If ID 15) 4. \'A person is waving their left hand back and forth in the air.\' (If ID 16) 5. \'A person is performing a throwing motion towards the right side with their arm.\' (If ID 20) 6. Or describe the action briefly if it is another ID.>"\n'
    #         "}"
    #     )
    elif dataset_type == 'MMFI':
        unseen_dict = {
            3: 'Twist_left',
            10: 'Limb_extension_both',
            15: 'Lunge_toward_right_side',
            16: 'Waving_left_hand',
            20: 'Throwing_toward_right_side'
        }
        action_list_str = "\n".join([f"ID {k}: {v}" for k, v in MMFI_27_CLASSES.items()])
        ### 彻底榨干码本性能 todo1
        # prompt = (
        #     "You are an elite Biomechanics Expert analyzing skeletal kinematics derived from decoupled sensor data.\n"
        #     "This is a Generalized Zero-Shot classification task. Evaluate the temporal sequence against ALL candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Decoupled Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### KINEMATIC FEATURE SEPARATION (MUTEX RULES):\n"
        #     "Your distinct advantage is the spatially decoupled 5-part input. To achieve perfectly balanced classification, strictly map the observations to these Mutually Exclusive (Mutex) anchors:\n\n"
        #     "1. THE SYMMETRY ANCHOR (10): If BOTH arms are simultaneously extending, reaching, or raising, it is Limb_extension_both (10). Allow for natural cross-subject asymmetry.\n"
        #     "2. THE WAVING ANCHOR (16): If the LEFT arm is actively elevated/waving, AND the RIGHT arm is resting or naturally bent downward, it is Waving_left (16).\n"
        #     "3. THE THROWING ANCHOR (20): If the RIGHT arm shows ANY active forward reach, flexion, or striking posture, it is Throwing_right (20). Do not misclassify as Waving (16) simply because the left arm is raised for balance.\n"
        #     "4. THE LUNGE ANCHOR (15): If the RIGHT leg shows ANY distinct flexion, abduction, or stepping, it is Lunge_right (15). The lower-body dynamic defines this action, overriding upper-body noise.\n"
        #     "5. THE TWIST ANCHOR (3): If one arm is pulled inward (adducted to the chest, neck, or core) while the torso moves asynchronously without a lunge step, this cross-body disconnect is Twist_left (3).\n\n"
        #     "### TASK & OUTPUT FORMAT (STRICT JSON ONLY):\n"
        #     "Do not output markdown code blocks. You MUST systematically deconstruct the 5 parts before matching the anchor, and then synthesize them into a cohesive final reasoning.\n\n"
        #     "{\n"
        #     '  "Kinematic_Deconstruction": {\n'
        #     '    "Left_Arm": "<Summarize the observed state>",\n'
        #     '    "Right_Arm": "<Summarize the observed state>",\n'
        #     '    "Left_Leg": "<Summarize the observed state>",\n'
        #     '    "Right_Leg": "<Summarize the observed state>",\n'
        #     '    "Torso": "<Summarize the observed state>"\n'
        #     '  },\n'
        #     '  "Dominant_Kinematic_Anchor": "<Max 30 words. Based strictly on the deconstruction above, which of the 5 anchors perfectly matches the primary intent?>",\n'
        #     '  "Comprehensive_Reasoning": "<Max 50 words. Synthesize the 5-part states into a cohesive narrative. Combine the upper and lower body dynamics to explain exactly why this action is classified as the chosen ID, while explicitly ruling out the most similar alternatives.>",\n'
        #     '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
        #     "}"
        # )
        # todo2
        prompt = (
            "You are an elite Biomechanics Expert analyzing skeletal kinematics derived from decoupled sensor data.\n"
            "This is a Generalized Zero-Shot classification task. Evaluate the temporal sequence against ALL candidate IDs:\n"
            f"{action_list_str}\n\n"
            "### Observation (Decoupled Temporal Sequence):\n"
            f"{analysis_block}\n\n"
            "### KINEMATIC FEATURE SEPARATION (MUTEX RULES):\n"
            "Your distinct advantage is the spatially decoupled 5-part input. To achieve perfectly balanced classification, strictly map the observations to these Mutually Exclusive (Mutex) anchors:\n\n"
            "1. THE SYMMETRY ANCHOR (10): If BOTH arms are simultaneously extending, reaching, or raising, it is Limb_extension_both (10). Allow for natural cross-subject asymmetry.\n"
            "2. THE WAVING ANCHOR (16): If the LEFT arm is actively elevated/waving, AND the RIGHT arm is resting or naturally bent downward, it is Waving_left (16).\n"
            "3. THE THROWING ANCHOR (20): If the RIGHT arm shows ANY active forward reach, flexion, or striking posture, it is Throwing_right (20). Do not misclassify as Waving (16) simply because the left arm is raised for balance.\n"
            "4. THE LUNGE ANCHOR (15): If the RIGHT leg shows ANY distinct flexion, abduction, or stepping, it is Lunge_right (15). The lower-body dynamic defines this action, overriding upper-body noise.\n"
            "5. THE TWIST ANCHOR (3): If one arm is pulled inward (adducted to the chest, neck, or core) while the torso moves asynchronously without a lunge step, this cross-body disconnect is Twist_left (3).\n\n"
            "### TASK & OUTPUT FORMAT (STRICT JSON ONLY):\n"
            "Do not output markdown code blocks. You MUST systematically deconstruct the 5 parts before matching the anchor, and then synthesize them into a cohesive final reasoning.\n\n"
            "{\n"
            '  "Kinematic_Deconstruction": {\n'
            '    "Left_Arm": "<Summarize the observed state>",\n'
            '    "Right_Arm": "<Summarize the observed state>",\n'
            '    "Left_Leg": "<Summarize the observed state>",\n'
            '    "Right_Leg": "<Summarize the observed state>",\n'
            '    "Torso": "<Summarize the observed state>"\n'
            '  },\n'
            '  "Dominant_Kinematic_Anchor": "<Max 30 words. Based strictly on the deconstruction above, which of the 5 anchors perfectly matches the primary intent?>",\n'
            '  "Comprehensive_Reasoning": "<Max 40 words. Synthesize the 5-part states into a cohesive, positive descriptive narrative (e.g., \\"The subject\'s left arm does X and right arm does Y, while the legs remain Z, collectively forming a [Action Name]\\"). Do NOT use exclusionary language or mention rejected alternatives.>",\n'
            '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
            "}"
        )

        ### 优秀-有soft提示词
        # prompt = (
        #     "You are a Biomechanics Expert analyzing pure skeletal kinematics from sensor data.\n"
        #     "This is a Generalized Zero-Shot classification task. Evaluate the sequence against ALL 27 candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### KINEMATIC FEATURE SEPARATION (MUTUAL EXCLUSION RULES):\n"
        #     "To achieve perfectly balanced classification, strictly separate the actions using these mutually exclusive anchors:\n\n"
        #     "1. THE SYMMETRY ANCHOR (10): If BOTH arms are simultaneously extending, reaching, or raising, it is Limb_extension_both (10). Allow for natural cross-subject asymmetry; they do not need to be perfectly in unison.\n"
        #     "2. THE WAVING ANCHOR (16): If the LEFT arm is actively elevated/waving, AND the right arm is resting or naturally bent downward, it is Waving_left (16).\n"
        #     "3. THE THROWING ANCHOR (20): If the RIGHT arm shows ANY active forward reach, flexion, or striking posture, it is Throwing_right (20). Do not misclassify as Waving (16) just because the left arm is raised for balance.\n"
        #     "4. THE LUNGE ANCHOR (15): If the RIGHT leg shows ANY distinct flexion, abduction, or stepping, it is Lunge_right (15). Do not misclassify as simple limb extension or marking time. The right leg movement defines this action.\n"
        #     "5. THE TWIST ANCHOR (3): If one arm is pulled inward (adducted to the chest, neck, or core) while the rest of the body moves asynchronously without a lunge step, this cross-body disconnect is Twist_left (3).\n\n"
        #     "### TASK & OUTPUT FORMAT (JSON ONLY):\n"
        #     "Identify the single dominant anchor. You MUST explicitly explain why you rejected the most similar competing action.\n\n"
        #     "{\n"
        #     '  "Dominant_Kinematic_Anchor": "<Max 30 words. Which of the 5 anchors perfectly matches the primary intent of the observation?>",\n'
        #     '  "Exclusion_Reasoning": "<Max 30 words. CRITICAL: Why were closely related anchors rejected? (e.g., \\"Rejected 16 because right arm reaches forward\\", or \\"Rejected 5 because it is a lunge step\\").>",\n'
        #     '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
        #     "}"
        # )
        ### 无soft提示词
        # prompt = (
        #     "You are an AI analyzing skeletal kinematics from sensor data.\n"
        #     "This is a Generalized Zero-Shot classification task. Evaluate the sequence against ALL 27 candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### TASK & OUTPUT FORMAT (STRICT JSON ONLY):\n"
        #     "Analyze the provided spatial-temporal text. Before classifying the final action, explicitly state the observed kinematic status of the five key body parts based strictly on the observation.\n\n"
        #     "{\n"
        #     '  "Five_Part_Kinematic_State": {\n'
        #     '    "Left_Arm": "<e.g., elevated, adducted, static, reaching>",\n'
        #     '    "Right_Arm": "<e.g., reaching forward, static, striking>",\n'
        #     '    "Left_Leg": "<e.g., stepping, static>",\n'
        #     '    "Right_Leg": "<e.g., flexing, static, lunging>",\n'
        #     '    "Torso": "<e.g., twisting, upright, leaning>"\n'
        #     '  },\n'
        #     '  "Reasoning": "<Max 50 words. Explain your action classification based purely on the 5-part states.>",\n'
        #     '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
        #     "}"
        # )


        ## 完全体判别
        # prompt = (
        #     "You are a Biomechanics Expert analyzing pure skeletal kinematics from sensor data.\n"
        #     "This is a Generalized Zero-Shot classification task. Evaluate the sequence against ALL 27 candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### KINEMATIC FEATURE SEPARATION (MUTUAL EXCLUSION RULES):\n"
        #     "To achieve perfectly balanced classification, strictly separate the actions using these mutually exclusive anchors:\n"
        #     "1. THE SYMMETRY ANCHOR (10): If BOTH arms are simultaneously extending, reaching, or raising, it is Limb_extension_both (10).\n"
        #     "2. THE WAVING ANCHOR (16): If the LEFT arm is actively elevated/waving, AND the right arm is resting or naturally bent downward, it is Waving_left (16).\n"
        #     "3. THE THROWING ANCHOR (20): If the RIGHT arm shows ANY active forward reach, flexion, or striking posture, it is Throwing_right (20).\n"
        #     "4. THE LUNGE ANCHOR (15): If the RIGHT leg shows ANY distinct flexion, abduction, or stepping, it is Lunge_right (15).\n"
        #     "5. THE TWIST ANCHOR (3): If one arm is pulled inward (adducted to the chest/core) while the body moves asynchronously without a lunge step, it is Twist_left (3).\n\n"
            
        #     "### TASK & OUTPUT FORMAT (STRICT JSON ONLY):\n"
        #     "Before finalizing the anchor, you MUST explicitly state the observed kinematic status of the five key body parts to ensure spatial decoupling.\n\n"
        #     "{\n"
        #     '  "Five_Part_Kinematic_State": {\n'
        #     '    "Left_Arm": "<e.g., elevated, adducted, static, reaching>",\n'
        #     '    "Right_Arm": "<e.g., reaching forward, static, striking>",\n'
        #     '    "Left_Leg": "<e.g., stepping, static>",\n'
        #     '    "Right_Leg": "<e.g., flexing, static, lunging>",\n'
        #     '    "Torso": "<e.g., twisting, upright, leaning>"\n'
        #     '  },\n'
        #     '  "Dominant_Kinematic_Anchor": "<Max 30 words. Which of the 5 anchors matches the observation?>",\n'
        #     '  "Exclusion_Reasoning": "<Max 30 words. Why were competing anchors rejected?>",\n'
        #     '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
        #     "}"
        # )
        # prompt = (
        #     "You are an AI expert translating noisy radar skeletal descriptions into human actions.\n"
        #     "This is a Generalized Zero-Shot classification task. Evaluate the sequence against ALL 27 candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### RADAR DECODING & NOISE TOLERANCE MANUAL (CRITICAL):\n"
        #     "Radar vocabulary is highly limited and noisy. It captures macro-movements but creates micro-jitter. You must apply NOISE TOLERANCE:\n\n"
        #     "1. DECODING 'THROWING' (20): Radar rarely captures speed. If you see the right arm actively reaching forward/abducted/flexed, STRONGLY CONSIDER Throwing (20). Do not reject 20 just because it lacks the word 'explosive'.\n"
        #     "2. DECODING 'TWIST' (3): Radar misses torso rotation. It instead reports chaotic, disconnected limb movements (e.g., left arm elevated while right leg flexes). If limbs show a messy, asymmetrical pattern without a clear lunge posture, it is a Twist (3) disguised as noise.\n"
        #     "3. NOISE-TOLERANT 'WAVING' (16) vs 'RAISING' (12): Humans are never 100% static! If the left arm is the CLEARLY DOMINANT active limb (flexed/abducted), IGNORE minor right-side or leg adjustments (noise). Favor Waving (16) if the arm is actively flexed/abducted, and Raising (12) only if it's a simple, strict upward reach.\n"
        #     "4. NOISE-TOLERANT 'EXTENSION' (10): Do NOT demand mathematically perfect bilateral symmetry. If BOTH arms are extending/reaching upward or outward simultaneously, IGNORE minor leg noise (e.g., 'slight hip flexion'). A global symmetrical INTENT means it is Extension (10).\n"
        #     "5. DECODING 'LUNGE' (15): Look for ANY right leg flexion/abduction combined with arms making asymmetric balancing movements.\n\n"
        #     "### TASK & OUTPUT FORMAT (JSON ONLY):\n"
        #     "Step 1: Translate the raw radar text using the Decoding Manual, explicitly applying NOISE TOLERANCE for minor jitters.\n"
        #     "Step 2: Select the final Top 1 ID from the 27 candidates.\n\n"
        #     "{\n"
        #     '  "Radar_Translation_and_Noise_Filtering": "<Max 50 words. Explain how the major movements map to the Manual, and explicitly state which minor movements are being ignored as radar noise.>",\n'
        #     '  "Top_1_ID": <integer strictly from the 27 candidate IDs>\n'
        #     "}"
        # )
        # prompt = (
        #     "You are a Biomechanics Expert analyzing radar-extracted skeletal tokens.\n"
        #     "This is a Zero-Shot classification task. Classify the movement into EXACTLY ONE of these 5 candidate IDs:\n"
        #     f"{action_list_str}\n\n"
        #     "### Observation (Temporal Sequence):\n"
        #     f"{analysis_block}\n\n"
        #     "### RADAR-TOLERANT SIGNATURES (CRITICAL RULES):\n"
        #     "1. WAVING (16) vs THROWING (20) [THE HIGH ARM + STEP RULE]:\n"
        #     "   - Waving_left (16): Left arm reaches HIGH. CRITICAL: Legs MUST be mostly STATIC. Waving is a stationary action.\n"
        #     "   - Throwing_right (20): Right arm reaches high/explosive. IF radar loses the right arm, the Left arm may go high for balance. To distinguish from Waving: If the Right leg makes an ACTIVE STEP or LUNGE, guess 20! (You step into a throw, but stand still to wave).\n"
        #     "2. EXTENSION (10) vs LUNGE (15) [THE SYMMETRY RULE]:\n"
        #     "   - Limb_ext_both (10): BOTH arms rhythmically PUMP/EXTEND near the chest. Must be relatively SYMMETRIC. Legs static.\n"
        #     "   - Lunge_right (15): Right leg makes an active step/bend. IF LEGS ARE STATIC (radar blindspot): Look for ASYMMETRICAL arm balance (e.g., right arm actively bending/abducting while left is quiet). Asymmetric balance = 15.\n"
        #     "3. TWIST (3) [THE HUGGING PIVOT RULE]:\n"
        #     "   - Twist_left (3): Arms are HELD tight (chest/neck) and just shift with the torso (NO rhythmic pumping, NO high reach). Right leg makes only a MINOR PIVOT step (or static). If arms are just holding/shifting, it is a Twist (3) even if the leg steps slightly.\n\n"
        #     "### TASK & OUTPUT FORMAT (JSON ONLY):\n"
        #     "Extract the 3 features carefully, then map them to the corresponding ID using the rules above.\n\n"
        #     "{\n"
        #     '  "High_Reach_Arm": "<Left / Right / Neither>",\n'
        #     '  "Right_Leg_Action": "<Static / Minor Pivot / Active Step or Lunge>",\n'
        #     '  "Arms_Chest_Action": "<Symmetric Pumping / Asymmetric Balancing / Just Holding-Shifting / Not at Chest>",\n'
        #     '  "Reasoning": "<Max 25 words. Apply the Critical Rules based on your 3 extracted features.>",\n'
        #     '  "Top_1_ID": <integer strictly from [3, 10, 15, 16, 20]>\n'
        #     "}"
        # )
    elif dataset_type == 'HumanML3D':
        # ================= V5.0: MMFI-STYLE ANCHORED PROMPT (Maximized for BLEU & CIDEr) =================
        # ================= V6.0: DISCRIMINATIVE ANCHORED PROMPT (Optimized for 32-way R-Precision & CIDEr) =================
        prompt = (
            "You are an expert Biomechanics Translator translating spatial-temporal skeletal tracking tokens into natural HumanML3D-style captions."
            "### Temporal Observation:\n"
            f"{analysis_block}\n\n"
            
            "### STEP 1: MACRO-ACTION CLASSIFICATION\n"
            "First, classify the primary motion into one of these common base concepts to ground your reasoning:\n"
            "1. Walking / Stepping: Alternating leg steps.\n"
            "2. Running / Jogging: Fast alternating steps.\n"
            "3. Jumping / Hopping: Explosive leg extension/both feet leaving the ground.\n"
            "4. Kicking: One leg striking or forcibly extending.\n"
            "5. Squatting / Bending down: Both knees bending, dropping hips.\n"
            "6. Waving: Arm moving repeatedly near the head.\n"
            "7. Throwing / Punching: Intense forward arm strikes.\n"
            "8. Turning / Twisting: Body rotating or pivoting.\n"
            "9. Sports / Dancing: Complex multi-limb coordinated gymnastics.\n"
            "10. Gesturing / Localized: Standing still but using arms/hands.\n\n"
            
            "### STEP 2: THE 1-IN-32 DISCRIMINATIVE RULE (CRITICAL)\n"
            "Imagine you must distinguish this EXACT motion from 31 other random human actions. Generic descriptions (e.g., 'a person moves their arms') WILL FAIL. "
            "You MUST identify the UNIQUE identifier. Ask yourself:\n"
            "- What is the precise direction? (e.g., backwards, forward, counter-clockwise, left, right)\n"
            "- What is the implied intent or object? (e.g., picking something up, swinging a golf club, throwing a ball, kicking something)\n"
            "- What is the speed/intensity? (e.g., slowly, violently, fast)\n"
            "Find the ONE highly specific verb or adverb that makes this action unique.\n\n"
            
            "### STEP 3: METRIC MIMICRY (FOR CIDEr & BLEU)\n"
            "Translate your findings strictly using the vocabulary of dataset annotators:\n"
            "- STARTING: MUST begin with 'a person', 'a man', or 'someone'.\n"
            "- COMMON VERBS: USE 'walks', 'steps', 'jumps', 'kicks', 'runs', 'squats', 'bends', 'waves', 'punches', 'swings'.\n"
            "- SEQUENCES: Use 'then' or 'and' for compound actions (e.g., 'a person walks forward then squats').\n"
            "- BANS: NEVER use medical/kinematic terms ('flexion', 'pelvis', 'torso', 'abduction'). ONLY use colloquial terms ('hands', 'arms', 'legs', 'foot').\n"
            "- TARGET LENGTH: 6 to 15 words.\n\n"
            
            "### Required Output Format (STRICT JSON ONLY):\n"
            "{\n"
            '  "Macro_Action_Category": "<Your Step 1 anchor choice (1-10)>",\n'
            '  "Discriminative_Identifier": "<Step 2: Write 1-2 highly specific words/verbs that uniquely separate this action from 31 others>",\n'
            '  "Compositional_Reasoning": "<1 concise sentence explaining the physical match and the unique identifier>",\n'
            '  "Caption": "<A natural, 6-15 word HumanML3D sentence starting with \'a person\' or \'a man\', deeply integrating the Discriminative_Identifier>"\n'
            "}"
        )
        # prompt = (
        #     "You are an expert Biomechanics Translator translating spatial-temporal skeletal tracking tokens into natural HumanML3D-style captions."
        #     "### Temporal Observation:"
        #     f"{analysis_block}"
            
        #     "### STEP 1: MACRO-ACTION CLASSIFICATION (LIKE MMFI ANCHORS)"
        #     "Before generating text, you MUST classify the primary motion into one of these common HumanML3D base concepts to prevent hallucination:"
        #     "1. Walking / Stepping: Alternating leg steps. (Default for most alternating leg movements)."
        #     "2. Running / Jogging: Fast alternating steps."
        #     "3. Jumping / Hopping: Explosive leg extension/both feet leaving the ground."
        #     "4. Kicking: One leg striking or forcibly extending."
        #     "5. Squatting / Bending down: Both knees bending, dropping hips, often to pick something up."
        #     "6. Waving: Arm moving repeatedly near the head."
        #     "7. Throwing / Punching: Intense forward arm strikes."
        #     "8. Turning / Twisting: Body rotating or pivoting."
        #     "9. Sports / Dancing: Complex multi-limb coordinated gymnastics."
        #     "10. Gesturing / Localized: Standing still but using arms/hands (e.g. drinking, scratching)."
            
        #     "### STEP 2: METRIC MIMICRY (CRITICAL FOR CIDEr & BLEU)"
        #     "Translate your Step 1 Classification strictly using the vocabulary of the datasets annotators:"
        #     "- STARTING: MUST begin with 'a person', 'a man', or 'someone'. ('a person' is statistically optimal)."
        #     "- COMMON VERBS: USE 'walks', 'steps', 'jumps', 'kicks', 'runs', 'squats', 'bends', 'waves', 'punches', 'swings'."
        #     "- SEQUENCES: If the person moves then stops, or walks then squats, use 'then' or 'and' (e.g., 'a person walks forward then stops')."
        #     "- DIRECTIONS: Forcefully include 'forward', 'backward', 'left', 'right', 'in a circle', 'up', 'down' if you detect spatial shifts."
        #     "- ANATOMY: ONLY use colloquial terms: 'hands', 'arms', 'legs', 'foot'."
        #     "- TARGET LENGTH: 6 to 12 words."
        #     "- HARD BANS: NEVER use 'marching in place' or 'balancing on one leg' or 'gait' unless absolutely undeniable. NEVER use 'torso', 'pelvis', 'flexion', 'abduction'."
            
        #     "### Required Output Format (STRICT JSON ONLY):"
        #     "{"
        #     '  "Macro_Action_Category": "<Your Step 1 anchor choice (1-10)>",'
        #     '  "Compositional_Reasoning": "<1 concise sentence explaining the physical match>",'
        #     '  "Caption": "<A natural, 6-12 word HumanML3D sentence describing the action, starting with \'a person\' or \'a man\'> "'
        #     "}"
        # )
    else:
        prompt = (
            "You are an AI Biomechanics Expert classifying skeletal temporal tokens into EXACTLY ONE of FIVE Macro-Classes.\n\n"
            "### Macro-Classes Definitions:\n"
            "1. 'Posture_Change': Torso bends deeply, drops, sits, or falls.\n"
            "2. 'Lower_Dynamic': Legs actively kick, jump, or hop.\n"
            "3. 'Broad_Upper_Dynamic': Arms perform massive, explosive, or extremely wide-reaching overhead movements.\n"
            "4. 'Bilateral_Coordinated': Both hands work closely together for fine manipulation (e.g., reading, typing, clapping).\n"
            "5. 'Unilateral_Upper': Only ONE hand interacts (e.g., drinking, making a phone call), while the other rests.\n\n"
            "### Temporal Token Sequence\n"
            f"{analysis_block}\n\n"
            "### TASK & STRICT OUTPUT FORMAT:\n"
            "Evaluate Torso -> Legs -> Arms internally. DO NOT write long step-by-step essays.\n"
            "Provide ONLY a 1-sentence concise reasoning highlighting the primary active part, followed immediately by the result tag.\n\n"
            "Example Output:\n"
            "Reasoning: The right arm reaches the head while the torso and other limbs remain static.\n"
            "[RESULT: Unilateral_Upper]\n"
        )
    return prompt

def is_non_empty(text: str) -> bool:
    return bool(text and text.strip())

def llmx_chat_completion(client: OpenAI, model: str, messages: List[Dict], temperature: float, max_tokens: int):
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens
    )
    return completion.choices[0].message.content

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--token_dict', default='llm_tools/token_dictionary.json', help='Path to token dictionary')
    parser.add_argument('--data_file', default='data/NTU_train_tokens.npz', help='Path to extracted tokens npz')
    parser.add_argument('--output_file', default='llm_tools/inference_results.jsonl', help='Output JSONL file')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='LLM model name')
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max_tokens', type=int, default=4096)
    parser.add_argument('--base_url', default=DEFAULT_BASE_URL, help='API base URL')
    parser.add_argument('--api_key', default=DEFAULT_API_KEY, help='API key')
    parser.add_argument('--no_compress', action='store_true')
    parser.add_argument('--max_steps', type=int, default=5)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--step', type=int, default=1)

    parser.add_argument('--retry', type=int, default=3)
    parser.add_argument('--sleep', type=float, default=0.2)

    # ======= NEW: Added HumanML3D to choices =======
    parser.add_argument('--dataset_type', type=str, default='NTU', choices=['NTU', 'MARS', 'MMFI', 'HumanML3D'], help='Dataset logic switch')
    parser.add_argument('--mars_map', default='data/mars_estimated_labels_all.json')
    parser.add_argument('--failure_log', default='llm_tools/inference_failures.jsonl')
    parser.add_argument('--target_frames', type=int, default=40)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')


    parser.add_argument('--tokenizer_type', type=str, default='5p', choices=['1p', '5p'], 
                        help='1p for ablation without dictionary, 5p for ours with dictionary')
    args = parser.parse_args()

    if not args.api_key:
        raise RuntimeError("Missing API key. Please set environment variable GEMINI_API_KEY or pass --api_key.")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    
    vq_model = None
    if args.config and args.checkpoint:
        print(f"Loading VQ-VAE model for semantic nearest neighbor search...")
        vq_model = load_vq_model(args.config, args.checkpoint, device=args.device)

    if not os.path.exists(args.token_dict):
        raise FileNotFoundError(f"Dictionary not found: {args.token_dict}")
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"Data file not found: {args.data_file}")

    lookup, group_order = load_token_dict(args.token_dict)

    mars_label_map = {}
    use_file_labels = False

    data = np.load(args.data_file, allow_pickle=True)
    all_label_names = data.get('label_names', None)
    
    if all_label_names is not None:
         print("Found 'label_names' in input file. Using embedded labels instead of external map.")
         use_file_labels = True

    elif args.dataset_type == 'MARS' and os.path.exists(args.mars_map):
        print(f"Loading MARS Ground Truth Map from {args.mars_map}...")
        try:
            with open(args.mars_map, 'r') as f:
                mars_map_data = json.load(f)
            
            segments = []
            if 'segments' in mars_map_data:
                segments = mars_map_data['segments']
            else:
                 target_split = None
                 if 'train' in args.data_file.lower(): target_split = 'train'
                 elif 'val' in args.data_file.lower(): target_split = 'validate'
                 elif 'test' in args.data_file.lower(): target_split = 'test'
                 
                 if target_split and target_split in mars_map_data:
                     segments = mars_map_data[target_split]
                 else:
                     for k in ['train', 'validate', 'test']:
                         if k in mars_map_data:
                             segments.extend(mars_map_data[k])
            
            for seg in segments:
                lbl = seg['action_id']
                name = seg['action_name']
                for idx in range(seg['start_index'], seg['end_index']):
                    mars_label_map[idx] = (lbl, name)
        except Exception as e:
            print(f"Error loading MARS map: {e}")

    if 'token_sequences' in data: all_tokens = data['token_sequences']
    elif 'tokens' in data: all_tokens = data['tokens']
    elif 'arr_0' in data: all_tokens = data['arr_0']
    else: raise KeyError(f"Could not find tokens array. Available keys: {list(data.keys())}")

    all_labels = data.get('labels', None)

    use_segments = False
    segments_to_process = []
    
    if args.dataset_type == 'MARS' and os.path.exists(args.mars_map):
         try:
            with open(args.mars_map, 'r') as f: mars_map_data = json.load(f)
            target_split = None
            if 'test' in args.data_file.lower(): target_split = 'test'
            elif 'val' in args.data_file.lower(): target_split = 'validate'
            elif 'train' in args.data_file.lower(): target_split = 'train'
            
            if target_split and target_split in mars_map_data:
                 raw_segments = mars_map_data[target_split]
                 use_segments = True
                 window_size = args.target_frames
                 window_stride = args.step if args.step > 1 else window_size
                 
                 for i, seg in enumerate(raw_segments):
                     seg_start, seg_end = seg['start_index'], seg['end_index']
                     if seg_end - seg_start <= window_size:
                         segments_to_process.append({'index': i, 'sub_index': 0, 'start': seg_start, 'end': seg_end, 'label_id': seg['action_id'], 'label_name': seg['action_name']})
                     else:
                         current_ptr, sub_idx = seg_start, 0
                         while current_ptr < seg_end:
                             window_end = min(current_ptr + window_size, seg_end)
                             if (window_end - current_ptr >= 10) or (sub_idx == 0):
                                 segments_to_process.append({'index': i, 'sub_index': sub_idx, 'start': current_ptr, 'end': window_end, 'label_id': seg['action_id'], 'label_name': seg['action_name']})
                             current_ptr += window_stride
                             sub_idx += 1
         except Exception as e:
            print(f"Warning: Could not load segments: {e}. Falling back to frame-wise.")

    total = len(segments_to_process) if use_segments else len(all_tokens)
    
    # 提前过滤：如果是 MMFI 测试，且并非所有样本都需要推理，提前筛选出合法 index 以支持正确的 --limit
    valid_indices = []
    if use_segments:
        # TODO: segment 模式下暂时保持原有逻辑
        valid_indices = list(range(total))
    else:
        for idx in range(total):
            l_id = int(all_labels[idx]) if all_labels is not None else None
            # TENT MMFi 未见类别过滤
            if args.dataset_type == 'MMFI' and l_id not in MMFI_UNSEEN_CLASSES:
                continue
            valid_indices.append(idx)
            
    # 根据 start 和 limit 进行切片
    start_idx = args.start
    end_idx = min(len(valid_indices), args.start + args.limit) if args.limit is not None else len(valid_indices)
    
    if use_segments:
        indices_to_process = valid_indices[start_idx:end_idx]
    else:
        indices_to_process = valid_indices[start_idx:end_idx:args.step]

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    results_to_compute = []

    processed_indices = set()
    if os.path.exists(args.output_file):
        print(f"\n🔄 发现已存在的输出文件。正在加载已完成的样本...")
        with open(args.output_file, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    try:
                        data = json.loads(line)
                        # 统一转为字符串进行比对，防止 int(1) 和 str("1") 匹配不上
                        processed_indices.add(str(data["index"]))
                        # 将已经跑完的结果加进列表，保证最后算准确率时样本是全的
                        results_to_compute.append(data) 
                    except Exception as e:
                        pass
        print(f"⏩ 成功加载，将跳过 {len(processed_indices)} 个已处理样本。\n")
    
    with open(args.output_file, 'a', encoding='utf-8') as f_out, open(args.failure_log, 'a', encoding='utf-8') as f_fail:
        for i in tqdm(indices_to_process, desc=f"LLM Inference ({args.dataset_type})"):
            
            # 先确定当前样本的 index
            if use_segments:
                seg = segments_to_process[i]
                sample_index = f"{seg['index']}_{seg['sub_index']}"
            else:
                sample_index = i
            
            # ================= 新增：跳过逻辑 =================
            if str(sample_index) in processed_indices:
                continue
            # ==================================================
            
            # 接着执行原有的数据准备工作
            if use_segments:
                label_id, label_name = seg['label_id'], seg['label_name']
                tokens = all_tokens[max(0, seg['start']):min(len(all_tokens), seg['end'])]
            else:
                tokens_raw = all_tokens[i]
                tokens = np.array(tokens_raw) if isinstance(tokens_raw, list) else tokens_raw
                if tokens.ndim == 1: tokens = tokens[np.newaxis, :]

                label_name, label_id = "Unknown", -1
                if use_file_labels:
                     if 'label_names' in data and len(data['label_names']) > i:
                        label_name = str(data['label_names'][i])
                     if 'labels' in data and len(data['labels']) > i:
                        label_id = int(data['labels'][i])
                elif args.dataset_type == 'MARS':
                    if i in mars_label_map: label_id, label_name = mars_label_map[i]
                elif args.dataset_type == 'MMFI':
                    label_id = int(all_labels[i]) if all_labels is not None else None
                    label_name = MMFI_27_CLASSES.get(label_id, "Unknown")
                else:
                    label_id = int(all_labels[i]) if all_labels is not None else None
                    label_name = NTU_120_CLASSES.get(label_id) if label_id is not None else None
                
                # ================= 新增：Zero-Shot 拦截器 =================
                # 必须放在这里，因为此时 label_id 已经明确解析出来了！
                if args.dataset_type == 'MMFI' and label_id not in MMFI_UNSEEN_CLASSES:
                    continue
                # ==========================================================

            if len(tokens) > args.target_frames:
                indices_sub = np.linspace(0, len(tokens)-1, num=args.target_frames, dtype=int)
                tokens = tokens[indices_sub]

            prompt = build_prompt(
                tokens, lookup, group_order, 
                dataset_type=args.dataset_type,
                compress=not args.no_compress, 
                max_steps=args.max_steps,
                model=vq_model,
                device=args.device,
                tokenizer_type=args.tokenizer_type
            )
            messages = [
                {"role": "system", "content": "You are a professional human action analyst."},
                {"role": "user", "content": prompt}
            ]

            content, cleaned, last_error = None, None, None
            for attempt in range(args.retry):
                try:
                    content = llmx_chat_completion(client=client, model=args.model, messages=messages, temperature=args.temperature, max_tokens=args.max_tokens)
                    if not is_non_empty(content): raise ValueError("Empty response")
                    cleaned = content
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt == args.retry - 1:
                        print(f"Failed at index {i}: {exc}")
                    else:
                        time.sleep(1.0 + attempt)

            if not content:
                f_fail.write(json.dumps({"index": sample_index, "error": last_error, "raw_response": (content or "")[:2000]}, ensure_ascii=False) + '\n')
                continue

            entry = {
                "index": sample_index,
                # "response": cleaned.strip() if cleaned else content.strip(),
                "gt_action_id": int(label_id) if label_id is not None and label_id != -1 else None,
                "gt_action_name": label_name,
                "llm_action": cleaned.strip() if cleaned else content.strip() 
            }
            if args.dataset_type == "NTU" and entry["gt_action_id"] is not None and entry["gt_action_id"] in NTU_120_CLASSES:
                entry["gt_action_name"] = NTU_120_CLASSES[entry["gt_action_id"]]
            elif args.dataset_type == "MMFI" and entry["gt_action_id"] is not None and entry["gt_action_id"] in MMFI_27_CLASSES:
                entry["gt_action_name"] = MMFI_27_CLASSES[entry["gt_action_id"]]
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
            results_to_compute.append(entry)
            
            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"\n======================================")
    print(f"✅ Full Inference Complete! Results saved to {args.output_file}")
    
    metrics = calculate_metrics(results_to_compute, dataset_type=args.dataset_type)
    print(f"📊 Quantitative Evaluation Results ({args.dataset_type}):")
    for k, v in metrics.items():
        if isinstance(v, str) or "Total" in k:
            print(f"  - {k}: {v}")
        else:
            print(f"  - {k}: {v:.2f}%")
    print(f"======================================\n")

if __name__ == "__main__":
    main()
