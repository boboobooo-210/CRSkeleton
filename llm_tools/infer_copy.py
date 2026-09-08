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

# ================= CONFIGURATION (aligned with batch_llm_annotator_gemini.py) =================
DEFAULT_API_KEY = os.getenv("GEMINI_API_KEY")
DEFAULT_BASE_URL = "https://reelxai.com/v1"
DEFAULT_MODEL = "gemini-2.5-flash"
# =============================================================================================

# Add current directory to path to find ntu_action_labels (optional)
import sys
import torch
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
# 基于 NTU-RGB+D (源域) 和 MMFi (目标域) 的严格语义交叉对比得出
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
# NTU
# ================= MACRO-ACTION ZERO-SHOT CONFIGURATION =================
EXCLUDED_NTU_ACTIONS = [
    50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60,
    106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 
    117, 118, 119, 120
]

# 终极物理宏观聚类 (94个单人动作基于“单双臂协同与幅度”分为 5 大超类)
MACRO_CLASSES = {
    'Unilateral_Upper': [1, 2, 3, 4, 7, 18, 19, 20, 21, 25, 28, 31, 32, 33, 37, 38, 41, 44, 45, 46, 47, 48, 61, 62, 63, 67, 68, 69, 70, 78, 79, 81, 85, 86, 93, 103, 105], # 单臂主导
    'Bilateral_Coordinated': [10, 11, 12, 13, 14, 15, 29, 30, 34, 39, 40, 64, 65, 66, 71, 72, 73, 74, 75, 76, 77, 82, 83, 84, 87, 88, 89, 90, 91, 96], # 双臂协同操作
    'Broad_Upper_Dynamic': [22, 23, 94, 95, 97, 98, 104], # 大范围挥舞/舒展
    'Lower_Dynamic': [24, 26, 27, 99, 100, 101, 102], # 腿部动态
    'Posture_Change': [5, 6, 8, 9, 16, 17, 35, 42, 43, 80, 92] # 躯干重心改变
}

def get_macro_class(action_id):
    for macro_name, ids in MACRO_CLASSES.items():
        if action_id in ids:
            return macro_name
    return "Unknown"
# =============================================================================

# 严格在 NTU 训练集中出现过的基础动作 (12类)
MMFI_SEEN_CLASSES = [0, 5, 11, 16, 17, 18, 19, 20, 21, 22, 25, 26]

# 雷达域独有的康复类复合/长尾动作 (15类)
MMFI_UNSEEN_CLASSES = [i for i in range(27) if i not in MMFI_SEEN_CLASSES]
# =============================================================================

def load_token_dict(dict_path: str) -> Tuple[Dict, List[str]]:
    with open(dict_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    lookup = {}
    if 'codebook_annotation' in data:
        for grp, tokens in data['codebook_annotation'].items():
            lookup[grp] = {}
            for tid, desc in tokens.items():
                lookup[grp][int(tid)] = desc
    else:
        for token in data.get('tokens', []):
            grp = token['group']
            tid = token['id']
            desc = token['description']
            lookup.setdefault(grp, {})[int(tid)] = desc

    meta = data.get('metadata', {})
    # IGNORING META GROUP_ORDER DUE TO MERGE BUG. STRICTLY ENFORCING NPZ TOKEN ORDER:
    group_order = ['Torso', 'Left_Upper_Limb', 'Right_Upper_Limb', 'Left_Lower_Limb', 'Right_Lower_Limb']

    return lookup, group_order


def load_vq_model(config_path, checkpoint_path, device='cuda'):
    if not (MODELS_AVAILABLE and os.path.exists(config_path) and os.path.exists(checkpoint_path)):
        return None
    
    try:
        cfg = cfg_from_yaml_file(config_path)
        # Assuming model class name is consistent or we use the import directly
        model = GCNSkeletonTokenizer_5p_bone_update(config=cfg.model)
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        state_dict = checkpoint.get('state_dict', checkpoint)
        # Remove 'module.' prefix if present (DDP)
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
    """
    Find the spatially closest annotated token in the codebook embedding space.
    """
    if model is None:
        return f"[Token {tid} Unknown]"
    
    # Map group name to model's naming convention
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
        codebook = model.semantic_codebooks.group_codebooks[model_group].embedding.data # (N, D)
        
        # Check boundary
        if tid >= codebook.size(0):
            return f"[Token {tid} OutOfBounds]"
            
        unknown_vec = codebook[tid].unsqueeze(0) # (1, D)
        
        # Get Known Token Vectors
        # lookup dictionary keys act as known IDs
        known_tids = [k for k in lookup.get(group_name, {}).keys()]
        if not known_tids:
            return f"[Token {tid} NoKnownTokens]"
            
        # Move indices to tensor
        known_indices = torch.tensor(known_tids, device=device, dtype=torch.long)
        known_vecs = codebook[known_indices] # (K, D)
        
        # Compute Distances: ||u - v||^2
        dists = torch.sum((unknown_vec - known_vecs)**2, dim=1)
        
        # Find Min
        min_idx = torch.argmin(dists).item()
        best_tid = known_tids[min_idx]
        
        original_desc = lookup[group_name][best_tid]
        
        # Return with a marker that it is an approximation
        return f"[Approx {tid}->{best_tid}] {original_desc}"
    except Exception as e:
        return f"[Token {tid} LookupError]"


import re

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
    """
    计算基于不同评估实验的指标：
    1. NTU Dataset: Top-1 Accuracy, Top-3 Accuracy
    2. MMFI Dataset: Seen Accuracy, Unseen Accuracy, H-Score
    """
    total = len(results)
    if total == 0:
        return {}

    if dataset_type == "NTU":
        macro_correct = 0
        total_valid = 0
        
        for res in results:
            gt_action_name = res.get('gt_action_name', "")
            raw_text = res.get('llm_action', "")
            
            # 1. 查找 Ground Truth 对应的 Action ID
            gt_idx = None
            for k, v in NTU_120_CLASSES.items():
                if v == gt_action_name:
                    gt_idx = k
                    break
                    
            if gt_idx is None or gt_idx in EXCLUDED_NTU_ACTIONS:
                continue # 跳过双人动作或无效动作
                
            total_valid += 1
            
            # 2. 获取 Ground Truth 的宏观类别
            gt_macro = get_macro_class(gt_idx)
            
            # 3. 从大模型输出中直接提取宏观类别预测
            pred_macro = "Unknown"
            import re
            # # 提取 Macro_Action: 后面的内容
            # match = re.search(r'Macro_Action:\s*(.*?)(?:\n|$)', raw_text)
            # 提取 [RESULT: xxx] 里面的内容
            match = re.search(r'\[RESULT:\s*(.*?)\]', raw_text)
            if match:
                pred_raw = match.group(1).strip().replace("'", "").replace("\"", "")
                # 模糊匹配容错
                for valid_macro in MACRO_CLASSES.keys():
                    if valid_macro.lower() in pred_raw.lower():
                        pred_macro = valid_macro
                        break
            
            # 4. 对比
            if gt_macro == pred_macro and gt_macro != "Unknown":
                macro_correct += 1
            else:
                # 【新增排障代码】：把所有错判的案例直接打在屏幕上，方便抓取规律
                if gt_macro != "Unknown":
                    print(f"❌ 误判 | 真实动作: {gt_action_name:25s} (应为 {gt_macro:20s}) | 模型瞎猜: {pred_macro}")

        return {
            "Total_Samples": total_valid,
            "Macro_Top_1_Accuracy": (macro_correct / max(1, total_valid)) * 100.0
        }
    # if dataset_type == "NTU":
    #     top1_correct = 0
    #     top3_correct = 0
    #     macro_correct = 0  # <--- 新增宏观计数器
        
    #     from sentence_transformers import SentenceTransformer, util
    #     import torch
        
    #     print("\nLoading local Sentence-Transformer model to evaluate NTU Top-K Accuracy...")
    #     try:
    #         embed_model = SentenceTransformer('all-MiniLM-L6-v2')
            
    #         # 只对 94 个单人动作进行 Embedding！
    #         valid_ntu_classes = {k: v for k, v in NTU_120_CLASSES.items() if k not in EXCLUDED_NTU_ACTIONS}
    #         class_texts = [v for k, v in sorted(valid_ntu_classes.items())]
    #         class_embeddings = embed_model.encode(class_texts, convert_to_tensor=True)
            
    #         for res in results:
    #             gt_text = res.get('gt_action_name', "")
    #             raw_text = res.get('llm_action', "")
                
    #             pred_text = raw_text
    #             match = re.search(r'Action_Hypothesis:\s*(.*?)(?:\n|$)', raw_text)
    #             if match:
    #                 pred_text = match.group(1).strip()
                
    #             pred_emb = embed_model.encode(pred_text, convert_to_tensor=True)
    #             cos_scores = util.cos_sim(pred_emb, class_embeddings)[0]
                
    #             top_results = torch.topk(cos_scores, k=3)
    #             top_indices = top_results.indices.cpu().tolist()
                
    #             gt_idx = None
    #             for k, v in NTU_120_CLASSES.items():
    #                 if v == gt_text:
    #                     gt_idx = k
    #                     break
                        
    #             top1_text = class_texts[top_indices[0]]
    #             top2_text = class_texts[top_indices[1]]
    #             top3_text = class_texts[top_indices[2]]
                
    #             if gt_text == top1_text:
    #                 top1_correct += 1
    #             if gt_text in [top1_text, top2_text, top3_text]:
    #                 top3_correct += 1
                
    #             # ================= 宏观准确率核对 =================
    #             # 找到预测文本对应的 Action ID
    #             top1_pred_idx = None
    #             for k, v in valid_ntu_classes.items():
    #                 if v == top1_text:
    #                     top1_pred_idx = k
    #                     break
                
    #             gt_macro = get_macro_class(gt_idx)
    #             pred_macro = get_macro_class(top1_pred_idx)
                
    #             if gt_macro == pred_macro and gt_macro != "Unknown":
    #                 macro_correct += 1

    #     except ImportError:
    #         print("❌ sentence-transformers not installed. Returning Exact String Matching instead for NTU.")
    #         for res in results:
    #             gt_text = res.get('gt_action_name', "").lower().strip()
    #             pred_text = res.get('llm_action', "").lower().strip()
    #             # Dummy string matching
    #             if gt_text in pred_text:
    #                 top1_correct += 1
    #                 top3_correct += 1
        
    #     return {
    #         "Total_Samples": total,
    #         "Fine_Top_1_Accuracy": (top1_correct / total) * 100.0,
    #         "Fine_Top_3_Accuracy": (top3_correct / total) * 100.0,
    #         "Macro_Top_1_Accuracy": (macro_correct / total) * 100.0 # <--- 输出宏观准确率
    #         }
    
    elif dataset_type == "MMFI":
        seen_total, seen_correct = 0, 0
        unseen_total, unseen_correct = 0, 0
        
        import json # 确保头部引入了 json
        
        for res in results:
            gt_id = res.get('gt_action_id', -1)
            raw_response = res.get('llm_action', "")
            
            # 尝试解析 LLM 返回的 JSON
            top1_pred_id = -1
            try:
                # 去除大模型可能生成的 Markdown 标记 (如 ```json ... ```)
                clean_json_str = raw_response.replace('```json', '').replace('```', '').strip()
                parsed_json = json.loads(clean_json_str)
                top1_pred_id = int(parsed_json.get("Top_1_ID", -1))
            except Exception as e:
                print(f"JSON Parse Error for response: {raw_response[:50]}...")
                pass
            
            # 严格比较 ID 
            is_correct = 1 if gt_id == top1_pred_id else 0
            
            if gt_id in MMFI_SEEN_CLASSES:
                seen_total += 1
                seen_correct += is_correct
            elif gt_id in MMFI_UNSEEN_CLASSES:
                unseen_total += 1
                unseen_correct += is_correct    
    # elif dataset_type == "MMFI":
    #     seen_total, seen_correct = 0, 0
    #     unseen_total, unseen_correct = 0, 0
        
    #     for res in results:
    #         gt_id = res.get('gt_action_id', -1)
    #         gt_text = MMFI_27_CLASSES.get(gt_id, "").lower().strip().replace('_', ' ')
    #         pred_text = res.get('llm_action', "").lower().strip()
            
    #         # Simple Exact/Sub-string match for MMFI
    #         is_correct = 1 if gt_text in pred_text or pred_text in gt_text else 0
            
    #         if gt_id in MMFI_SEEN_CLASSES:
    #             seen_total += 1
    #             seen_correct += is_correct
    #         elif gt_id in MMFI_UNSEEN_CLASSES:
    #             unseen_total += 1
    #             unseen_correct += is_correct
                
        seen_acc = (seen_correct / max(seen_total, 1)) * 100.0
        unseen_acc = (unseen_correct / max(unseen_total, 1)) * 100.0
        
        # H-Score (Harmonic Mean of Seen and Unseen)
        if seen_acc + unseen_acc == 0:
            h_score = 0.0
        else:
            h_score = 2 * (seen_acc * unseen_acc) / (seen_acc + unseen_acc)
            
        return {
            "Total_Samples": total,
            "Seen_Accuracy": seen_acc,
            "Unseen_Accuracy": unseen_acc,
            "H_Score": h_score
        }

    return {}


def smooth_temporal_tokens(tokens: np.ndarray, window: int = 5) -> np.ndarray:
    """
    Apply a sliding window mode filter to discrete tokens to eliminate single-frame 
    or short-duration jitters/snaps (e.g., jumping to a lunge token for 1 frame).
    Tokens shape: (T, num_parts)
    """
    if len(tokens) < window:
        return tokens
        
    pad_len = window // 2
    # Pad the beginning and end by repeating the edge values
    padded = np.pad(tokens, ((pad_len, pad_len), (0, 0)), mode='edge')
    smoothed = np.zeros_like(tokens)
    
    for t in range(tokens.shape[0]):
        win = padded[t : t + window, :]
        for p in range(tokens.shape[1]):
            # Get the most frequent token in the current window for part p
            vals, counts = np.unique(win[:, p], return_counts=True)
            smoothed[t, p] = vals[np.argmax(counts)]
            
    return smoothed


def compress_sequence(tokens: np.ndarray, max_steps: int = 12):
    if len(tokens) == 0:
        return []

    unique_states = []
    last_state = None
    for t in range(tokens.shape[0]):
        current_state = tokens[t]
        if last_state is None or not np.array_equal(current_state, last_state):
            unique_states.append((t, current_state.copy()))
            last_state = current_state.copy()

    if max_steps is not None and len(unique_states) > max_steps:
        ids = np.linspace(0, len(unique_states) - 1, max_steps, dtype=int)
        unique_states = [unique_states[i] for i in ids]

    return unique_states



# Enhanced Knowledge Base for MARS Actions
# Providing discriminative anatomical criteria to solve confusion (e.g., Squat vs Lunge).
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

def build_prompt(tokens: np.ndarray, lookup: Dict, group_order: List[str], dataset_type: str = 'NTU', compress: bool = True, max_steps: int = 12, model=None, device='cuda') -> str:
    # --- Step 0: Temporal Smoothing (Crucial for filtering single-frame quantization snaps) ---
    smoothed_tokens = smooth_temporal_tokens(tokens, window=11)
    
    # Scheme A: Sequential Text Smoothing
    # Group consecutive frames with identical or highly similar descriptions
    
    # 1. Expand all frames first
    full_frames = []
    for t in range(smoothed_tokens.shape[0]):
        current_state_desc = {}
        for part_idx, part_name in enumerate(group_order):
            if part_idx < len(smoothed_tokens[t]):
                tid = int(smoothed_tokens[t][part_idx])
                desc = lookup.get(part_name, {}).get(tid, "posture unknown")
                # If description is missing or posture unknown, try nearest neighbor
                if "unknown" in desc.lower() or "missing" in desc.lower():
                    if model is not None:
                         desc = find_nearest_annotated_token(tid, part_name, model, lookup, device)
                    else:
                         desc = f"[Description Missing for Token {tid}]"
                current_state_desc[part_name] = desc
        full_frames.append(current_state_desc)

    # 2. Merge consecutive identical MACRO states (基于 Zone 而不是全文精确匹配)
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
            # 提取当前帧的 Zone 签名
            current_zone_sig = get_zones_signature(full_frames[t], group_order)
            
            # 💡 核心改动：只要这5个部位所在的 Zone 没变，我们就当它是同一个静态动作段，忽略角度度数的微小抖动！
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

        # 3. Format the text
        # 找出整个序列中完全没有发生状态改变的“静止部位”
        static_parts = set()
        for part in group_order:
            first_val = merged_segments[0]['desc'].get(part, "")
            # 如果该部位在所有时间段内的描述都和第一帧一模一样，说明它没参与动作
            if all(seg['desc'].get(part, "") == first_val for seg in merged_segments):
                static_parts.add(part)
        
        # 防御性逻辑：如果所有部位都是静止的（极其罕见的纯静态视频），则不执行过滤
        if len(static_parts) == len(group_order):
            static_parts = set()

        lines = []
        for seg in merged_segments:
            duration_str = f"Time {seg['start']}" if seg['start'] == seg['end'] else f"Time {seg['start']}-{seg['end']}"
            part_lines = []
            for part in group_order:
                # 💡 核心：如果该部位是静止的，直接跳过，不消耗 Token，不干扰大模型！
                if part in static_parts:
                    continue 
                
                val = seg['desc'].get(part, "N/A")
                val = val.replace("The provided visual data for the ", "").replace(" consists of...", "")
                # 进一步压缩单条文本长度 (从150压缩到100)
                if len(val) > 100:
                    val = val[:97] + "..."
                part_lines.append(f"  - {part}: {val}")
            
            lines.append(f"[{duration_str}]:\n" + "\n".join(part_lines))
        
        analysis_block = "\n".join(lines)
        
        # 在提示词末尾补一句提示，告诉模型哪些部位被折叠了
        if static_parts:
            hidden_str = ", ".join(static_parts)
            analysis_block += f"\n\n*(Note: {hidden_str} remained completely static throughout the sequence and are hidden for brevity.)*"
            
        print(f"DEBUG: Prompt Analysis Block Length: {len(analysis_block)} chars. Muted Parts: {len(static_parts)}")

        # lines = []
        # for seg in merged_segments:
        #     duration_str = f"Time {seg['start']}" if seg['start'] == seg['end'] else f"Time {seg['start']}-{seg['end']}"
            
        #     # Format body parts clearly
        #     part_lines = []
        #     for part in group_order:
        #         val = seg['desc'].get(part, "N/A")
        #         # Clean up the text: remove 'The provided visual data...' boilerplate if present
        #         val = val.replace("The provided visual data for the ", "").replace(" consists of...", "")
        #         # Truncate to first 150 chars to keep prompt size manageable
        #         if len(val) > 150:
        #             val = val[:147] + "..."
        #         part_lines.append(f"  - {part}: {val}")
            
        #     lines.append(f"[{duration_str}]:\n" + "\n".join(part_lines))
        
        # analysis_block = "\n".join(lines)
        # print(f"DEBUG: Generated Prompt Analysis Block Length: {len(analysis_block)} chars. Segments: {len(merged_segments)}")
    
    if dataset_type == 'MARS':
        # MARS Specific Prompt with Definitions
        definition_list = "\n".join([f"- ID {k}: {v}" for k, v in MARS_DEFINITIONS.items()])
        prompt = (
            "You are a Biomechanics Expert providing high-quality Ground Truth annotations for a Machine Learning dataset (AAAI/CVPR style).\n"
            "### Task\n"
            "Analyze the temporal skeletal motion data to classify the rehabilitation exercise and generate a technical description.\n\n"
            "### Reference: Action Definitions\n"
            f"{definition_list}\n\n"
            "### Observation (Temporal Sequence)\n"
            f"{analysis_block}\n\n"
            "### Description Guidelines (AAAI/Transactions Style)\n"
            "1. **Tone**: Objective, precise, and academic. Avoid conversational phrases.\n"
            "2. **Structure & Chronological Flow (CRITICAL)**: \n"
            "   - **Overview Statement**: Detail the primary macroscopic action (e.g. 'A Lunge transitioning into a Squat'). Do NOT miss full-body participation.\n"
            "   - **Phase Breakdown**: If an action transitions from one distinct phase to another (e.g., a right leg lunge followed by a bilateral squat, or sit-to-stand), explicitly divide the description into sequential chronological phases. Do not blend distinct phases into one generic motion.\n"
            "3. **Symmetry & Bilateral Coordination (SQUAT LOGIC)**:\n"
            "   - **Squat Heuristic**: If ONE leg clearly indicates a 'knee flexion' or 'squat-like bending' and the OTHER leg is vaguely described, static, or similarly bending, you MUST intelligently interpret this as a synchronous **Squat** (both legs sharing weight), rather than complaining that 'the left leg state is unknown' or 'uncoordinated'.\n"
            "   - If both upper/lower limbs exhibit similar movement themes, state 'symmetrical bilateral movement' instead of analyzing them in isolation.\n"
            "4. **Kinematic Accuracy & Ambiguity Resolution (Lunge vs. Squat vs. Raise)**: \n"
            "   - **GROUNDING RULE**: Assume feet are grounded unless specifically described as actively lifted/suspended in the air.\n"
            "   - **Squat vs. Lunge Boundary**: Recognize that the boundary between them can be fuzzy. A **Squat** is a symmetric, side-by-side stance lowering. A **Lunge** is an asymmetric, staggered stance lowering. If the movement involves an asymmetric stepping/staggered motion, describe it as a Lunge. If it's a synchronous, in-place lowering, describe it as a Squat. If the boundary is highly ambiguous, you can describe it as an 'asymmetric lower body flexion' or note the transition.\n"
            "   - **Lunge Laterality Trick (CRITICAL)**: In a real Lunge, *both* knees often bend (front knee weight-bearing, back knee lowering). If data is noisy and only captures one knee bending (e.g., right leg), DO NOT blindly misclassify the side (e.g., falsely calling it a 'Right Lunge' while ignoring the left leg's forward step). The lunging side is defined by the primary forward-stepping or weight-bearing leg. Deduce the holistic movement.\n"
            "   - A **'Leg Raise / Extension'** occurs when one leg is ACTIVELY LIFTED in the air and extended forward/upward, distinct from grounded bending.\n"
            "5. **Laterality Consistency (Left vs. Right)**: Be precise. If a Left Lunge occurs, followed by a Right Lunge, state the transition clearly.\n"
            "6. **What NOT to do (Anti-Noise & Denoising Constraint)**: \n"
            "   - **HEAL MISSING DATA**: Do exactly what an expert biomechanist does: if 3 limbs indicate a coherent full-body action (like a squat), assume the 4th limb is participating even if its tokens are noisy or vague. *DO NOT write 'the left leg is inconsistently described'.*\n"
            "   - **IGNORE MICRO-JITTERS**: Treat isolated 1-2 frame anomalies (random knee bends during an arm raise) as sensor noise.\n"
            "   - **AVOID GENERIC FILLERS**: Do not use phrases like 'compensatory role', 'varied movements', or exact time stamps ('At Time 4...').\n"
            "7. **Terminology**: Use terms like 'bilateral symmetry', 'unilateral', 'flexion/extension', 'abduction/adduction'.\n"
            "8. **Length**: 4-6 concise sentences (approx. 80-120 words).\n\n"
            "### Required Output Format (JSON Only)\n"
            "{\n"
            '  "Technical_Description": "<The objective chronology describing the event, avoiding simple single-word labels, highlighting process over time>"\n'
            "}"
        )
    elif dataset_type == 'MMFI':
        action_list_str = "\n".join([f"ID {k}: {v}" for k, v in MMFI_27_CLASSES.items()])
        prompt = (
            "You are a Biomechanics Expert analyzing radar-extracted skeletal tokens.\n"
            "Based on the following temporal sequence of 5-part body descriptions, classify the human action.\n\n"
            "### Allowed Action Categories (Choose EXACTLY from this list):\n"
            f"{action_list_str}\n\n"
            "### Observation (Temporal Sequence):\n"
            f"{analysis_block}\n\n"
            "### Required Output Format (STRICT JSON ONLY, NO MARKDOWN):\n"
            "{\n"
            '  "Reasoning": "Briefly explain the biomechanical logic and transition of poses.",\n'
            '  "Top_1_ID": <integer>, \n'
            '  "Top_2_ID": <integer>, \n'
            '  "Top_3_ID": <integer> \n'
            "}"
        )
    # else:
    #     # Default / NTU Prompt (Closed-Set Zero-Shot for 94 Single-Person Classes)
    #     valid_classes = {k: v for k, v in NTU_120_CLASSES.items() if k not in EXCLUDED_NTU_ACTIONS}
    #     if valid_classes:
    #         ntu_list_str = ", ".join([f"'{v}'" for k, v in valid_classes.items()])
    #     else:
    #         ntu_list_str = "daily living activities, medical conditions, and sports."

    #     prompt = (
    #         "You are an AI computer vision expert analyzing human skeletons.\n"
    #         "Analyze the temporal token sequence of 5 body parts to classify the human action.\n"
    #         "**Context**: The subject is performing a SINGLE-PERSON action from a predefined list of 94 categories.\n"
    #         f"**Candidate Actions**: [{ntu_list_str}]\n\n"
    #         "### Temporal Token Sequence\n"
    #         f"{analysis_block}\n\n"
    #         "### CRITICAL REASONING GUIDELINES FOR LONG SEQUENCES (READ CAREFULLY):\n"
    #         "1. **ISOLATE THE CLIMAX PHASE**: Human actions in this dataset are long sequences containing a 'preparation', a 'climax' (the core action), and a 'retraction/return to rest'. DO NOT get confused by the initial standing/sitting state. Skim the sequence and identify the **Time segment where the most extreme or distinct [Zone] transition occurs**—this is your Climax.\n"
    #         "2. **FOUR MACRO-KINEMATIC QUADRANTS**: Base your final classification entirely on what happens during the Climax Phase:\n"
    #         "   - *Quadrant A (Elevated)*: Do the hands move upward into the `[Zone: Head/Face]` or `Overhead`? (Examples: cheer up, drink water, brush hair, throw).\n"
    #         "   - *Quadrant B (Mid-Frontal)*: Do the hands stay low, interacting within `[Zone: Chest/Belly/Waist]`? (Examples: read, type, rub hands).\n"
    #         "   - *Quadrant C (Lower Dynamic)*: Are the upper limbs static while the legs kick or jump?\n"
    #         "   - *Quadrant D (Posture Change)*: Does the Torso bend deeply or drop height? (Examples: squat, sit down, pick up).\n"
    #         "3. **FILTER OUT JITTER**: Ignore micro-fluctuations (e.g., 30 deg changing to 45 deg) if the `[Zone]` tag remains identical. That is merely sensor noise during a static hold.\n"
    #         "4. **NO INVISIBLE OBJECTS**: Infer the action solely by matching the Climax [Zone] trajectory to the physically most logical Candidate Action.\n\n"
    #         "### Required Output Format (Strict Text Block)\n"
    #         "Action_Hypothesis: <Select EXACTLY ONE action name from the 'Candidate Actions' list provided above.>\n"
    #         "Active_Parts: <List the moving parts during the Climax>\n"
    #         "Reasoning: <Identify the Time segment of the Climax. State its Macro-Quadrant. Briefly explain why this maps to your chosen hypothesis.>\n"
    #     )
    else:
        # 基于 5 大超类的极简省Token提示词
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

# def build_prompt(tokens: np.ndarray, lookup: Dict, group_order: List[str], dataset_type: str = 'NTU', compress: bool = True, max_steps: int = 12, model=None, device='cuda') -> str:
#     # --- Step 0: Temporal Smoothing (Crucial for filtering single-frame quantization snaps) ---
#     smoothed_tokens = smooth_temporal_tokens(tokens, window=11)
    
#     # Scheme A: Sequential Text Smoothing
#     # Group consecutive frames with identical or highly similar descriptions
    
#     # 1. Expand all frames first
#     full_frames = []
#     for t in range(smoothed_tokens.shape[0]):
#         current_state_desc = {}
#         for part_idx, part_name in enumerate(group_order):
#             if part_idx < len(smoothed_tokens[t]):
#                 tid = int(smoothed_tokens[t][part_idx])
#                 desc = lookup.get(part_name, {}).get(tid, "posture unknown")
#                 # If description is missing or posture unknown, try nearest neighbor
#                 if "unknown" in desc.lower() or "missing" in desc.lower():
#                     if model is not None:
#                          desc = find_nearest_annotated_token(tid, part_name, model, lookup, device)
#                     else:
#                          desc = f"[Description Missing for Token {tid}]"
#                 current_state_desc[part_name] = desc
#         full_frames.append(current_state_desc)

#     # 2. Merge consecutive identical states
#     merged_segments = []
#     if not full_frames:
#         analysis_block = "No data."
#     else:
#         current_segment = {
#             'start': 0,
#             'end': 0,
#             'desc': full_frames[0]
#         }
        
#         for t in range(1, len(full_frames)):
#             # Check if state is identical to previous (simple equality check on descriptions)
#             # In a real scenario, we might use embedding similarity, but exact string match is safer for tokens
#             is_same = (full_frames[t] == current_segment['desc'])
            
#             if is_same:
#                 current_segment['end'] = t
#             else:
#                 merged_segments.append(current_segment)
#                 current_segment = {
#                     'start': t,
#                     'end': t,
#                     'desc': full_frames[t]
#                 }
#         merged_segments.append(current_segment)

#         # 3. Format the text
#         lines = []
#         for seg in merged_segments:
#             duration_str = f"Time {seg['start']}" if seg['start'] == seg['end'] else f"Time {seg['start']}-{seg['end']}"
            
#             # Format body parts clearly
#             part_lines = []
#             for part in group_order:
#                 val = seg['desc'].get(part, "N/A")
#                 # Clean up the text: remove 'The provided visual data...' boilerplate if present
#                 val = val.replace("The provided visual data for the ", "").replace(" consists of...", "")
#                 # Truncate to first 150 chars to keep prompt size manageable
#                 if len(val) > 150:
#                     val = val[:147] + "..."
#                 part_lines.append(f"  - {part}: {val}")
            
#             lines.append(f"[{duration_str}]:\n" + "\n".join(part_lines))
        
#         analysis_block = "\n".join(lines)
#         print(f"DEBUG: Generated Prompt Analysis Block Length: {len(analysis_block)} chars. Segments: {len(merged_segments)}")
    
#     if dataset_type == 'MARS':
#         # MARS Specific Prompt with Definitions
#         definition_list = "\n".join([f"- ID {k}: {v}" for k, v in MARS_DEFINITIONS.items()])
#         prompt = (
#             "You are a Biomechanics Expert providing high-quality Ground Truth annotations for a Machine Learning dataset (AAAI/CVPR style).\n"
#             "### Task\n"
#             "Analyze the temporal skeletal motion data to classify the rehabilitation exercise and generate a technical description.\n\n"
#             "### Reference: Action Definitions\n"
#             f"{definition_list}\n\n"
#             "### Observation (Temporal Sequence)\n"
#             f"{analysis_block}\n\n"
#             "### Description Guidelines (AAAI/Transactions Style)\n"
#             "1. **Tone**: Objective, precise, and academic. Avoid conversational phrases.\n"
#             "2. **Structure & Chronological Flow (CRITICAL)**: \n"
#             "   - **Overview Statement**: Detail the primary macroscopic action (e.g. 'A Lunge transitioning into a Squat'). Do NOT miss full-body participation.\n"
#             "   - **Phase Breakdown**: If an action transitions from one distinct phase to another (e.g., a right leg lunge followed by a bilateral squat, or sit-to-stand), explicitly divide the description into sequential chronological phases. Do not blend distinct phases into one generic motion.\n"
#             "3. **Symmetry & Bilateral Coordination (SQUAT LOGIC)**:\n"
#             "   - **Squat Heuristic**: If ONE leg clearly indicates a 'knee flexion' or 'squat-like bending' and the OTHER leg is vaguely described, static, or similarly bending, you MUST intelligently interpret this as a synchronous **Squat** (both legs sharing weight), rather than complaining that 'the left leg state is unknown' or 'uncoordinated'.\n"
#             "   - If both upper/lower limbs exhibit similar movement themes, state 'symmetrical bilateral movement' instead of analyzing them in isolation.\n"
#             "4. **Kinematic Accuracy & Ambiguity Resolution (Lunge vs. Squat vs. Raise)**: \n"
#             "   - **GROUNDING RULE**: Assume feet are grounded unless specifically described as actively lifted/suspended in the air.\n"
#             "   - **Squat vs. Lunge Boundary**: Recognize that the boundary between them can be fuzzy. A **Squat** is a symmetric, side-by-side stance lowering. A **Lunge** is an asymmetric, staggered stance lowering. If the movement involves an asymmetric stepping/staggered motion, describe it as a Lunge. If it's a synchronous, in-place lowering, describe it as a Squat. If the boundary is highly ambiguous, you can describe it as an 'asymmetric lower body flexion' or note the transition.\n"
#             "   - **Lunge Laterality Trick (CRITICAL)**: In a real Lunge, *both* knees often bend (front knee weight-bearing, back knee lowering). If data is noisy and only captures one knee bending (e.g., right leg), DO NOT blindly misclassify the side (e.g., falsely calling it a 'Right Lunge' while ignoring the left leg's forward step). The lunging side is defined by the primary forward-stepping or weight-bearing leg. Deduce the holistic movement.\n"
#             "   - A **'Leg Raise / Extension'** occurs when one leg is ACTIVELY LIFTED in the air and extended forward/upward, distinct from grounded bending.\n"
#             "5. **Laterality Consistency (Left vs. Right)**: Be precise. If a Left Lunge occurs, followed by a Right Lunge, state the transition clearly.\n"
#             "6. **What NOT to do (Anti-Noise & Denoising Constraint)**: \n"
#             "   - **HEAL MISSING DATA**: Do exactly what an expert biomechanist does: if 3 limbs indicate a coherent full-body action (like a squat), assume the 4th limb is participating even if its tokens are noisy or vague. *DO NOT write 'the left leg is inconsistently described'.*\n"
#             "   - **IGNORE MICRO-JITTERS**: Treat isolated 1-2 frame anomalies (random knee bends during an arm raise) as sensor noise.\n"
#             "   - **AVOID GENERIC FILLERS**: Do not use phrases like 'compensatory role', 'varied movements', or exact time stamps ('At Time 4...').\n"
#             "7. **Terminology**: Use terms like 'bilateral symmetry', 'unilateral', 'flexion/extension', 'abduction/adduction'.\n"
#             "8. **Length**: 4-6 concise sentences (approx. 80-120 words).\n\n"
#             "### Required Output Format (JSON Only)\n"
#             "{\n"
#             '  "Technical_Description": "<The objective chronology describing the event, avoiding simple single-word labels, highlighting process over time>"\n'
#             "}"
#         )
#     elif dataset_type == 'MMFI':
#         action_list_str = "\n".join([f"ID {k}: {v}" for k, v in MMFI_27_CLASSES.items()])
#         prompt = (
#             "You are a Biomechanics Expert analyzing radar-extracted skeletal tokens.\n"
#             "Based on the following temporal sequence of 5-part body descriptions, classify the human action.\n\n"
#             "### Allowed Action Categories (Choose EXACTLY from this list):\n"
#             f"{action_list_str}\n\n"
#             "### Observation (Temporal Sequence):\n"
#             f"{analysis_block}\n\n"
#             "### Required Output Format (STRICT JSON ONLY, NO MARKDOWN):\n"
#             "{\n"
#             '  "Reasoning": "Briefly explain the biomechanical logic and transition of poses.",\n'
#             '  "Top_1_ID": <integer>, \n'
#             '  "Top_2_ID": <integer>, \n'
#             '  "Top_3_ID": <integer> \n'
#             "}"
#         )
#     else:
#         # Default / NTU Prompt (Closed-Set Zero-Shot for 94 Single-Person Classes)
        
#         # 只把过滤后的 94 个动作喂给大模型
#         valid_classes = {k: v for k, v in NTU_120_CLASSES.items() if k not in EXCLUDED_NTU_ACTIONS}
#         if valid_classes:
#             ntu_list_str = ", ".join([f"'{v}'" for k, v in valid_classes.items()])
#         else:
#             ntu_list_str = "daily living activities, medical conditions, and sports."

#         prompt = (
#             "You are an AI computer vision expert analyzing human skeletons.\n"
#             "Analyze the temporal token sequence of 5 body parts to classify the human action.\n"
#             "**Context**: The subject is performing a SINGLE-PERSON action from a predefined list of 94 categories.\n"
#             f"**Candidate Actions**: [{ntu_list_str}]\n\n"
#             "### Temporal Token Sequence\n"
#             f"{analysis_block}\n\n"
#             "### CRITICAL REASONING GUIDELINES (READ CAREFULLY):\n"
#             "1. **FOCUS ON MACRO-TRAJECTORY ([Zone: XXX])**: The descriptions contain high-frequency noise and micro-fluctuations in joint angles (e.g., shifting from 30 to 45 degrees). DO NOT over-interpret these as dynamic actions. Your PRIMARY focus must be the `[Zone: ...]` tags. A macro-action is defined by how the hands move between Zones (e.g., from [Zone: Belly/Waist] to [Zone: Head/Face]).\n"
#             "2. **IGNORE SENSOR JITTER**: If a limb oscillates slightly (e.g., bending and unbending 15-30 degrees) but remains in the same `[Zone]`, treat it as a STATIC hold, not a cyclic movement.\n"
#             "3. **LOWER BODY CONTEXT**: If the lower limbs are held in a deeply flexed state (hips ~90 degrees), assume the subject is SITTING. If extended, they are STANDING.\n"
#             "4. **NO INVISIBLE OBJECTS**: Since this is pure skeletal data, you must infer interactions based on wrist/hand positioning (e.g., hands held stably in front of the chest often imply holding a book/phone).\n\n"
#             "### Required Output Format (Strict Text Block)\n"
#             "Action_Hypothesis: <Select EXACTLY ONE action name from the 'Candidate Actions' list provided above.>\n"
#             "Active_Parts: <List the moving parts>\n"
#             "Reasoning: <Briefly explain the macro-kinematic trajectory based on the [Zone] transitions.>\n"
#         )
#     return prompt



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


def infer_sequence_with_llm(
    tokens: np.ndarray,
    lookup: Dict,
    group_order: List[str],
    client: OpenAI,
    model: str,
    temperature: float,
    max_tokens: int,
    retry: int = 3,
    sleep: float = 0.2,
    dataset_type: str = 'NTU',
    vq_model=None,
    device='cuda'
) -> str:
    if isinstance(tokens, list):
        tokens = np.array(tokens)
    if tokens.ndim == 1:
        tokens = tokens[np.newaxis, :]

    prompt = build_prompt(tokens, lookup, group_order, dataset_type=dataset_type, model=vq_model, device=device)
    messages = [
        {"role": "system", "content": "You are a professional human action analyst. You prioritize long-term macro movement flows and completely ignore single-frame jitter or physical contradictions in the text data."},
        {"role": "user", "content": prompt}
    ]

    content = None
    cleaned = None
    for attempt in range(retry):
        try:
            content = llmx_chat_completion(
                client=client,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            if not is_non_empty(content):
                raise ValueError("Empty response")
            cleaned = content
            break
        except Exception as exc:
            if attempt == retry - 1:
                raise RuntimeError(f"LLM inference failed: {exc}")
            messages.append({
                "role": "user",
                "content": "Please follow the required output format exactly: Action line first, then a single concise Summary paragraph. No markdown."
            })
            time.sleep(1.0 + attempt)

    if sleep > 0:
        time.sleep(sleep)
    return cleaned.strip() if cleaned else (content or "").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--token_dict', default='llm_tools/token_dictionary.json', help='Path to token dictionary')
    parser.add_argument('--data_file', default='data/NTU_train_tokens.npz', help='Path to extracted tokens npz')
    parser.add_argument('--output_file', default='llm_tools/inference_results.jsonl', help='Output JSONL file')
    parser.add_argument('--model', default=DEFAULT_MODEL, help='LLM model name')
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--max_tokens', type=int, default=4096)
    parser.add_argument('--base_url', default=DEFAULT_BASE_URL, help='API base URL')
    parser.add_argument('--api_key', default=DEFAULT_API_KEY, help='API key (or set GEMINI_API_KEY)')
    parser.add_argument('--no_compress', action='store_true', help='Disable key-frame compression')
    parser.add_argument('--max_steps', type=int, default=5, help='Max key frames when compression enabled')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--step', type=int, default=1, help='Step size for sampling (downsampling)')
    parser.add_argument('--retry', type=int, default=3)
    parser.add_argument('--sleep', type=float, default=0.2)
    parser.add_argument('--dataset_type', type=str, default='NTU', choices=['NTU', 'MARS'], help='Dataset logic switch')
    parser.add_argument('--mars_map', default='data/mars_estimated_labels_all.json', help='Path to MARS ground truth map')
    parser.add_argument('--failure_log', default='llm_tools/inference_failures.jsonl', help='Failure log JSONL')
    parser.add_argument('--target_frames', type=int, default=40, help='Target number of frames to sample per clip')
    parser.add_argument('--config', type=str, default=None, help='Model config file for VQ-VAE (optional)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Model checkpoint for VQ-VAE (optional)')
    parser.add_argument('--device', type=str, default='cuda', help='Device for VQ-VAE model')
    args = parser.parse_args()

    if not args.api_key:
        raise RuntimeError("Missing API key. Please set environment variable GEMINI_API_KEY or pass --api_key.")

    client = OpenAI(api_key=args.api_key, base_url=args.base_url)
    
    # Load VQ-VAE Model if provided
    vq_model = None
    if args.config and args.checkpoint:
        print(f"Loading VQ-VAE model for semantic nearest neighbor search...")
        vq_model = load_vq_model(args.config, args.checkpoint, device=args.device)

    if not os.path.exists(args.token_dict):
        raise FileNotFoundError(f"Dictionary not found: {args.token_dict}")
    if not os.path.exists(args.data_file):
        raise FileNotFoundError(f"Data file not found: {args.data_file}")

    lookup, group_order = load_token_dict(args.token_dict)

    # Load and map MARS Labels if needed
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
            
            # Use 'train'/'validate'/'test' or raw segments
            segments = []
            if 'segments' in mars_map_data:
                segments = mars_map_data['segments']
            else:
                 # Auto-select split based on filename
                 target_split = None
                 if 'train' in args.data_file.lower():
                     target_split = 'train'
                 elif 'val' in args.data_file.lower():
                     target_split = 'validate'
                 elif 'test' in args.data_file.lower():
                     target_split = 'test'
                 
                 if target_split and target_split in mars_map_data:
                     print(f"Auto-detected split '{target_split}' from filename.")
                     segments = mars_map_data[target_split]
                 else:
                     print("Warning: Could not auto-detect split. Loading ALL splits (may cause overlap issues).")
                     # Fallback: Flatten splits
                     for k in ['train', 'validate', 'test']:
                         if k in mars_map_data:
                             segments.extend(mars_map_data[k])
            
            # Build index -> label map
            for seg in segments:
                lbl = seg['action_id']
                name = seg['action_name']
                # Segments are inclusive [start, end) usually
                # Assuming start/end refer to clip indices
                for idx in range(seg['start_index'], seg['end_index']):
                    mars_label_map[idx] = (lbl, name)
            print(f"Mapped {len(mars_label_map)} MARS labels.")
                    
        except Exception as e:
            print(f"Error loading MARS map: {e}")

    data = np.load(args.data_file, allow_pickle=True)
    
    # Robustly find tokens array
    if 'token_sequences' in data:
        all_tokens = data['token_sequences']
    elif 'tokens' in data:
        all_tokens = data['tokens']
    elif 'arr_0' in data:
        all_tokens = data['arr_0']
    else:
         raise KeyError(f"Could not find tokens array in {args.data_file}. Available keys: {list(data.keys())}")

    all_labels = data.get('labels', None)

    # Always loop over indices/clips
    # Always loop over indices/clips
    # Check if we should use segment-based processing (MARS ideal)
    use_segments = False
    segments_to_process = []
    
    if args.dataset_type == 'MARS' and os.path.exists(args.mars_map):
         # Try to load segments for structured evaluation
         try:
            with open(args.mars_map, 'r') as f:
                mars_map_data = json.load(f)
            
            target_split = None
            if 'test' in args.data_file.lower():
                 target_split = 'test'
            elif 'val' in args.data_file.lower():
                 target_split = 'validate'
            elif 'train' in args.data_file.lower():
                 target_split = 'train'
            
            if target_split and target_split in mars_map_data:
                 raw_segments = mars_map_data[target_split]
                 use_segments = True
                 print(f"Using Segment-based Evaluation. Found {len(raw_segments)} segments in split '{target_split}'.")
                 
                 # === NEW: Sliding Window Implementation ===
                 window_size = args.target_frames
                 # Set stride. If step=1 (default), let's use step=window_size for non-overlapping coverage
                 # If user provides explicit step > 1, use that.
                 window_stride = args.step if args.step > 1 else window_size
                 
                 for i, seg in enumerate(raw_segments):
                     seg_start = seg['start_index']
                     seg_end = seg['end_index']
                     seg_len = seg_end - seg_start
                     
                     if seg_len <= window_size:
                         # Segment is short, take it all
                         segments_to_process.append({
                             'index': i,
                             'sub_index': 0,
                             'start': seg_start,
                             'end': seg_end,
                             'label_id': seg['action_id'],
                             'label_name': seg['action_name'],
                             'window_type': 'full'
                         })
                     else:
                         # Long segment -> Sliding Windows
                         current_ptr = seg_start
                         sub_idx = 0
                         while current_ptr < seg_end:
                             # Ensure we don't go past the end significantly
                             window_end = min(current_ptr + window_size, seg_end)
                             
                             # Discard tiny tails (< 10 frames) unless it's the only one
                             if (window_end - current_ptr >= 10) or (sub_idx == 0):
                                 segments_to_process.append({
                                     'index': i,
                                     'sub_index': sub_idx,
                                     'start': current_ptr,
                                     'end': window_end,
                                     'label_id': seg['action_id'],
                                     'label_name': seg['action_name'],
                                     'window_type': 'sliding'
                                 })
                             
                             current_ptr += window_stride
                             sub_idx += 1
                 
                 print(f"  -> Expanded to {len(segments_to_process)} sliding windows (Size={window_size}, Stride={window_stride}).")

         except Exception as e:
            print(f"Warning: Could not load segments/windows: {e}. Falling back to frame-wise.")

    total = len(segments_to_process) if use_segments else len(all_tokens)
    end = total if args.limit is None else min(total, args.start) # Fix limit logic later, for now ensure we process what we generated
    # If using segments, we already built the list, so indices correspond directly
    if use_segments:
        # If limit is set, we slice the segments_to_process list
        end = min(total, args.start + args.limit) if args.limit is not None else total
        indices_to_process = list(range(args.start, end))
    else:
        end = total if args.limit is None else min(total, args.start + args.limit)
        indices_to_process = list(range(args.start, end, args.step))

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    
    results_to_compute = []
    
    with open(args.output_file, 'w', encoding='utf-8') as f_out, open(args.failure_log, 'w', encoding='utf-8') as f_fail:
        for i in tqdm(indices_to_process, desc="LLM Inference"):
            
            # --- Data Extraction Strategy ---
            if use_segments:
                seg = segments_to_process[i]
                sample_index = f"{seg['index']}_{seg['sub_index']}"
                label_id = seg['label_id']
                label_name = seg['label_name']
                
                # Extract the window (pre-calculated)
                t_start = max(0, seg['start'])
                t_end = min(len(all_tokens), seg['end'])
                tokens = all_tokens[t_start:t_end]
                
                # No further cropping or 'center crop', use exactly what the window defined
            else:
                # Frame-wise / Legacy Strategy
                # Extract Clip
                sample_index = i
                tokens_raw = all_tokens[i]
                
                # Ensure properly shape
                if isinstance(tokens_raw, list):
                    tokens = np.array(tokens_raw)
                else:
                    tokens = tokens_raw
                    
                if tokens.ndim == 1: 
                     # If it's a single frame, this is weak for action recognition
                     # Try to grab a window around it if possible?
                     # For now, keep legacy behavior (single frame treated as sequence of length 1)
                     tokens = tokens[np.newaxis, :]

                # Determine Label (logic moved here)
                label_name = "Unknown"
                label_id = -1
                if use_file_labels:
                     if 'label_names' in data and len(data['label_names']) > i:
                        label_name = str(data['label_names'][i])
                     if 'labels' in data and len(data['labels']) > i:
                        label_id = int(data['labels'][i])
                elif args.dataset_type == 'MARS':
                    if i in mars_label_map:
                        label_id, label_name = mars_label_map[i]
                else:
                    label_id = int(all_labels[i]) if all_labels is not None else None
                    label_name = NTU_120_CLASSES.get(label_id) if label_id is not None else None


            # --- Uniform Sampling (Frame Reduction) for Input ---
            # Even if compression is on, we might want to cap the input size first
            # (Only needed if NOT using segment-based which already crops, OR if segment crop was still too big)
            if len(tokens) > args.target_frames:
                indices_sub = np.linspace(0, len(tokens)-1, num=args.target_frames, dtype=int)
                tokens = tokens[indices_sub]

            # --- Prompt Building ---
            prompt = build_prompt(
                tokens, lookup, group_order, 
                dataset_type=args.dataset_type,
                compress=not args.no_compress, 
                max_steps=args.max_steps,
                model=vq_model,
                device=args.device
            )
            messages = [
                {"role": "system", "content": "You are a professional human action analyst. You prioritize long-term macro movement flows and completely ignore single-frame jitter or physical contradictions in the text data."},
                {"role": "user", "content": prompt}
            ]

            content = None
            cleaned = None
            last_error = None
            for attempt in range(args.retry):
                try:
                    content = llmx_chat_completion(
                        client=client,
                        model=args.model,
                        messages=messages,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                    )
                    if not is_non_empty(content):
                        raise ValueError("Empty response")
                    cleaned = content
                    break
                except Exception as exc:
                    last_error = str(exc)
                    if attempt == args.retry - 1:
                        print(f"Failed at index {i}: {exc}")
                        content = None
                    else:
                        messages.append({
                            "role": "user",
                            "content": "Please follow the required output format exactly: Action line first, then Analysis, then Reasoning. No JSON, no markdown."
                        })
                        time.sleep(1.0 + attempt)

            if not content:
                f_fail.write(json.dumps({
                    "index": sample_index,
                    "error": "empty_or_invalid_response",
                    "error_detail": last_error,
                    "raw_response": (content or "")[:2000]
                }, ensure_ascii=False) + '\n')
                f_fail.flush()
                continue

            # entry = {
            #     "index": sample_index,
            #     "response": cleaned.strip() if cleaned else content.strip(),
            #     "gt_action_id": int(label) if label is not None else None,
            #     "llm_action": cleaned.strip() if cleaned else content.strip() # Map directly to calculate it later
            # }
            entry = {
                        "index": sample_index,
                        "response": cleaned.strip() if cleaned else content.strip(),
                        "gt_action_id": int(label_id) if label_id is not None and label_id != -1 else None, # ✅ 改为 label_id
                        "gt_action_name": label_name, # ✅ 直接把解析好的名字也存进去
                        "llm_action": cleaned.strip() if cleaned else content.strip() 
                    }
            if args.dataset_type == "NTU":
                # Fallback translation for GT Name if needed (depends on NPZ format originally)
                # Ensure the name is captured if it's NTU
                if entry["gt_action_id"] is not None and entry["gt_action_id"] in NTU_120_CLASSES:
                    entry["gt_action_name"] = NTU_120_CLASSES[entry["gt_action_id"]]
            
            f_out.write(json.dumps(entry, ensure_ascii=False) + '\n')
            results_to_compute.append(entry)
            
            if args.sleep > 0:
                time.sleep(args.sleep)

    print(f"\n======================================")
    print(f"✅ Full Inference Complete! Results saved to {args.output_file}")
    
    # 评测指标计算模块接入
    metrics = calculate_metrics(results_to_compute, dataset_type=args.dataset_type)
    print(f"📊 Quantitative Evaluation Results ({args.dataset_type}):")
    for k, v in metrics.items():
        if "Total" in k:
            print(f"  - {k}: {v}")
        else:
            print(f"  - {k}: {v:.2f}%")
    print(f"======================================\n")


if __name__ == "__main__":
    main()
