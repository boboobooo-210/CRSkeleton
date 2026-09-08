code = r'''#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
脚本功能：生成指令微调数据 (Instruction Tuning Dataset) - Chain-of-Thought Version
输入：
  1. token_dictionary.json (Token语义字典)
  2. data/NTU_train_tokens.npz (训练集Token序列 + Labels)
  3. ntu_action_labels.py (动作ID映射)
输出：
  data/instruction_tuning_cot_v1.jsonl (Alpaca/LLaMA-Factory 格式)

Chain-of-Thought 格式：
Input: Tokens
Output: Anatomical Analysis (Decoding) -> Synthesis -> Action Label
"""

import json
import argparse
import numpy as np
import os
import sys
from tqdm import tqdm

# Add current directory to path to find ntu_action_labels
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from ntu_action_labels import NTU_120_CLASSES
except ImportError:
    print("Warning: Could not import NTU_120_CLASSES. Creating dummy map.")
    NTU_120_CLASSES = {}

def load_token_dict(dict_path):
    with open(dict_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 构建快速查询表: Group -> ID -> Description
    lookup = {}
    for token in data.get('tokens', []):
        grp = token['group']
        tid = token['id']
        desc = token['description']
        if grp not in lookup:
            lookup[grp] = {}
        lookup[grp][tid] = desc
        
    # 获取Group顺序
    meta = data.get('metadata', {})
    group_order = meta.get('group_order', [])
    
    # Fallback group order if missing (based on 5-part model)
    if not group_order:
        group_order = ['Torso', 'Head', 'Right Arm', 'Left Arm', 'Legs'] 
    
    return lookup, group_order

def generate_cot_response(tokens, label_id, lookup, group_order):
    """
    生成思维链 (Chain-of-Thought) 响应
    """
    if label_id not in NTU_120_CLASSES:
        return None
    
    action_name = NTU_120_CLASSES[label_id]
    
    # 1. Anatomical Decoding
    decoding_lines = []
    descriptions = []
    
    # tokens shape (5,) or (T, 5) -> assume (5,) for now as per extraction tool
    current_tokens = tokens.flatten()
    
    if len(current_tokens) != len(group_order):
        # Mismatch handling: fallback to mapping by index if possible
        pass

    for i, grp in enumerate(group_order):
        if i >= len(current_tokens): break
        
        tid = int(current_tokens[i])
        desc = lookup.get(grp, {}).get(tid, "Unknown pose definition.")
        
        decoding_lines.append(f"- {grp} (Token {tid}): {desc}")
        descriptions.append(desc)
    
    anatomical_text = "\n".join(decoding_lines)
    
    # 2. Synthesis (Template based)
    # 真正的 CoT 需要推理逻辑，这里我们用模板引导模型关注这些部位
    synthesis_text = f"The subject's skeletal configuration is characterized by: {'; '.join(descriptions[:3])}."
    
    # 3. Final Output
    response = (
        f"Anatomical Analysis:\n{anatomical_text}\n\n"
        f"Reasoning:\nBased on the skeletal configuration, the combination of these anatomical states "
        f"suggests the action '{action_name}'.\n\n"
        f"Action Prediction:\n{action_name}"
    )
    
    return response

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--token_dict', default='llm_tools/token_dictionary.json', help='Path to token dictionary')
    parser.add_argument('--data_file', default='data/NTU_train_tokens.npz', help='Path to extracted tokens npz')
    parser.add_argument('--output_file', default='data/instruction_tuning_cot_v1.jsonl', help='Output JSONL file')
    args = parser.parse_args()
    
    # 1. Load Resources
    print(f"Loading dictionary from {args.token_dict}...")
    if not os.path.exists(args.token_dict):
        print(f"Error: Dictionary {args.token_dict} not found.")
        return
        
    lookup, group_order = load_token_dict(args.token_dict)
    print(f"Group Order: {group_order}")
    
    print(f"Loading data from {args.data_file}...")
    if not os.path.exists(args.data_file):
        print(f"Error: Data file {args.data_file} not found.")
        return
        
    data = np.load(args.data_file)
    all_tokens = data['tokens']
    all_labels = data['labels']
    
    print(f"Found {len(all_labels)} samples.")
    
    # 2. Generate Data
    dataset = []
    skipped = 0
    
    for i in tqdm(range(len(all_labels)), desc="Generating Instructions"):
        tokens = all_tokens[i]
        label = int(all_labels[i])
        
        # Filter invalid labels
        if label < 1 or label > 120:
            skipped += 1
            continue
            
        # Format Input
        # Format: <Group-ID> <Group-ID> ...
        input_tokens_str = []
        for j, grp in enumerate(group_order): # Use dictionary group order
            if j < len(tokens):
                input_tokens_str.append(f"<{grp}-{tokens[j]}>")
        input_str = " ".join(input_tokens_str)
        
        # Format Output (CoT)
        output_str = generate_cot_response(tokens, label, lookup, group_order)
        
        if output_str:
            entry = {
                "instruction": "Analyze the following skeletal structure tokens, decode their anatomical meaning, and predict the performed action.",
                "input": input_str,
                "output": output_str
            }
            dataset.append(entry)
        else:
            skipped += 1
            
    print(f"Generated {len(dataset)} samples. Skipped {skipped} invalid labels.")
    
    # 3. Save
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for entry in dataset:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            
    print(f"Saved to {args.output_file}")

if __name__ == "__main__":
    main()
'''
with open('llm_tools/generate_instruction_tuning_data.py', 'w') as f:
    f.write(code)
print("File rewritten successfully.")
