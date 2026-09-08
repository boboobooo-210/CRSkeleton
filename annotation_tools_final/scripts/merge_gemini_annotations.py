#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
脚本功能：合并 Gemini 批量标注的 JSON 结果
输入：包含大量 JSON 文件的文件夹 (命名格式: GroupName__Tokens_ID_Count_Freq.json)
输出：单一的 codebook_annotations.json 文件
       符合 build_token_dictionary.py 要求的格式
"""

import os
import json
import argparse
import glob
from collections import defaultdict
from tqdm import tqdm

def parse_filename(filename):
    """
    解析文件名提取元数据
    格式: {Group}__{SubDirName}.json
    其中 SubDirName 格式: Tokens_{id_str}_Count_{count}
    例如: Left_Arm__Tokens_42_Count_100.json
    """
    try:
        base_name = os.path.splitext(filename)[0]
        # 分割 Group 和 TokenInfo
        if "__" not in base_name:
            return None
            
        group_name, token_info = base_name.split("__", 1)
        
        # 解析 TokenInfo
        parts = token_info.split("_")
        
        if "Tokens" not in parts or "Count" not in parts:
            return None
            
        token_idx = parts.index("Tokens")
        count_idx = parts.index("Count")
        
        token_str = "_".join(parts[token_idx+1:count_idx])
        count = int(parts[count_idx+1])
        
        # 解析 Token ID (优先取第一个作为主ID，如果是多对一)
        # 5-Part Model 通常是单个ID
        if "_" in token_str:
            # 对于组合对 (Target, Ref)，通常文件名里的第一个是 Target ID
            # 但这里我们主要处理单Token或Simple Tuple
            token_ids = token_str.split("_")[0] # 取第一个
        else:
            token_ids = token_str
            
        return {
            "group": group_name,
            "token_ids": token_ids, # String format
            "count": count
        }
    except Exception as e:
        print(f"Error parsing filename {filename}: {e}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Merge Gemini Annotation JSONs")
    parser.add_argument('--input_dir', type=str, required=True, help="Directory containing JSON files")
    parser.add_argument('--output_file', type=str, required=True, help="Output JSON path")
    args = parser.parse_args()
    
    # 初始化符合 build_token_dictionary.py 要求的结构
    merged_data = {
        "metadata": {
            "source_dir": args.input_dir,
            "total_files": 0,
            "valid_annotations": 0,
            "group_order": [] # 将自动填充
        },
        "codebook_annotation": defaultdict(dict), # 简版：ID -> String
        "detailed_annotations": defaultdict(dict) # 详版：ID -> Object
    }
    
    json_files = glob.glob(os.path.join(args.input_dir, "*.json"))
    print(f"Found {len(json_files)} JSON files in {args.input_dir}")
    merged_data["metadata"]["total_files"] = len(json_files)
    
    valid_count = 0
    groups_seen = set()
    
    for jf in tqdm(json_files):
        fname = os.path.basename(jf)
        meta = parse_filename(fname)
        
        if not meta:
            # print(f"Skipping invalid filename format: {fname}")
            continue
            
        try:
            with open(jf, 'r', encoding='utf-8') as f:
                content = json.load(f)
                
            annotation = content.get("annotation", content)
            
            # 兼容性处理
            short_label = annotation.get("short_label", annotation.get("action_name", "未知动作"))
            description = annotation.get("description", annotation.get("detailed_description", ""))
            
            # 组合描述字符串 (供 Token Dictionary 使用)
            combined_desc = f"{short_label}: {description}" if description else short_label
            
            grp = meta["group"]
            tid = meta["token_ids"]
            
            groups_seen.add(grp)
            
            # 写入数据
            merged_data["codebook_annotation"][grp][tid] = combined_desc
            
            merged_data["detailed_annotations"][grp][tid] = {
                "token_id": tid,
                "frequency": meta["count"],
                "short_label": short_label,
                "description": description,
                "raw_response": content
            }
            valid_count += 1
            
        except Exception as e:
            print(f"Error reading {jf}: {e}")
            
    merged_data["metadata"]["valid_annotations"] = valid_count
    # 按照5-Part顺序排序 (如果可能)
    default_order = ["Torso", "Left_Arm", "Right_Arm", "Left_Leg", "Right_Leg"]
    sorted_groups = sorted(list(groups_seen), key=lambda x: default_order.index(x) if x in default_order else 99)
    merged_data["metadata"]["group_order"] = sorted_groups
    
    # 转换为普通字典
    merged_data["codebook_annotation"] = dict(merged_data["codebook_annotation"])
    merged_data["detailed_annotations"] = dict(merged_data["detailed_annotations"])
    
    print(f"Successfully merged {valid_count} annotations.")
    print(f"Groups found: {sorted_groups}")
    print(f"Saving to {args.output_file}...")
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    with open(args.output_file, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2, ensure_ascii=False)
        
    print("Done.")

if __name__ == "__main__":
    main()
