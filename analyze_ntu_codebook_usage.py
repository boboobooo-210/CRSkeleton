#!/usr/bin/env python3
"""
NTU数据集码本使用率统计脚本 (analyze_ntu_codebook_usage.py)
==========================================================

功能：
1. 加载训练好的 GCNSkeletonTokenizer_5p_bone_update 模型
2. 加载 NTU RGB+D 数据集 (train/val split)
3. 对所有样本进行编码，获取 Token 序列
4. 统计每个语义组的码本使用率、熵、覆盖率
5. 生成详细的统计报告 JSON

使用方法：
python analyze_ntu_codebook_usage.py \
    --config cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml \
    --checkpoint experiments/gcn_skeleton_memory_optimized_10p/NTU_models/adaptive_gcnskeleton_576tokens_balanced/ckpt-best.pth \
    --batch_size 64
"""

import os
import sys
import argparse
import torch
import numpy as np
import json
from tqdm import tqdm
from datetime import datetime
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).resolve().parents[0]
sys.path.append(str(project_root))

from utils.config import cfg_from_yaml_file
from models import build_model_from_cfg
from datasets.build import build_dataset_from_cfg as build_dataset

def parse_args():
    parser = argparse.ArgumentParser(description='Analyze NTU Codebook Usage')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--output', type=str, default='data/ntu_codebook_statistics.json', help='Output JSON path')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'val', 'test'], help='Dataset split to analyze')
    return parser.parse_args()

# def analyze_tokens(tokens_array, group_names, group_sizes, group_offsets):
#     """分析 Token 统计信息"""
#     stats = {}
#     total_possible_tokens = sum(group_sizes)
#     total_unique_tokens = 0
    
#     print("\n" + "="*80)
#     print("NTU DATASET TOKEN ANALYSIS")
#     print("="*80)

#     for i, group_name in enumerate(group_names):
#         group_tokens = tokens_array[:, i]
#         group_size = group_sizes[i]
#         group_offset = group_offsets[i]
        
#         # 还原局部 Token ID
#         local_tokens = group_tokens - group_offset
#         unique_tokens, counts = np.unique(local_tokens, return_counts=True)
        
#         # 计算熵
#         probs = counts / counts.sum()
#         entropy = -np.sum(probs * np.log2(probs + 1e-10))
#         max_entropy = np.log2(group_size) if group_size > 0 else 1.0
        
#         # Top-100
#         top_k = min(100, len(unique_tokens))
#         top_indices = np.argsort(-counts)[:top_k]
#         top_tokens = unique_tokens[top_indices]
#         top_counts = counts[top_indices]
        
#         # 完整使用率字典
#         usage_dict = {int(t): int(c) for t, c in zip(unique_tokens, counts)}
        
#         stats[group_name] = {
#             'unique_tokens': int(len(unique_tokens)),
#             'total_tokens': int(len(local_tokens)),
#             'coverage': float(len(unique_tokens) / group_size * 100),
#             'entropy': float(entropy),
#             'normalized_entropy': float(entropy / max_entropy),
#             'top_100_tokens': top_tokens.tolist(),
#             'top_100_counts': top_counts.tolist(),
#             'top_100_freq': (top_counts / counts.sum() * 100).tolist(),
#             'all_token_counts': usage_dict
#         }
        
#         total_unique_tokens += len(unique_tokens)
        
#         print(f"\n{group_name.upper()} (Size: {group_size}):")
#         print(f"  Unique: {len(unique_tokens)}/{group_size} ({len(unique_tokens)/group_size*100:.1f}%)")
#         print(f"  Top 5: {top_tokens[:5]} (Freq: {top_counts[:5]/counts.sum()*100}%)")

#     summary = {
#         'total_unique_tokens': total_unique_tokens,
#         'total_possible_tokens': total_possible_tokens,
#         'global_usage_rate': float(total_unique_tokens / total_possible_tokens * 100)
#     }
    
#     return {'groups': stats, 'summary': summary}


def analyze_tokens(tokens_array, group_names, group_sizes, group_offsets):
    """分析 Token 统计信息"""
    stats = {}
    total_possible_tokens = sum(group_sizes)
    total_unique_tokens = 0
    
    print("\n" + "="*80)
    print("NTU DATASET TOKEN ANALYSIS")
    print("="*80)

    for i, group_name in enumerate(group_names):
        group_tokens = tokens_array[:, i]
        group_size = group_sizes[i]
        group_offset = group_offsets[i]
        
        # 还原局部 Token ID
        local_tokens = group_tokens - group_offset
        unique_tokens, counts = np.unique(local_tokens, return_counts=True)
        
        # --- [新增/修改部分]：计算熵 (Entropy) 和 困惑度 (PPX) ---
        probs = counts / counts.sum()
        probs_clean = probs[probs > 0] # 防止 log(0)
        entropy = -np.sum(probs_clean * np.log2(probs_clean))
        ppx = 2 ** entropy # 计算困惑度公式
        max_entropy = np.log2(group_size) if group_size > 0 else 1.0
        # --------------------------------------------------------
        
        # Top-100
        top_k = min(100, len(unique_tokens))
        top_indices = np.argsort(-counts)[:top_k]
        top_tokens = unique_tokens[top_indices]
        top_counts = counts[top_indices]
        
        # 完整使用率字典
        usage_dict = {int(t): int(c) for t, c in zip(unique_tokens, counts)}
        
        stats[group_name] = {
            'unique_tokens': int(len(unique_tokens)),
            'total_tokens': int(len(local_tokens)),
            'coverage': float(len(unique_tokens) / group_size * 100),
            'entropy': float(entropy),
            'ppx': float(ppx),                 # 将 ppx 写入统计字典
            'normalized_entropy': float(entropy / max_entropy),
            'top_100_tokens': top_tokens.tolist(),
            'top_100_counts': top_counts.tolist(),
            'top_100_freq': (top_counts / counts.sum() * 100).tolist(),
            'all_token_counts': usage_dict
        }
        
        total_unique_tokens += len(unique_tokens)
        
        print(f"\n{group_name.upper()} (Size: {group_size}):")
        print(f"  Unique: {len(unique_tokens)}/{group_size} ({len(unique_tokens)/group_size*100:.1f}%)")
        print(f"  Entropy: {entropy:.2f} bits | PPX (Perplexity): {ppx:.1f}") # 控制台打印输出 PPX
        print(f"  Top 5: {top_tokens[:5]} (Freq: {top_counts[:5]/counts.sum()*100}%)")

    summary = {
        'total_unique_tokens': total_unique_tokens,
        'total_possible_tokens': total_possible_tokens,
        'global_usage_rate': float(total_unique_tokens / total_possible_tokens * 100)
    }
    
    return {'groups': stats, 'summary': summary}

def main():
    args = parse_args()
    
    # 1. 加载配置
    cfg = cfg_from_yaml_file(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. 加载模型
    print(f"Loading model from {args.checkpoint}...")
    model = build_model_from_cfg(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # 处理 state_dict 键名
    state_dict = checkpoint.get('base_model', checkpoint)
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
            
    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()
    
    # 获取码本配置
    semantic_groups = model.skeleton_graph.semantic_groups
    group_names = list(semantic_groups.keys())
    
    # 从模型中提取码本大小配置
    tokens_config = getattr(model.semantic_codebooks, 'tokens_config', {})
    default_size = getattr(model.semantic_codebooks, 'tokens_per_group', 64)
    
    group_sizes = []
    group_offsets = []
    current_offset = 0
    
    for name in group_names:
        size = tokens_config.get(name, default_size)
        group_sizes.append(size)
        group_offsets.append(current_offset)
        current_offset += size
        
    print(f"Codebook Config: {dict(zip(group_names, group_sizes))}")
    
    # 3. 加载数据集
    print(f"Loading NTU dataset ({args.split})...")
    # 强制覆盖配置以仅加载指定 split
    if args.split not in cfg.dataset:
        raise ValueError(f"Split '{args.split}' not found in dataset config")
        
    dataset_cfg = cfg.dataset[args.split]
    
    # 关键修复：build_dataset_from_cfg 需要 cfg 中包含 NAME
    # 但 dataset_cfg 可能通过 _base_ 继承 NAME
    # 我们需要手动合并 _base_ 配置，或者让 build_dataset 处理
    # 观察报错，cfg 确实包含了 _base_，但 build_from_cfg 没有自动解析 _base_
    # 我们需要手动加载 _base_ 配置并合并
    
    if '_base_' in dataset_cfg:
        # dataset_cfg['_base_'] 可能是 EasyDict 或字符串
        # 如果是 EasyDict，说明已经被解析过了？不，通常是字符串路径
        # 但报错说它是 EasyDict，这很奇怪。可能是 cfg_from_yaml_file 递归解析了？
        
        # 让我们打印一下看看
        # print(f"DEBUG: dataset_cfg['_base_'] type: {type(dataset_cfg['_base_'])}")
        # print(f"DEBUG: dataset_cfg['_base_'] content: {dataset_cfg['_base_']}")
        
        # 如果已经是解析好的配置（EasyDict），那我们直接用它
        if isinstance(dataset_cfg['_base_'], dict): # EasyDict is a dict
             final_cfg = dataset_cfg['_base_']
        else:
             # 字符串路径情况
             base_cfg_path = dataset_cfg['_base_']
             if not os.path.isabs(base_cfg_path):
                 base_cfg_path = os.path.join(project_root, base_cfg_path)
             final_cfg = cfg_from_yaml_file(base_cfg_path)
             
        # 合并 others
        if 'others' in dataset_cfg:
            final_cfg.update(dataset_cfg['others'])
            
        dataset = build_dataset(final_cfg)
    else:
        # 如果没有 _base_，尝试直接构建
        dataset = build_dataset(dataset_cfg)
        
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    # 4. 推理并收集 Token
    all_tokens = []
    
    print("Encoding samples...")
    with torch.no_grad():
        for batch in tqdm(dataloader):
            # NTU 数据通常是 (B, C, T, V, M) 或类似
            # 模型期望 (B, C, T, V) 或 (B, C, T, V, M)
            # 这里假设 dataset 返回的是字典或元组，取第一个元素作为数据
            if isinstance(batch, (list, tuple)):
                # NTU_Skeleton_Raw returns (taxonomy_id, model_id, data)
                # data is at index 2
                if len(batch) >= 3 and isinstance(batch[2], torch.Tensor):
                    data = batch[2]
                # Fallback: check other elements
                elif isinstance(batch[0], torch.Tensor):
                    data = batch[0]
                elif isinstance(batch[0], list): # 可能是嵌套列表
                     # 尝试转换为 tensor
                     try:
                         # If batch[0] is a list of strings, this will fail.
                         # We should look for the tensor in the batch list.
                         found_tensor = False
                         for item in batch:
                             if isinstance(item, torch.Tensor):
                                 data = item
                                 found_tensor = True
                                 break
                         if not found_tensor:
                             # Try to convert the last element if it looks like data
                             # But for NTU_Skeleton_Raw, we know it's index 2.
                             # If we are here, maybe batch[2] wasn't a tensor?
                             # Let's print what we have to debug if needed, but for now skip.
                             print(f"Warning: Could not find tensor in batch list. Types: {[type(x) for x in batch]}")
                             continue
                     except:
                         print(f"Warning: Cannot convert batch element to tensor.")
                         continue
                else:
                    # 可能是 [data, label, index] 结构
                    data = batch[0]
            elif isinstance(batch, dict):
                data = batch['data']
            else:
                data = batch
            
            # 确保是 Tensor
            if not isinstance(data, torch.Tensor):
                try:
                    data = torch.tensor(data)
                except Exception as e:
                    print(f"Error converting data to tensor: {e}")
                    continue
                
            data = data.float().to(device)
            
            # 编码获取 Token
            # GCNSkeletonTokenizer_5p_bone_update.encode 返回 (B, num_groups)
            # 注意：如果模型内部做了下采样，T 可能会变小
            tokens = model.encode(data)
            
            # 展平时间维度，只关心 Token 分布
            # tokens shape: (B, T, G) -> (B*T, G)
            if tokens.dim() == 3:
                tokens = tokens.reshape(-1, tokens.shape[-1])
            
            all_tokens.append(tokens.cpu().numpy())
            
    all_tokens = np.concatenate(all_tokens, axis=0)
    print(f"Total tokens collected: {all_tokens.shape}")
    
    # 5. 分析统计
    analysis_result = analyze_tokens(all_tokens, group_names, group_sizes, group_offsets)
    
    # 添加元数据
    analysis_result['metadata'] = {
        'dataset': 'NTU RGB+D',
        'split': args.split,
        'model': cfg.model.NAME,
        'generated_at': datetime.now().isoformat(),
        'num_samples': len(dataset)
    }
    
    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(analysis_result, f, indent=2)
        
    print(f"Analysis saved to {args.output}")

if __name__ == '__main__':
    main()
