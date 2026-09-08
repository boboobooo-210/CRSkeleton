#!/usr/bin/env python3
"""
动作可视化脚本
特定用于 LLM 动作推理结果的验证，观察推理文本与实际骨架的一致性。
用法: python llm_tools/vis_action_inference.py --index 11 --output_dir llm_tools/action_vis
"""

import os
import sys
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')  # 无头模式，直接保存图片
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 语义分组定义 (5-Part)
SEMANTIC_GROUPS = {
    'head_spine': [0, 1, 2, 3, 20],  # 躯干及头部
    'left_arm': [4, 5, 6, 7, 21, 22], # 左臂
    'right_arm': [8, 9, 10, 11, 23, 24], # 右臂
    'left_leg': [12, 13, 14, 15], # 左腿
    'right_leg': [16, 17, 18, 19] # 右腿
}

GROUP_COLORS = {
    'head_spine': 'red',
    'left_arm': 'blue',
    'right_arm': 'cyan',
    'left_leg': 'green',
    'right_leg': 'orange'
}

# 骨架连接定义 (NTU 25关节)
CONNECTIONS = [
    (0, 1), (1, 20), (20, 2), (2, 3), # Spine
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 22), (5, 21), # Left Arm
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 24), (9, 23), # Right Arm
    (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
    (0, 16), (16, 17), (17, 18), (18, 19)  # Right Leg
]

def get_joint_color(joint_idx):
    for group, indices in SEMANTIC_GROUPS.items():
        if joint_idx in indices:
            return GROUP_COLORS[group]
    return 'grey'

def plot_skeleton(ax, skeleton, title=""):
    """绘制单帧骨架"""
    ax.clear()
    
    # 坐标轴调整：将Z轴反转以符合常见视觉习惯（如果需要）
    # 通常骨架数据如果是 NTU 格式，Y轴向上，Z轴向前。
    # 这里直接绘制不做过多变换，依靠视图旋转调整
    
    xs = skeleton[:, 0]
    ys = skeleton[:, 1]
    zs = skeleton[:, 2]
    
    # 绘制连接线
    for i, j in CONNECTIONS:
        if i >= len(skeleton) or j >= len(skeleton): continue
        c = get_joint_color(i)
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], [zs[i], zs[j]], color=c, linewidth=2)
        
    # 绘制关节
    ax.scatter(xs, ys, zs, c=[get_joint_color(i) for i in range(len(skeleton))], s=20)
    
    # 设置统一的坐标范围以保持比例
    radius = 0.8
    mid_x = np.mean(xs)
    mid_y = np.mean(ys)
    mid_z = np.mean(zs)
    
    ax.set_xlim(mid_x - radius, mid_x + radius)
    ax.set_ylim(mid_y - radius, mid_y + radius)
    ax.set_zlim(mid_z - radius, mid_z + radius)
    
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    
    # 调整视角 (NTU常用视角)
    ax.view_init(elev=10, azim=70)

def visualize_action(index, data_path, output_dir, jsonl_path):
    print(f"Loading data from {data_path}...")
    try:
        data = np.load(data_path, allow_pickle=True)
        # 兼容不同的 key 名称
        if 'reconstructed' in data:
            skeletons = data['reconstructed']
        elif 'data' in data: # NTU raw
             skeletons = data['data']
        elif 'tokens' in data: # 如果只有tokens没有骨架，无法可视化
             print("Error: The .npz file contains tokens but no skeleton coordinates. Cannot visualize.")
             return
        
        # 尝试获取对应 label
        label_name = "Unknown"
        if os.path.exists(jsonl_path):
            with open(jsonl_path, 'r') as f:
                for line in f:
                    entry = json.loads(line)
                    if entry.get('index') == index:
                        label_name = entry.get('label_name', 'Unknown')
                        print(f"Found Metadata: Label={label_name}")
                        print(f"LLM Action: {entry.get('response', '').split(chr(10))[0]}") # 打印第一行 Action
                        break
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    if index >= len(skeletons):
        print(f"Error: Index {index} out of bounds (Size: {len(skeletons)})")
        return
        
    sequence = skeletons[index] # Shape: (T, 25, 3) or similar
    
    # 如果是 (3, T, 25, 2) 这种原始格式需要转换，这里假设已经是 (T, 25, 3)
    # 检查维度
    if sequence.shape[-1] != 3:
         print(f"Warning: Unexpected skeleton shape {sequence.shape}. Expecting (T, 25, 3).")
    
    print(f"Visualizing sequence {index}, shape: {sequence.shape}, label: {label_name}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 生成关键帧拼图 (例如每隔几帧取一帧，共取8帧)
    num_frames = sequence.shape[0]
    if num_frames == 0:
        print("Empty sequence.")
        return

    # 选择要展示的帧索引 (均匀采样 8 帧)
    indices_to_show = np.linspace(0, num_frames - 1, 8, dtype=int)
    
    fig = plt.figure(figsize=(24, 6))
    fig.suptitle(f"Sample {index} - {label_name}", fontsize=16)
    
    for i, frame_idx in enumerate(indices_to_show):
        ax = fig.add_subplot(1, 8, i+1, projection='3d')
        plot_skeleton(ax, sequence[frame_idx], title=f"T={frame_idx}")
        
    save_path = os.path.join(output_dir, f"action_vis_{index}_{label_name.replace(' ', '_')}.png")
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Saved visualization to: {save_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=int, required=True, help='Index of the sample to visualize')
    parser.add_argument('--data_file', default='data/NTU_val_tokens.npz', help='Path to npz file containing skeletons')
    parser.add_argument('--jsonl_file', default='llm_tools/inference_results_val_parsed.jsonl', help='Path to jsonl results for labels')
    parser.add_argument('--output_dir', default='llm_tools/action_vis', help='Directory to save images')
    args = parser.parse_args()
    
    # 注意：data/NTU_val_tokens.npz 可能没有 'reconstructed' 骨架数据 (只有tokens)，
    # 如果是这种情况，我们需要加载原始 NTU 数据或使用 GCN Decoder 重构。
    # 这里假设用户可能需要用原始骨架来验证。
    # 如果 'data/NTU_val_tokens.npz' 是由 save_ntu_tokens.py 生成的，它可能只包含 'tokens' 和 'labels'。
    # 这种情况下，我们需要 Skeleton Reconstructor。
    # 既然目标是验证 "动作描述是否一致"，直接看原始骨架 (Ground Truth) 最准确。
    
    # 检查数据文件内容
    try:
        tmp = np.load(args.data_file, allow_pickle=True)
        keys = list(tmp.keys())
        print(f"Keys in data file: {keys}")
        
        has_skeleton = 'reconstructed' in keys or 'data' in keys or 'skeletons' in keys
        
        if not has_skeleton:
            print("⚠️ 警告: 数据文件中没有发现骨架坐标数据 (Keys: tokens, labels等)")
            print("尝试寻找原始 NTU 数据或重构数据...")
            # 尝试回退到原始验证数据 (如果存在)
            # 这里为了简单，如果找不到，就报错提示用户使用包含骨架的npz
            print(f"无法直接可视化。请确保 {args.data_file} 包含 'reconstructed' 或 'data' 字段。")
            print("如果是 token 文件，请先运行 tools/skeleton_extraction_reconstruction_saver.py 生成带重构骨架的文件。")
            # 临时补救：尝试解码 token (太复杂，略)
            return

    except Exception as e:
        print(f"Check failed: {e}")
    
    visualize_action(args.index, args.data_file, args.output_dir, args.jsonl_file)

if __name__ == "__main__":
    main()
