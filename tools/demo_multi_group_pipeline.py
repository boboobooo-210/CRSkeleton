#!/usr/bin/env python3
"""
多分组流水线使用示例
展示如何使用多分组流水线处理MARS数据并可视化结果
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from tools.multi_group_skeleton_pipeline import create_pipeline, GROUPING_CONFIGS
from datasets.MARSDataModule import MARSDataset

def load_mars_sample(data_dir: str, sample_idx: int = 0):
    """加载MARS数据样本"""
    print(f"\n📂 加载MARS数据...")
    print(f"   数据目录: {data_dir}")
    
    # 创建数据集
    dataset = MARSDataset(
        data_dir=data_dir,
        split='test',
        sequence_length=30,
        normalize=True
    )
    
    print(f"   数据集大小: {len(dataset)}")
    
    # 获取样本
    sample = dataset[sample_idx]
    radar_data = sample['radar']  # (seq_len, 5, H, W)
    
    print(f"   样本索引: {sample_idx}")
    print(f"   雷达数据形状: {radar_data.shape}")
    
    return radar_data, sample


def visualize_comparison(results_5p, results_8p, save_path):
    """对比可视化5-Part和8-Part的重构结果"""
    fig = plt.figure(figsize=(20, 10))
    
    # 准备数据
    extracted = results_5p['extracted'][0].cpu().numpy()
    recon_5p = results_5p['reconstructed'][0].cpu().numpy()
    recon_8p = results_8p['reconstructed'][0].cpu().numpy()
    
    # NTU骨架连接
    edges = [
        (3, 2), (2, 20), (20, 1), (1, 0),
        (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21),
        (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23),
        (0, 12), (12, 13), (13, 14), (14, 15),
        (0, 16), (16, 17), (17, 18), (18, 19)
    ]
    
    def plot_skeleton(ax, skeleton, title, color='blue'):
        """绘制3D骨架"""
        ax.clear()
        
        # 绘制骨骼连接
        for edge in edges:
            if edge[0] < len(skeleton) and edge[1] < len(skeleton):
                start = skeleton[edge[0]]
                end = skeleton[edge[1]]
                if not (np.all(start == 0) or np.all(end == 0)):
                    ax.plot3D([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], 
                             color=color, alpha=0.8, linewidth=4.0)
        
        # 绘制关节点
        ax.scatter(skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], 
                  c=color, s=30, alpha=0.9, edgecolors='white', linewidth=0.5)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_xlim([-1, 1])
        ax.set_ylim([-1, 1])
        ax.set_zlim([-1, 1])
        ax.view_init(elev=15, azim=45)
        ax.grid(True, alpha=0.3)
    
    # 绘制提取的骨架
    ax1 = fig.add_subplot(131, projection='3d')
    plot_skeleton(ax1, extracted, 'Extracted Skeleton', 'dodgerblue')
    
    # 绘制5-Part重构
    ax2 = fig.add_subplot(132, projection='3d')
    mse_5p = np.mean((extracted - recon_5p) ** 2)
    plot_skeleton(ax2, recon_5p, f'5-Part Reconstruction\nMSE: {mse_5p:.4f}', 'green')
    
    # 绘制8-Part重构
    ax3 = fig.add_subplot(133, projection='3d')
    mse_8p = np.mean((extracted - recon_8p) ** 2)
    plot_skeleton(ax3, recon_8p, f'8-Part Reconstruction\nMSE: {mse_8p:.4f}', 'crimson')
    
    plt.suptitle('Multi-Group Skeleton Reconstruction Comparison', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ 对比图已保存: {save_path}")
    
    return mse_5p, mse_8p


def main():
    parser = argparse.ArgumentParser(description='多分组流水线示例')
    parser.add_argument('--data-dir', type=str, 
                       default='/home/uo/myProject/MARS/data/train',
                       help='MARS数据目录')
    parser.add_argument('--sample-idx', type=int, default=0,
                       help='样本索引')
    parser.add_argument('--grouping', type=str, default='both',
                       choices=['5p', '8p', 'both'],
                       help='使用哪种分组 (5p, 8p, 或 both)')
    parser.add_argument('--visualize', action='store_true',
                       help='是否生成可视化')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("多分组骨架重构流水线示例")
    print("=" * 80)
    
    # 加载MARS数据
    radar_data, sample = load_mars_sample(args.data_dir, args.sample_idx)
    radar_tensor = torch.from_numpy(radar_data).unsqueeze(0).float()
    
    if torch.cuda.is_available():
        radar_tensor = radar_tensor.cuda()
    
    results = {}
    
    # 处理5-Part
    if args.grouping in ['5p', 'both']:
        print("\n" + "=" * 80)
        print("处理 5-Part 流水线")
        print("=" * 80)
        
        pipeline_5p = create_pipeline(grouping_type='5p')
        results_5p = pipeline_5p.process_full_pipeline(radar_tensor, return_text=True)
        results['5p'] = results_5p
        
        # 输出结果
        print("\n📊 5-Part 结果:")
        print(f"   提取骨架形状: {results_5p['extracted'].shape}")
        print(f"   重构骨架形状: {results_5p['reconstructed'].shape}")
        print(f"   Token序列形状: {results_5p['tokens'].shape}")
        print(f"   VQ Loss: {results_5p['vq_loss'].item():.4f}")
        
        # 计算MSE
        extracted = results_5p['extracted'].cpu().numpy()
        reconstructed = results_5p['reconstructed'].cpu().numpy()
        mse = np.mean((extracted - reconstructed) ** 2)
        print(f"   重构MSE: {mse:.6f}")
        
        # 保存可视化
        if args.visualize:
            output_dir = pipeline_5p.get_output_directory()
            save_path = os.path.join(output_dir, f'reconstruction_sample_{args.sample_idx}.png')
            
            # 简单可视化单个结果
            fig = plt.figure(figsize=(12, 6))
            
            ax1 = fig.add_subplot(121, projection='3d')
            skeleton = extracted[0]
            ax1.scatter(skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], c='blue', s=30)
            ax1.set_title('Extracted Skeleton')
            
            ax2 = fig.add_subplot(122, projection='3d')
            skeleton = reconstructed[0]
            ax2.scatter(skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], c='red', s=30)
            ax2.set_title(f'Reconstructed (MSE: {mse:.4f})')
            
            plt.savefig(save_path, dpi=120)
            plt.close()
            print(f"   ✅ 可视化已保存: {save_path}")
    
    # 处理8-Part
    if args.grouping in ['8p', 'both']:
        print("\n" + "=" * 80)
        print("处理 8-Part 流水线")
        print("=" * 80)
        
        pipeline_8p = create_pipeline(grouping_type='8p')
        results_8p = pipeline_8p.process_full_pipeline(radar_tensor, return_text=True)
        results['8p'] = results_8p
        
        # 输出结果
        print("\n📊 8-Part 结果:")
        print(f"   提取骨架形状: {results_8p['extracted'].shape}")
        print(f"   重构骨架形状: {results_8p['reconstructed'].shape}")
        print(f"   Token序列形状: {results_8p['tokens'].shape}")
        print(f"   VQ Loss: {results_8p['vq_loss'].item():.4f}")
        
        # 计算MSE
        extracted = results_8p['extracted'].cpu().numpy()
        reconstructed = results_8p['reconstructed'].cpu().numpy()
        mse = np.mean((extracted - reconstructed) ** 2)
        print(f"   重构MSE: {mse:.6f}")
        
        # 保存可视化
        if args.visualize:
            output_dir = pipeline_8p.get_output_directory()
            save_path = os.path.join(output_dir, f'reconstruction_sample_{args.sample_idx}.png')
            
            fig = plt.figure(figsize=(12, 6))
            
            ax1 = fig.add_subplot(121, projection='3d')
            skeleton = extracted[0]
            ax1.scatter(skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], c='blue', s=30)
            ax1.set_title('Extracted Skeleton')
            
            ax2 = fig.add_subplot(122, projection='3d')
            skeleton = reconstructed[0]
            ax2.scatter(skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], c='red', s=30)
            ax2.set_title(f'Reconstructed (MSE: {mse:.4f})')
            
            plt.savefig(save_path, dpi=120)
            plt.close()
            print(f"   ✅ 可视化已保存: {save_path}")
    
    # 对比可视化
    if args.grouping == 'both' and args.visualize:
        print("\n" + "=" * 80)
        print("生成对比可视化")
        print("=" * 80)
        
        comparison_path = f'visualizations/comparison_5p_vs_8p_sample_{args.sample_idx}.png'
        os.makedirs('visualizations', exist_ok=True)
        
        mse_5p, mse_8p = visualize_comparison(results['5p'], results['8p'], comparison_path)
        
        print(f"\n📊 对比结果:")
        print(f"   5-Part MSE: {mse_5p:.6f}")
        print(f"   8-Part MSE: {mse_8p:.6f}")
        print(f"   改进: {((mse_5p - mse_8p) / mse_5p * 100):.2f}%")
    
    print("\n" + "=" * 80)
    print("✅ 处理完成!")
    print("=" * 80)
    
    # 打印支持的配置
    print("\n📋 支持的分组配置:")
    for key, config in GROUPING_CONFIGS.items():
        print(f"\n  {key.upper()}:")
        print(f"    名称: {config.name}")
        print(f"    分组数: {config.num_groups}")
        print(f"    总Token数: {config.total_tokens}")
        print(f"    输出目录: {config.output_dir}")


if __name__ == "__main__":
    main()
