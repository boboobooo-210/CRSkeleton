#!/usr/bin/env python3
"""
10-Part流水线快速演示
展示如何使用10p配置进行骨架提取和重构
"""

import sys
import os
from pathlib import Path
import torch
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from tools.multi_group_skeleton_pipeline import create_pipeline


def demo_basic_usage():
    """演示1: 基本使用"""
    print("\n" + "="*80)
    print("演示 1: 基本使用 - 创建10p流水线")
    print("="*80)
    
    # 创建10p流水线
    pipeline = create_pipeline(grouping_type='10p')
    
    # 打印配置信息
    info = pipeline.get_model_info()
    print(f"\n✅ 流水线创建成功!")
    print(f"   分组类型: {info['grouping_type']}")
    print(f"   分组名称: {info['grouping_name']}")
    print(f"   语义分组数: {info['num_groups']}")
    print(f"   总词汇量: {info['total_tokens']} tokens")
    print(f"   输出目录: {info['output_dir']}")
    
    return pipeline


def demo_token_encoding(pipeline):
    """演示2: Token编码"""
    print("\n" + "="*80)
    print("演示 2: Token编码 - 骨架到离散token序列")
    print("="*80)
    
    # 创建一个简单的测试骨架（站立姿态）
    # 25个关节点 × 3维坐标
    test_skeleton = torch.tensor([
        [0.0, 0.0, 0.0],     # 0: 骨盆中心
        [0.0, 0.2, 0.0],     # 1: 脊柱
        [0.0, 0.5, 0.0],     # 2: 颈部
        [0.0, 0.6, 0.0],     # 3: 头顶
        [-0.2, 0.4, 0.0],    # 4: 左肩
        [-0.3, 0.2, 0.0],    # 5: 左肘
        [-0.35, 0.0, 0.0],   # 6: 左腕
        [-0.4, -0.05, 0.0],  # 7: 左手
        [0.2, 0.4, 0.0],     # 8: 右肩
        [0.3, 0.2, 0.0],     # 9: 右肘
        [0.35, 0.0, 0.0],    # 10: 右腕
        [0.4, -0.05, 0.0],   # 11: 右手
        [-0.1, -0.1, 0.0],   # 12: 左髋
        [-0.1, -0.3, 0.0],   # 13: 左膝
        [-0.1, -0.5, 0.0],   # 14: 左踝
        [-0.1, -0.6, 0.0],   # 15: 左脚
        [0.1, -0.1, 0.0],    # 16: 右髋
        [0.1, -0.3, 0.0],    # 17: 右膝
        [0.1, -0.5, 0.0],    # 18: 右踝
        [0.1, -0.6, 0.0],    # 19: 右脚
        [0.0, 0.45, 0.0],    # 20: 脊柱中段
        [-0.42, -0.1, 0.0],  # 21: 左手指1
        [-0.38, -0.08, 0.0], # 22: 左手指2
        [0.42, -0.1, 0.0],   # 23: 右手指1
        [0.38, -0.08, 0.0],  # 24: 右手指2
    ], dtype=torch.float32).unsqueeze(0).cuda()  # (1, 25, 3)
    
    print(f"📥 输入骨架形状: {test_skeleton.shape}")
    
    # 重构骨架（会自动编码为token）
    result = pipeline.reconstruct_skeleton(test_skeleton, return_tokens=True)
    
    # 查看token序列
    tokens = result['tokens']
    print(f"\n🎯 Token序列:")
    print(f"   形状: {tokens.shape}")  # 应该是 (1, 10)
    print(f"   内容: {tokens.cpu().numpy()[0]}")
    
    # 解释每个token
    group_names = ['head_neck', 'spine', 'left_arm', 'left_forearm', 
                   'right_arm', 'right_forearm', 'left_leg', 'left_foot',
                   'right_leg', 'right_foot']
    
    print(f"\n📊 Token详细信息 (10个语义分组):")
    for i, (token_id, group_name) in enumerate(zip(tokens.cpu().numpy()[0], group_names)):
        token_range = f"[{i*51}-{(i+1)*51-1}]"
        print(f"   {i+1:2d}. {group_name:<15} → Token {token_id:3d} (范围: {token_range})")
    
    # 查看重构结果
    reconstructed = result['reconstructed']
    print(f"\n🔄 重构骨架形状: {reconstructed.shape}")
    
    # 计算重构误差（确保两者在同一设备）
    if reconstructed.is_cuda:
        mse = torch.mean((test_skeleton - reconstructed) ** 2).item()
    else:
        mse = torch.mean((test_skeleton.cpu() - reconstructed) ** 2).item()
    print(f"📈 重构MSE误差: {mse:.6f}")
    
    return result


def demo_compare_configs():
    """演示3: 配置对比"""
    print("\n" + "="*80)
    print("演示 3: 配置对比 - 5p vs 8p vs 10p")
    print("="*80)
    
    configs = ['5p', '8p', '10p']
    results = {}
    
    # 创建相同的测试骨架
    test_skeleton = torch.randn(1, 25, 3).cuda()
    
    print(f"\n使用相同的测试骨架对比不同配置:")
    print(f"输入形状: {test_skeleton.shape}\n")
    
    for config_type in configs:
        try:
            # 创建流水线
            pipeline = create_pipeline(grouping_type=config_type)
            
            # 重构
            result = pipeline.reconstruct_skeleton(test_skeleton, return_tokens=True)
            
            # 记录结果
            info = pipeline.get_model_info()
            results[config_type] = {
                'tokens': result['tokens'],
                'reconstructed': result['reconstructed'],
                'num_groups': info['num_groups'],
                'tokens_per_group': info['tokens_per_group'],
                'total_tokens': info['total_tokens']
            }
            
            # 计算MSE（确保设备匹配）
            reconstructed = result['reconstructed']
            if reconstructed.is_cuda:
                mse = torch.mean((test_skeleton - reconstructed) ** 2).item()
            else:
                mse = torch.mean((test_skeleton.cpu() - reconstructed) ** 2).item()
            
            print(f"✅ {config_type.upper()}:")
            print(f"   分组数: {info['num_groups']}")
            print(f"   Token序列长度: {result['tokens'].shape[1]}")
            print(f"   总词汇量: {info['total_tokens']}")
            print(f"   重构MSE: {mse:.6f}")
            print()
            
        except Exception as e:
            print(f"❌ {config_type.upper()} 失败: {e}\n")
    
    # 对比分析
    if len(results) > 1:
        print("📊 对比总结:")
        print("-" * 60)
        print(f"{'配置':<8} {'分组数':<10} {'序列长度':<12} {'词汇量':<10}")
        print("-" * 60)
        for config_type, data in results.items():
            print(f"{config_type.upper():<8} {data['num_groups']:<10} "
                  f"{data['tokens'].shape[1]:<12} {data['total_tokens']:<10}")
        print("-" * 60)


def demo_advanced_usage(pipeline):
    """演示4: 高级用法"""
    print("\n" + "="*80)
    print("演示 4: 高级用法 - 访问中间结果")
    print("="*80)
    
    # 创建测试骨架
    test_skeleton = torch.randn(1, 25, 3).cuda()
    
    # 获取完整的重构结果
    result = pipeline.reconstruct_skeleton(test_skeleton, return_tokens=True)
    
    print("\n📦 可用的结果字段:")
    for key in result.keys():
        value = result[key]
        if isinstance(value, torch.Tensor):
            print(f"   • {key:<20} : Tensor {tuple(value.shape)}")
        else:
            print(f"   • {key:<20} : {type(value).__name__}")
    
    # 访问特定结果
    if 'base_reconstructed' in result:
        print("\n🎨 纯码本重建 vs 最终重建:")
        base = result['base_reconstructed']
        final = result['reconstructed']
        
        # 确保设备匹配
        if base.is_cuda and final.is_cuda:
            base_mse = torch.mean((test_skeleton - base) ** 2).item()
            final_mse = torch.mean((test_skeleton - final) ** 2).item()
        else:
            base_mse = torch.mean((test_skeleton.cpu() - base.cpu()) ** 2).item()
            final_mse = torch.mean((test_skeleton.cpu() - final.cpu()) ** 2).item()
        
        print(f"   纯码本MSE: {base_mse:.6f}")
        print(f"   最终MSE: {final_mse:.6f}")
        print(f"   残差改善: {(1 - final_mse/base_mse)*100:.1f}%")
    
    if 'residual_scale' in result:
        scale = result['residual_scale']
        print(f"\n⚖️  残差门控比例: {float(scale):.4f}")
        print(f"   (值越大，残差贡献越大)")
    
    if 'group_results' in result:
        group_results = result['group_results']
        print(f"\n🔍 分组结果数量: {len(group_results)}")
        print("   分组名称:", list(group_results.keys()))


def main():
    """主函数"""
    print("\n" + "🎬"*40)
    print("10-Part流水线快速演示")
    print("🎬"*40)
    
    # 演示1: 基本使用
    pipeline = demo_basic_usage()
    
    # 演示2: Token编码
    demo_token_encoding(pipeline)
    
    # 演示3: 配置对比
    demo_compare_configs()
    
    # 演示4: 高级用法
    demo_advanced_usage(pipeline)
    
    # 总结
    print("\n" + "="*80)
    print("✅ 演示完成！")
    print("="*80)
    print("\n💡 更多用法请参考:")
    print("   • tools/MULTI_GROUP_10P_INTEGRATION.md - 详细文档")
    print("   • tools/multi_group_skeleton_pipeline.py - 源代码")
    print("   • tools/test_10p_pipeline.py - 集成测试")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
