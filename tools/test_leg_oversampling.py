#!/usr/bin/env python3
"""
腿部动作过采样验证脚本
测试过采样功能是否正常工作
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.GCNSkeletonTokenizer_10p import (
    get_action_sample_weight,
    extract_action_id_from_filename,
    LEG_INTENSIVE_ACTIONS,
    LEG_MODERATE_ACTIONS,
    LEG_ACTION_SAMPLE_WEIGHTS
)


def test_action_extraction():
    """测试动作ID提取功能"""
    print("\n" + "="*80)
    print("测试 1: 动作ID提取")
    print("="*80)
    
    test_cases = [
        'S001C001P001R001A024.h5',
        'S010C002P015R002A080.h5',
        'A027',
        'test_A099_data.npy',
        'A001.skeleton',
    ]
    
    for filename in test_cases:
        action_id = extract_action_id_from_filename(filename)
        weight = get_action_sample_weight(action_id) if action_id else None
        
        if action_id in LEG_INTENSIVE_ACTIONS:
            category = "🟢 高强度腿部"
        elif action_id in LEG_MODERATE_ACTIONS:
            category = "🟡 中强度腿部"
        else:
            category = "⚪ 普通动作"
        
        print(f"文件: {filename:<40} → A{action_id:03d} | {category} | 权重: {weight}x")
    
    print("\n✅ 动作ID提取测试完成")


def test_weight_distribution():
    """测试权重分布"""
    print("\n" + "="*80)
    print("测试 2: 权重分布统计")
    print("="*80)
    
    # 统计所有120个动作的权重分布
    intensive_count = 0
    moderate_count = 0
    normal_count = 0
    
    total_weight = 0
    
    for action_id in range(1, 121):
        weight = get_action_sample_weight(action_id)
        total_weight += weight
        
        if action_id in LEG_INTENSIVE_ACTIONS:
            intensive_count += 1
        elif action_id in LEG_MODERATE_ACTIONS:
            moderate_count += 1
        else:
            normal_count += 1
    
    print(f"\n📊 动作类别分布 (总计120个):")
    print(f"   🟢 高强度腿部动作: {intensive_count:3d} 个 ({intensive_count/120*100:5.1f}%) | 权重: {LEG_ACTION_SAMPLE_WEIGHTS['intensive']}x")
    print(f"   🟡 中强度腿部动作: {moderate_count:3d} 个 ({moderate_count/120*100:5.1f}%) | 权重: {LEG_ACTION_SAMPLE_WEIGHTS['moderate']}x")
    print(f"   ⚪ 普通动作:        {normal_count:3d} 个 ({normal_count/120*100:5.1f}%) | 权重: {LEG_ACTION_SAMPLE_WEIGHTS['normal']}x")
    
    # 计算过采样后的有效分布
    intensive_effective = intensive_count * LEG_ACTION_SAMPLE_WEIGHTS['intensive']
    moderate_effective = moderate_count * LEG_ACTION_SAMPLE_WEIGHTS['moderate']
    normal_effective = normal_count * LEG_ACTION_SAMPLE_WEIGHTS['normal']
    total_effective = intensive_effective + moderate_effective + normal_effective
    
    print(f"\n📈 过采样后的有效分布:")
    print(f"   🟢 高强度腿部动作: {intensive_effective:6.1f} 样本 ({intensive_effective/total_effective*100:5.1f}%)")
    print(f"   🟡 中强度腿部动作: {moderate_effective:6.1f} 样本 ({moderate_effective/total_effective*100:5.1f}%)")
    print(f"   ⚪ 普通动作:        {normal_effective:6.1f} 样本 ({normal_effective/total_effective*100:5.1f}%)")
    
    print(f"\n💡 腿部动作总占比: {(intensive_effective + moderate_effective)/total_effective*100:.1f}%")
    print(f"   (从原始的 {(intensive_count + moderate_count)/120*100:.1f}% 提升到 {(intensive_effective + moderate_effective)/total_effective*100:.1f}%)")
    
    print("\n✅ 权重分布测试完成")


def test_specific_actions():
    """测试特定的腿部动作"""
    print("\n" + "="*80)
    print("测试 3: 特定腿部动作详情")
    print("="*80)
    
    # NTU动作名称映射（部分）
    action_names = {
        8: "sitting down (坐下)",
        9: "standing up (站起)",
        24: "kicking something (踢东西)",
        27: "jump up (跳跃)",
        80: "squat down (深蹲)",
        99: "running on the spot (原地跑)",
        100: "butt kicks (后踢腿)",
        102: "side kick (侧踢)",
    }
    
    print("\n🟢 高强度腿部动作示例:")
    for action_id in [8, 9, 24, 27, 80, 99, 100, 102]:
        weight = get_action_sample_weight(action_id)
        name = action_names.get(action_id, "")
        print(f"   A{action_id:03d}: {name:<40} | 权重: {weight}x")
    
    # 中强度动作
    action_names_moderate = {
        6: "pickup (捡起)",
        64: "bounce ball (拍球)",
        92: "move heavy objects (搬重物)",
    }
    
    print("\n🟡 中强度腿部动作示例:")
    for action_id in [6, 64, 92]:
        weight = get_action_sample_weight(action_id)
        name = action_names_moderate.get(action_id, "")
        print(f"   A{action_id:03d}: {name:<40} | 权重: {weight}x")
    
    # 普通动作对比
    action_names_normal = {
        1: "drink water (喝水)",
        10: "clapping (鼓掌)",
        23: "hand waving (挥手)",
    }
    
    print("\n⚪ 普通动作示例 (对比):")
    for action_id in [1, 10, 23]:
        weight = get_action_sample_weight(action_id)
        name = action_names_normal.get(action_id, "")
        print(f"   A{action_id:03d}: {name:<40} | 权重: {weight}x")
    
    print("\n✅ 特定动作测试完成")


def simulate_sampling():
    """模拟采样过程"""
    print("\n" + "="*80)
    print("测试 4: 模拟采样过程")
    print("="*80)
    
    import random
    random.seed(42)
    
    # 模拟数据集：120个动作各10个样本
    dataset_actions = []
    for action_id in range(1, 121):
        dataset_actions.extend([action_id] * 10)
    
    print(f"\n📦 模拟数据集: {len(dataset_actions)} 个样本")
    print(f"   (120个动作 × 10个样本/动作)")
    
    # 统计原始分布
    original_intensive = sum(1 for a in dataset_actions if a in LEG_INTENSIVE_ACTIONS)
    original_moderate = sum(1 for a in dataset_actions if a in LEG_MODERATE_ACTIONS)
    
    print(f"\n📊 原始分布:")
    print(f"   高强度腿部: {original_intensive:4d} ({original_intensive/len(dataset_actions)*100:5.1f}%)")
    print(f"   中强度腿部: {original_moderate:4d} ({original_moderate/len(dataset_actions)*100:5.1f}%)")
    
    # 模拟加权采样
    weights = [get_action_sample_weight(a) for a in dataset_actions]
    
    # 采样10000次
    sampled_actions = random.choices(dataset_actions, weights=weights, k=10000)
    
    sampled_intensive = sum(1 for a in sampled_actions if a in LEG_INTENSIVE_ACTIONS)
    sampled_moderate = sum(1 for a in sampled_actions if a in LEG_MODERATE_ACTIONS)
    
    print(f"\n📈 采样后分布 (10000次采样):")
    print(f"   高强度腿部: {sampled_intensive:4d} ({sampled_intensive/len(sampled_actions)*100:5.1f}%)")
    print(f"   中强度腿部: {sampled_moderate:4d} ({sampled_moderate/len(sampled_actions)*100:5.1f}%)")
    
    print(f"\n💡 提升效果:")
    print(f"   高强度: {original_intensive/len(dataset_actions)*100:.1f}% → {sampled_intensive/len(sampled_actions)*100:.1f}% "
          f"(+{(sampled_intensive/len(sampled_actions) - original_intensive/len(dataset_actions))*100:.1f}%)")
    print(f"   中强度: {original_moderate/len(dataset_actions)*100:.1f}% → {sampled_moderate/len(sampled_actions)*100:.1f}% "
          f"(+{(sampled_moderate/len(sampled_actions) - original_moderate/len(dataset_actions))*100:.1f}%)")
    
    print("\n✅ 采样模拟测试完成")


def print_action_lists():
    """打印所有腿部动作列表"""
    print("\n" + "="*80)
    print("附录: 完整腿部动作列表")
    print("="*80)
    
    print(f"\n🟢 高强度腿部动作 ({len(LEG_INTENSIVE_ACTIONS)}个):")
    print(f"   {LEG_INTENSIVE_ACTIONS}")
    
    print(f"\n🟡 中强度腿部动作 ({len(LEG_MODERATE_ACTIONS)}个):")
    print(f"   {LEG_MODERATE_ACTIONS}")
    
    # NTU动作完整列表（仅显示腿部相关）
    print("\n📝 腿部动作详细说明:")
    
    leg_action_details = {
        8: "sitting down - 髋关节+膝关节大角度弯曲",
        9: "standing up - 腿部完全伸展，重心上移",
        16: "wear a shoe - 单腿支撑，另一腿抬起",
        17: "take off a shoe - 单腿支撑，腿部弯曲",
        24: "kicking something - 单腿大幅前摆",
        26: "hopping - 单脚跳，动态平衡",
        27: "jump up - 双腿蹬地+空中+落地",
        42: "staggering - 腿部不规则移动",
        43: "falling - 腿部失控",
        51: "kicking other person - 单腿大幅踢击",
        59: "walking towards - 持续行走",
        60: "walking apart - 持续行走",
        80: "squat down - 膝盖大角度弯曲(>90°)",
        99: "running on the spot - 腿部快速交替",
        100: "butt kicks - 小腿大幅后摆至臀部",
        101: "cross toe touch - 腿部交叉伸展",
        102: "side kick - 腿部侧向大幅摆动",
        111: "step on foot - 抬腿踩踏",
        
        5: "drop - 可能下蹲捡拾",
        6: "pickup - 下蹲或弯腰",
        25: "reach into pocket - 重心转移",
        63: "shoot at basket - 轻微跳跃",
        64: "bounce ball - 下蹲+起立循环",
        87: "put on bag - 身体调整",
        88: "take off bag - 身体调整",
        92: "move heavy objects - 腿部发力支撑",
        97: "arm circles - 下半身稳定",
        98: "arm swings - 腿部配合",
        104: "stretch oneself - 全身拉伸",
        108: "knock over - 腿部冲击发力",
        114: "carry with other person - 腿部协同用力",
    }
    
    for action_id in sorted(leg_action_details.keys()):
        category = "🟢" if action_id in LEG_INTENSIVE_ACTIONS else "🟡"
        print(f"   {category} A{action_id:03d}: {leg_action_details[action_id]}")


def main():
    """主函数"""
    print("\n" + "🎯"*40)
    print("腿部动作过采样功能验证")
    print("🎯"*40)
    
    # 运行所有测试
    test_action_extraction()
    test_weight_distribution()
    test_specific_actions()
    simulate_sampling()
    print_action_lists()
    
    # 总结
    print("\n" + "="*80)
    print("✅ 所有测试完成！")
    print("="*80)
    
    print("\n📚 接下来的步骤:")
    print("   1. 查看使用指南: models/LEG_OVERSAMPLING_GUIDE.md")
    print("   2. 在训练脚本中集成加权采样器")
    print("   3. 重新训练10p模型")
    print("   4. 对比重构质量（特别是腿部动作）")
    
    print("\n💡 预期效果:")
    print("   • 腿部动作在训练中的占比从 ~15% 提升到 ~35%")
    print("   • Codebook学习到更多样的腿部姿态")
    print("   • 腿部运动动作的重构MSE降低 30%+")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
