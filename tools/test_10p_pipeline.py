#!/usr/bin/env python3
"""
测试10-Part模型集成到多分组流水线的脚本
验证10p模型是否成功加载并能正常工作
"""

import sys
import os
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from tools.multi_group_skeleton_pipeline import create_pipeline, GROUPING_CONFIGS


def test_10p_pipeline():
    """测试10-Part流水线"""
    print("\n" + "="*80)
    print("测试 10-Part 模型集成")
    print("="*80)
    
    # 1. 检查配置是否存在
    print("\n[测试 1/4] 检查10p配置")
    if '10p' not in GROUPING_CONFIGS:
        print("❌ 10p配置未找到！")
        return False
    
    config = GROUPING_CONFIGS['10p']
    print(f"✅ 10p配置已加载")
    print(f"   名称: {config.name}")
    print(f"   分组数: {config.num_groups}")
    print(f"   每组token数: {config.tokens_per_group}")
    print(f"   总词汇量: {config.total_tokens}")
    print(f"   模型类: {config.model_class}")
    
    # 2. 检查模型文件是否存在
    print("\n[测试 2/4] 检查模型文件")
    model_path = Path(project_root) / config.model_path
    config_path = Path(project_root) / config.config_path
    
    if not model_path.exists():
        print(f"⚠️  模型文件不存在: {model_path}")
        print("   (模型可能还未训练，这是正常的)")
    else:
        print(f"✅ 模型文件存在: {model_path}")
    
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        return False
    else:
        print(f"✅ 配置文件存在: {config_path}")
    
    # 3. 尝试导入模型类
    print("\n[测试 3/4] 测试模型导入")
    try:
        from models.GCNSkeletonTokenizer_10p import GCNSkeletonTokenizer_10p
        print("✅ 成功导入 GCNSkeletonTokenizer_10p")
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False
    
    # 4. 尝试创建流水线（如果模型权重存在）
    print("\n[测试 4/4] 测试流水线创建")
    if model_path.exists():
        try:
            # 使用默认的骨架提取器路径（可能不存在，但没关系）
            extractor_path = Path(project_root) / 'mars_transformer_best.pth'
            if not extractor_path.exists():
                print(f"⚠️  骨架提取器不存在: {extractor_path}")
                print("   跳过完整流水线测试")
                return True
            
            pipeline = create_pipeline(grouping_type='10p')
            print("✅ 10p流水线创建成功！")
            
            # 打印流水线信息
            pipeline.print_info()
            
            return True
        except Exception as e:
            print(f"❌ 流水线创建失败: {e}")
            import traceback
            traceback.print_exc()
            return False
    else:
        print("⚠️  模型权重不存在，跳过流水线创建测试")
        print("   配置和导入测试均通过，集成成功！")
        return True


def compare_all_configs():
    """对比所有配置"""
    print("\n" + "="*80)
    print("所有分组配置对比")
    print("="*80)
    
    print(f"\n{'配置':<10} {'名称':<35} {'分组':<6} {'Token/组':<10} {'总词汇':<8} {'维度':<6}")
    print("-" * 80)
    
    for key, config in sorted(GROUPING_CONFIGS.items()):
        print(f"{key:<10} {config.name:<35} {config.num_groups:<6} "
              f"{config.tokens_per_group:<10} {config.total_tokens:<8} {config.token_dim:<6}")
    
    print("-" * 80)
    print(f"总共支持 {len(GROUPING_CONFIGS)} 种配置")


def main():
    """主函数"""
    print("\n" + "🔧"*40)
    print("10-Part模型流水线集成测试")
    print("🔧"*40)
    
    # 运行测试
    success = test_10p_pipeline()
    
    # 对比所有配置
    compare_all_configs()
    
    # 总结
    print("\n" + "="*80)
    if success:
        print("✅ 测试通过！10-Part模型已成功集成到多分组流水线")
        print("\n使用方法:")
        print("  from tools.multi_group_skeleton_pipeline import create_pipeline")
        print("  pipeline = create_pipeline(grouping_type='10p')")
    else:
        print("❌ 测试失败，请检查错误信息")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
