#!/usr/bin/env python3
"""
快速测试多分组流水线
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from tools.multi_group_skeleton_pipeline import create_pipeline, GROUPING_CONFIGS

def main():
    print("\n" + "=" * 80)
    print("快速测试多分组流水线")
    print("=" * 80)
    
    # 测试所有配置
    for grouping_type in GROUPING_CONFIGS.keys():
        print(f"\n{'='*80}")
        print(f"测试 {grouping_type.upper()} 配置")
        print(f"{'='*80}")
        
        try:
            pipeline = create_pipeline(grouping_type=grouping_type)
            pipeline.print_info()
            print(f"✅ {grouping_type.upper()} 流水线初始化成功!")
        except Exception as e:
            print(f"❌ {grouping_type.upper()} 流水线初始化失败: {e}")
    
    print("\n" + "=" * 80)
    print("✅ 所有测试完成!")
    print("=" * 80)

if __name__ == "__main__":
    main()
