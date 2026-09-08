# 多分组骨架重构流水线

## 概述

多分组骨架重构流水线是一个灵活、可扩展的框架，支持不同分组配置的GCN重构模型。当前支持5-Part和8-Part两种语义分组方式，并且可以轻松扩展到更多分组配置。

## 架构设计

### 核心组件

```
多分组流水线
├── 骨架提取模块 (共用)
│   └── MARS Transformer → 19关节MARS骨架
├── 关节映射模块 (共用)
│   └── Enhanced Mapper → 25关节NTU骨架
├── GCN重构模块 (可配置)
│   ├── 5-Part: GCNSkeletonTokenizer (640 tokens)
│   └── 8-Part: GCNSkeletonTokenizer_8p (512 tokens)
└── 输出目录 (分组独立)
    ├── visualizations/sker_5p/
    └── visualizations/sker_8p/
```

### 设计特点

1. **模块化设计**: 提取器、映射器、重构器相互独立
2. **配置化管理**: 通过`GroupingConfig`统一管理不同分组的配置
3. **良好扩展性**: 只需添加新的配置即可支持新的分组方式
4. **资源共享**: 提取器和映射器在不同分组间共享，节省资源

## 支持的分组配置

### 5-Part 语义分组

```python
GroupingConfig(
    name='5-Part Semantic Grouping',
    num_groups=5,                    # 5个语义组
    tokens_per_group=128,            # 每组128个token
    token_dim=256,                   # Token维度256
    total_tokens=640,                # 总词汇量640
    model_class='GCNSkeletonTokenizer',
    model_path='experiments/gcn_skeleton_memory_optimized/NTU_models/default/ckpt-best.pth',
    config_path='cfgs/NTU_models/gcn_skeleton_memory_optimized.yaml',
    output_dir='visualizations/sker_5p'
)
```

**语义分组**:
- head_spine: 头部和脊柱 [0,1,2,3,20]
- left_arm: 左臂 [4,5,6,7,21,22]
- right_arm: 右臂 [8,9,10,11,23,24]
- left_leg: 左腿 [12,13,14,15]
- right_leg: 右腿 [16,17,18,19]

### 8-Part 语义分组

```python
GroupingConfig(
    name='8-Part Semantic Grouping',
    num_groups=8,                    # 8个语义组
    tokens_per_group=64,             # 每组64个token
    token_dim=128,                   # Token维度128
    total_tokens=512,                # 总词汇量512
    model_class='GCNSkeletonTokenizer_8p',
    model_path='experiments/gcn_skeleton_memory_optimized_8p/NTU_models/default/ckpt-best.pth',
    config_path='cfgs/NTU_models/gcn_skeleton_memory_optimized_8p.yaml',
    output_dir='visualizations/sker_8p'
)
```

**语义分组** (更细粒度):
- head_neck: 头颈 [2,3,20]
- spine: 脊柱 [0,1,2,20] (与head_neck重叠)
- left_arm: 左大臂 [4,5]
- left_forearm: 左小臂 [5,6,7,21,22] (与left_arm重叠)
- right_arm: 右大臂 [8,9]
- right_forearm: 右小臂 [9,10,11,23,24] (与right_arm重叠)
- left_leg: 左腿 [12,13,14,15]
- right_leg: 右腿 [16,17,18,19]

## 使用方法

### 1. 基本使用

```python
from tools.multi_group_skeleton_pipeline import create_pipeline

# 创建5-Part流水线
pipeline_5p = create_pipeline(grouping_type='5p')

# 创建8-Part流水线
pipeline_8p = create_pipeline(grouping_type='8p')
```

### 2. 处理单个样本

```python
import torch

# 准备雷达数据 (B, seq_len, 5, H, W)
radar_data = torch.randn(1, 30, 5, 32, 32).cuda()

# 执行完整流水线
results = pipeline_5p.process_full_pipeline(
    radar_data,
    return_text=True  # 是否生成文本描述
)

# 访问结果
extracted_skeleton = results['extracted']      # 提取的骨架
reconstructed = results['reconstructed']        # 重构的骨架
tokens = results['tokens']                      # Token序列
vq_loss = results['vq_loss']                   # VQ损失
```

### 3. 单独使用各个模块

```python
# 只提取骨架
skeleton = pipeline_5p.extract_skeleton(radar_data)

# 只重构骨架
recon_results = pipeline_5p.reconstruct_skeleton(skeleton)

# 获取输出目录
output_dir = pipeline_5p.get_output_directory()
```

### 4. 运行示例脚本

```bash
# 处理5-Part模型
python tools/demo_multi_group_pipeline.py --grouping 5p --visualize

# 处理8-Part模型
python tools/demo_multi_group_pipeline.py --grouping 8p --visualize

# 对比两种模型
python tools/demo_multi_group_pipeline.py --grouping both --visualize

# 指定数据和样本
python tools/demo_multi_group_pipeline.py \
    --data-dir /path/to/MARS/data \
    --sample-idx 10 \
    --grouping both \
    --visualize
```

### 5. 获取模型信息

```python
# 打印流水线信息
pipeline_5p.print_info()

# 获取模型信息字典
info = pipeline_5p.get_model_info()
print(f"分组类型: {info['grouping_type']}")
print(f"总词汇量: {info['total_tokens']}")
print(f"输出目录: {info['output_dir']}")
```

## 文件结构

```
tools/
├── multi_group_skeleton_pipeline.py    # 多分组流水线核心实现
├── demo_multi_group_pipeline.py        # 使用示例脚本
└── skeleton_extraction_reconstruction_pipeline.py  # 原始流水线(保留)

visualizations/
├── sker_5p/                            # 5-Part输出目录
│   └── reconstruction_*.png
├── sker_8p/                            # 8-Part输出目录
│   └── reconstruction_*.png
└── comparison_5p_vs_8p_*.png          # 对比可视化

experiments/
├── gcn_skeleton_memory_optimized/      # 5-Part模型权重
│   └── NTU_models/default/ckpt-best.pth
└── gcn_skeleton_memory_optimized_8p/   # 8-Part模型权重
    └── NTU_models/default/ckpt-best.pth
```

## 扩展新的分组配置

要添加新的分组配置（例如10-Part），只需：

### 1. 训练新的模型

```bash
# 修改配置文件
cp cfgs/NTU_models/gcn_skeleton_memory_optimized_8p.yaml \
   cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml

# 修改配置中的参数
# - num_groups: 10
# - tokens_per_group: 50
# - total_tokens: 500

# 训练模型
python main.py --config cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml
```

### 2. 创建模型类

```python
# models/GCNSkeletonTokenizer_10p.py
@MODELS.register_module()
class GCNSkeletonTokenizer_10p(nn.Module):
    """10-Part语义分组的GCN Tokenizer"""
    def __init__(self, config=None, **kwargs):
        super().__init__()
        # 定义10个语义组的关节分配
        self.semantic_groups = {
            'head': [3],
            'neck': [2, 20],
            'spine': [0, 1],
            'left_upper_arm': [4],
            'left_lower_arm': [5, 6, 7, 21, 22],
            # ... 更多分组
        }
        # ... 其他实现
```

### 3. 添加配置

```python
# 在 tools/multi_group_skeleton_pipeline.py 中添加
GROUPING_CONFIGS['10p'] = GroupingConfig(
    name='10-Part Semantic Grouping',
    num_groups=10,
    tokens_per_group=50,
    token_dim=128,
    model_class='GCNSkeletonTokenizer_10p',
    model_path='experiments/gcn_skeleton_memory_optimized_10p/NTU_models/default/ckpt-best.pth',
    config_path='cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml',
    output_dir='visualizations/sker_10p'
)
```

### 4. 使用新配置

```python
# 立即可用，无需修改其他代码
pipeline_10p = create_pipeline(grouping_type='10p')
results = pipeline_10p.process_full_pipeline(radar_data)
```

## 对比分析

### 5-Part vs 8-Part

| 特性 | 5-Part | 8-Part | 说明 |
|------|--------|--------|------|
| 语义分组数 | 5 | 8 | 8-Part更细粒度 |
| 每组Token | 128 | 64 | 8-Part更紧凑 |
| Token维度 | 256 | 128 | 8-Part更轻量 |
| 总词汇量 | 640 | 512 | 8-Part更小 |
| 关节重叠 | 无 | 有 | 8-Part有肘部和颈部重叠 |
| 模型参数 | 1.5M | 1.3M | 8-Part参数更少 |
| 表达能力 | 粗粒度 | 细粒度 | 8-Part分组更精细 |

### 性能对比

根据测试结果：
- **5-Part**: 适合快速原型和较简单的动作
- **8-Part**: 更适合精细动作识别，尤其是手臂和头部动作

## API 参考

### MultiGroupSkeletonPipeline

**初始化参数**:
- `extractor_model_path` (str): 骨架提取器模型路径
- `grouping_type` (str): 分组类型 ('5p', '8p', etc.)
- `use_enhanced_mapping` (bool): 是否使用增强关节映射，默认True

**主要方法**:
- `extract_skeleton(radar_data)`: 从雷达数据提取骨架
- `reconstruct_skeleton(skeleton, return_tokens)`: 重构骨架
- `process_full_pipeline(radar_data, return_text)`: 执行完整流水线
- `get_output_directory()`: 获取输出目录
- `get_model_info()`: 获取模型信息
- `print_info()`: 打印流水线信息

### GroupingConfig

**属性**:
- `name`: 配置名称
- `num_groups`: 语义分组数量
- `tokens_per_group`: 每组Token数量
- `token_dim`: Token维度
- `total_tokens`: 总词汇量
- `model_class`: 模型类名
- `model_path`: 模型权重路径
- `config_path`: 配置文件路径
- `output_dir`: 输出目录路径

## 常见问题

### Q: 如何选择使用哪种分组？
A: 
- 如果需要快速原型或处理简单动作，使用5-Part
- 如果需要精细的动作识别或分析手臂动作，使用8-Part
- 如果要开发自定义应用，可以训练自己的分组配置

### Q: 可以同时使用多个分组吗？
A: 可以，每个Pipeline实例是独立的，可以创建多个：
```python
pipeline_5p = create_pipeline('5p')
pipeline_8p = create_pipeline('8p')
```

### Q: 输出结果保存在哪里？
A: 根据分组配置，输出保存在：
- 5-Part: `visualizations/sker_5p/`
- 8-Part: `visualizations/sker_8p/`

### Q: 如何添加自定义的后处理？
A: 继承`MultiGroupSkeletonPipeline`类并重写相应方法：
```python
class CustomPipeline(MultiGroupSkeletonPipeline):
    def process_full_pipeline(self, radar_data, **kwargs):
        results = super().process_full_pipeline(radar_data, **kwargs)
        # 添加自定义后处理
        results['custom'] = self.custom_postprocess(results)
        return results
```

## 更新日志

### v1.0 (2025-11-11)
- ✅ 初始版本发布
- ✅ 支持5-Part和8-Part两种分组配置
- ✅ 完整的流水线实现
- ✅ 示例脚本和文档

### 未来计划
- [ ] 支持更多分组配置 (10-Part, 12-Part)
- [ ] 批处理优化
- [ ] 实时处理模式
- [ ] 更多可视化选项
- [ ] 性能profiling工具

## 相关文档

- [8-Part模型训练指南](../TRAINING_8P_MODEL.md)
- [8-Part可视化说明](../visualizations/8p_gcn/README.md)
- [Matplotlib内存修复](../MATPLOTLIB_MEMORY_FIX.md)

## 贡献

欢迎贡献新的分组配置或改进建议！

## 许可

与主项目保持一致
