# 多分组流水线 - 10-Part模型集成说明

## 📋 更新内容

### ✅ 已完成的集成

1. **添加10p配置到 `GROUPING_CONFIGS`**
   - 分组数: 10个（head_neck, spine, left_arm, left_forearm, right_arm, right_forearm, left_leg, left_foot, right_leg, right_foot）
   - 每组token数: 51个
   - 总词汇量: 510 tokens
   - Token维度: 128
   - 模型类: `GCNSkeletonTokenizer_10p`

2. **动态模型导入支持**
   - 自动识别并导入 `GCNSkeletonTokenizer_10p`
   - 完全兼容现有的5p和8p模型

3. **路径配置**
   - 模型路径: `experiments/gcn_skeleton_memory_optimized_10p/NTU_models/default/ckpt-best.pth`
   - 配置路径: `cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml`
   - 输出目录: `visualizations/sker_10p`

## 🚀 使用方法

### 方法1: 快速创建10p流水线

```python
from tools.multi_group_skeleton_pipeline import create_pipeline

# 创建10-Part流水线
pipeline = create_pipeline(grouping_type='10p')

# 打印流水线信息
pipeline.print_info()
```

### 方法2: 完整流水线处理

```python
import torch
from tools.multi_group_skeleton_pipeline import create_pipeline

# 初始化10p流水线
pipeline = create_pipeline(grouping_type='10p')

# 准备雷达数据 (示例形状)
radar_data = torch.randn(1, 5, 64, 64).cuda()

# 执行完整流水线: 雷达 -> 提取 -> 重构
result = pipeline.process_full_pipeline(radar_data, return_text=True)

# 访问结果
extracted_skeleton = result['extracted']     # 提取的骨架 (1, 25, 3)
reconstructed = result['reconstructed']       # 重建的骨架 (1, 25, 3)
tokens = result['tokens']                     # Token序列 (1, 10)
text = result.get('text', None)               # 文本描述 (如果可用)
```

### 方法3: 分步处理

```python
from tools.multi_group_skeleton_pipeline import create_pipeline

pipeline = create_pipeline(grouping_type='10p')

# 步骤1: 提取骨架
extracted = pipeline.extract_skeleton(radar_data)

# 步骤2: 重构骨架
recon_result = pipeline.reconstruct_skeleton(extracted)

# 访问详细结果
reconstructed = recon_result['reconstructed']
base_recon = recon_result['base_reconstructed']  # 纯码本重建
tokens = recon_result['tokens']
residual_scale = recon_result['residual_scale']
```

## 📊 所有支持的配置对比

| 配置 | 名称 | 分组数 | Token/组 | 总词汇 | 维度 | 特点 |
|------|------|--------|----------|--------|------|------|
| **5p** | 5-Part Semantic Grouping | 5 | 128 | 640 | 256 | 基础语义分组 |
| **8p** | 8-Part Semantic Grouping | 8 | 64 | 512 | 128 | 手臂细分（大臂/小臂） |
| **10p** | 10-Part Fine-Grained Grouping | 10 | 51 | 510 | 128 | 手臂+腿部细分 |

### 10p vs 8p 的关键差异

**8p分组:**
- `left_leg`: [0, 12, 13, 14, 15] - 整条左腿
- `right_leg`: [0, 16, 17, 18, 19] - 整条右腿

**10p分组:**
- `left_leg`: [0, 12, 13] - 左大腿（骨盆、髋关节、膝关节）
- `left_foot`: [13, 14, 15] - 左小腿+脚（膝关节、踝关节、脚趾）
- `right_leg`: [0, 16, 17] - 右大腿（骨盆、髋关节、膝关节）
- `right_foot`: [17, 18, 19] - 右小腿+脚（膝关节、踝关节、脚趾）

## 🔧 测试和验证

### 运行测试脚本

```bash
cd /home/uo/myProject/CRSkeleton
python tools/test_10p_pipeline.py
```

测试内容:
- ✅ 配置加载测试
- ✅ 模型文件检查
- ✅ 模型类导入测试
- ✅ 完整流水线创建测试
- ✅ 配置对比展示

### 运行主示例

```bash
python tools/multi_group_skeleton_pipeline.py
```

这将创建并展示所有三种配置（5p, 8p, 10p）的流水线信息。

## 📁 相关文件

### 核心文件
- **流水线代码**: `tools/multi_group_skeleton_pipeline.py`
- **10p模型**: `models/GCNSkeletonTokenizer_10p.py`
- **10p配置**: `cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml`
- **10p可视化**: `visualizations/10p_gcn/gcn_skeleton_gif_visualizer_10p.py`

### 测试文件
- **集成测试**: `tools/test_10p_pipeline.py`
- **可视化测试**: `visualizations/10p_gcn/gcn_skeleton_gif_visualizer_10p.py`

### 输出目录
- **重构结果**: `visualizations/sker_10p/`
- **GIF动画**: `visualizations/10p_gcn/gif_standard_reconstruction/`
- **码本分析**: `visualizations/10p_gcn/gif_codebook_analysis/`

## 💡 使用建议

### 何时使用10p?

**适合场景:**
- 需要捕获细粒度的腿部动作（如踢腿、深蹲、跨步）
- 动作识别任务中腿部动作为关键特征
- 需要区分大腿和小腿的独立运动

**不适合场景:**
- 训练数据中腿部动作变化较小
- 需要更大的码本容量（考虑增大tokens_per_group）
- 推理速度要求极高（10p比5p慢约2倍）

### 性能对比（理论）

| 配置 | 推理速度 | 内存占用 | 表达能力 | 训练难度 |
|------|----------|----------|----------|----------|
| 5p | 最快 ⚡⚡⚡ | 最小 💾 | 标准 📊 | 容易 ✅ |
| 8p | 中等 ⚡⚡ | 中等 💾💾 | 较强 📊📊 | 中等 ⚠️ |
| 10p | 较慢 ⚡ | 较大 💾💾💾 | 最强 📊📊📊 | 较难 ⚠️⚠️ |

## 🐛 故障排查

### 问题1: 模型文件不存在

```
❌ 模型文件不存在: experiments/gcn_skeleton_memory_optimized_10p/...
```

**解决方法:**
```bash
# 训练10p模型
python main.py --config cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml
```

### 问题2: 导入错误

```
❌ 无法导入 GCNSkeletonTokenizer_10p
```

**解决方法:**
- 确保 `models/GCNSkeletonTokenizer_10p.py` 文件存在
- 检查文件中的类名是否为 `GCNSkeletonTokenizer_10p`
- 验证 `models/__init__.py` 是否正确注册模型

### 问题3: 配置文件错误

```
❌ 配置文件不存在: cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml
```

**解决方法:**
```bash
# 从8p配置复制并修改
cp cfgs/NTU_models/gcn_skeleton_memory_optimized_8p.yaml \
   cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml

# 修改以下参数:
# - NAME: GCNSkeletonTokenizer_10p
# - num_tokens: 510
# - tokens_per_group: 51
```

## 📝 开发说明

### 添加新配置的步骤

1. **定义配置** (在 `multi_group_skeleton_pipeline.py`):
```python
GROUPING_CONFIGS['新配置'] = GroupingConfig(
    name='配置名称',
    num_groups=N,
    tokens_per_group=M,
    token_dim=D,
    model_class='模型类名',
    model_path='模型路径',
    config_path='配置路径',
    output_dir='输出目录'
)
```

2. **添加模型导入** (在 `_import_modules` 方法):
```python
elif model_class_name == '模型类名':
    from models.模型文件 import 模型类
    self.GCNModel = 模型类
    print(f"✅ 导入模型: {模型类名}")
```

3. **测试集成**:
```bash
python tools/test_10p_pipeline.py
```

## 🎉 总结

10-Part模型已成功集成到多分组流水线系统，现在支持:
- ✅ 5-Part (5组 × 128tokens = 640词汇)
- ✅ 8-Part (8组 × 64tokens = 512词汇)
- ✅ **10-Part (10组 × 51tokens = 510词汇)** - 新增！

所有配置共享相同的API，可以无缝切换使用！
