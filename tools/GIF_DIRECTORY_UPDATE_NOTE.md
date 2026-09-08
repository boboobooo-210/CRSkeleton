# 10p模型GIF输出目录修改说明

## 📝 修改内容

将10p模型的GIF输出目录从 `gif_10p` 修改为 `gif_10p_leg`，以标识这是使用**腿部动作过采样**训练的优化版本。

## 🔧 修改的文件

### 1. `tools/run_multi_group_pipeline.py`

#### 修改位置 #1: `generate_gif_animation()` 函数
```python
# 原来：
gif_output_dir = os.path.join(output_dir, f"gif_{grouping_type}")

# 修改为：
if grouping_type == '10p':
    gif_output_dir = os.path.join(output_dir, f"gif_10p_leg")
else:
    gif_output_dir = os.path.join(output_dir, f"gif_{grouping_type}")
```

#### 修改位置 #2: `process_with_grouping_gif()` 函数
```python
# 原来：
output_dir = os.path.join(output_base_dir, f"gif_{grouping_type}")

# 修改为：
if grouping_type == '10p':
    output_dir = os.path.join(output_base_dir, f"gif_10p_leg")
else:
    output_dir = os.path.join(output_base_dir, f"gif_{grouping_type}")
```

#### 修改位置 #3: `compare_groupings_gif()` 函数
```python
# 原来：
all_stats[grouping_type] = f"gif_{grouping_type}/"

# 修改为：
if grouping_type == '10p':
    all_stats[grouping_type] = f"gif_10p_leg/"
else:
    all_stats[grouping_type] = f"gif_{grouping_type}/"
```

## 📂 目录结构变化

### 修改前
```
visualizations/
├── gif_5p/           # 5分组模型
├── gif_8p/           # 8分组模型
└── gif_10p/          # 10分组模型
```

### 修改后
```
visualizations/
├── gif_5p/           # 5分组模型
├── gif_8p/           # 8分组模型
└── gif_10p_leg/      # 10分组模型（腿部过采样优化版本）⭐
```

## 🎯 命名原因

使用 `gif_10p_leg` 的原因：

1. **标识优化特性**: `leg` 后缀明确表示这是针对腿部动作优化的版本
2. **区分不同版本**: 如果未来有其他10p变体，可以清晰区分：
   - `gif_10p_leg` - 腿部过采样版本
   - `gif_10p_v2` - 其他优化版本
   - `gif_10p_baseline` - 基线版本
3. **与训练策略对应**: 训练时使用了腿部动作过采样，输出目录名应体现这一点

## 🚀 使用方式

### 生成10p模型的GIF（自动使用新目录）
```bash
# 方式1: 只生成10p
python tools/run_multi_group_pipeline.py --mode 10p

# 方式2: 生成所有模型（包括10p）
python tools/run_multi_group_pipeline.py --mode all

# 方式3: 对比模式
python tools/run_multi_group_pipeline.py --mode compare
```

### 查看生成的GIF
```bash
# 10p模型的GIF（腿部过采样版本）
ls visualizations/gif_10p_leg/

# 其他模型的GIF
ls visualizations/gif_5p/
ls visualizations/gif_8p/
```

### 查看统计信息
```bash
# 10p模型的统计
cat visualizations/gif_10p_leg/gif_statistics.json

# 对比所有模型
cat visualizations/grouping_comparison_gif.json
```

## 📊 对比建议

如果你之前使用原始10p模型生成过GIF（保存在 `gif_10p/`），现在可以：

1. **保留旧版本**: 将 `gif_10p/` 重命名为 `gif_10p_baseline/` 作为基线对比
2. **生成新版本**: 运行脚本生成 `gif_10p_leg/`（过采样优化版本）
3. **对比效果**: 
   ```bash
   # 对比同一样本的重构效果
   # 基线版本（未过采样）
   visualizations/gif_10p_baseline/skeleton_reconstruction_sequence_01.gif
   
   # 优化版本（腿部过采样）
   visualizations/gif_10p_leg/skeleton_reconstruction_sequence_01.gif
   ```

## ✅ 验证修改

运行以下命令验证修改是否生效：

```bash
# 运行10p模式
python tools/run_multi_group_pipeline.py --mode 10p

# 检查目录是否正确创建
ls -la visualizations/ | grep gif_10p_leg

# 检查GIF文件是否生成
ls visualizations/gif_10p_leg/*.gif
```

预期输出：
```
✅ 目录创建: visualizations/gif_10p_leg/
✅ GIF文件: skeleton_reconstruction_sequence_01.gif
✅ 统计文件: gif_statistics.json
```

---

**修改日期**: 2025-11-15  
**修改目的**: 标识10p模型使用了腿部动作过采样优化  
**影响范围**: 仅影响GIF输出目录名，不影响模型功能
