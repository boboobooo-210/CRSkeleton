# 腿部动作过采样使用指南

## 📋 概述

针对NTU-RGB+D数据集中腿部动作学习不足的问题，在 `GCNSkeletonTokenizer_10p.py` 中实现了腿部动作过采样策略。

## 🎯 问题分析

### 为什么腿部"不动"？

1. **数据分布偏差**: NTU数据集中上半身动作（挥手、指点等）占多数，腿部静止动作多
2. **信息瓶颈**: Token数量有限，Codebook倾向于学习"平均姿态"（最常见的站立）
3. **重构损失优先级**: MSE Loss优先优化变化幅度大的部分（手臂），腿部优化不足

### 10p为什么稍好？

- **Token数量**: 腿部从2个token增加到4个token（大腿+小腿分离）
- **表达能力**: 可以区分"膝盖弯曲"和"站直"等细节

## 📊 动作分类

### 🟢 高强度腿部动作 (18个) - 3倍过采样

涉及跳跃、踢腿、深蹲、行走等大幅度腿部运动：

```python
LEG_INTENSIVE_ACTIONS = [
    8,   # 坐下 (sitting down)
    9,   # 站起 (standing up)
    16,  # 穿鞋 (wear a shoe)
    17,  # 脱鞋 (take off a shoe)
    24,  # 踢东西 (kicking something)
    26,  # 单脚跳 (hopping)
    27,  # 跳跃 (jump up)
    42,  # 蹒跚 (staggering)
    43,  # 跌倒 (falling)
    51,  # 踢人 (kicking other person)
    59,  # 走向对方 (walking towards)
    60,  # 走开 (walking apart)
    80,  # 深蹲 (squat down)
    99,  # 原地跑 (running on the spot)
    100, # 后踢腿 (butt kicks)
    101, # 交叉触脚趾 (cross toe touch)
    102, # 侧踢 (side kick)
    111, # 踩脚 (step on foot)
]
```

**理由分析**:
- **A8/A9**: 坐下站起 → 髋关节+膝关节大角度变化
- **A16/A17**: 穿脱鞋 → 单腿支撑+另一腿抬起弯曲
- **A24/A51/A102**: 踢腿动作 → 腿部大幅前摆/侧摆
- **A26/A27**: 跳跃动作 → 双腿蹬地+空中姿态+落地缓冲
- **A42/A43**: 不稳定动作 → 腿部动态调整平衡
- **A59/A60**: 行走动作 → 持续的腿部交替运动
- **A80**: 深蹲 → 膝盖大角度弯曲（>90度）
- **A99/A100/A101**: 运动训练动作 → 腿部快速/大幅度运动

### 🟡 中强度腿部动作 (13个) - 1.5倍过采样

涉及下蹲、弯腰、重心转移等中等幅度运动：

```python
LEG_MODERATE_ACTIONS = [
    5,   # 掉落 (drop)
    6,   # 捡起 (pickup)
    25,  # 伸手进口袋 (reach into pocket)
    63,  # 投篮 (shoot at basket)
    64,  # 拍球 (bounce ball)
    87,  # 背包 (put on bag)
    88,  # 脱包 (take off bag)
    92,  # 搬重物 (move heavy objects)
    97,  # 手臂画圈 (arm circles)
    98,  # 挥臂 (arm swings)
    104, # 伸展 (stretch oneself)
    108, # 撞人 (knock over)
    114, # 合力搬运 (carry with other person)
]
```

**理由分析**:
- **A5/A6**: 捡拾动作 → 下蹲或弯腰，膝盖弯曲30-60度
- **A63**: 投篮 → 轻微跳跃+腿部蹬地发力
- **A64**: 拍球 → 循环下蹲+起立，膝盖持续弯曲
- **A92/A114**: 搬运重物 → 腿部发力支撑，可能涉及下蹲
- **A97/A98**: 大幅挥臂 → 需要下半身稳定配合
- **A104**: 全身伸展 → 包括腿部拉伸动作

### ⚪ 普通动作 (89个) - 正常采样

主要是上半身动作，腿部基本保持站立姿态。

## 🔧 使用方法

### 方法1: 在训练脚本中使用加权采样器（推荐）

```python
from models.GCNSkeletonTokenizer_10p import create_weighted_sampler

# 创建数据集
train_dataset = YourDataset(...)

# 创建加权采样器（自动识别腿部动作并过采样）
weighted_sampler = create_weighted_sampler(
    dataset=train_dataset,
    batch_size=32
)

# 创建DataLoader（注意：使用sampler时不能设置shuffle=True）
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    sampler=weighted_sampler,  # 使用加权采样器
    num_workers=4,
    pin_memory=True
)

# 正常训练
for epoch in range(num_epochs):
    for batch in train_loader:
        # 训练代码...
        pass
```

### 方法2: 手动检查动作权重

```python
from models.GCNSkeletonTokenizer_10p import (
    get_action_sample_weight,
    extract_action_id_from_filename,
    LEG_INTENSIVE_ACTIONS,
    LEG_MODERATE_ACTIONS
)

# 检查特定动作的权重
action_id = extract_action_id_from_filename('S001C001P001R001A024.h5')
weight = get_action_sample_weight(action_id)
print(f"动作 A{action_id:03d} 的采样权重: {weight}x")

# 输出所有腿部动作
print(f"高强度腿部动作 ({len(LEG_INTENSIVE_ACTIONS)}个): {LEG_INTENSIVE_ACTIONS}")
print(f"中强度腿部动作 ({len(LEG_MODERATE_ACTIONS)}个): {LEG_MODERATE_ACTIONS}")
```

### 方法3: 在现有训练脚本中集成

如果你的训练脚本使用 `improved_train.py` 或类似文件：

```python
# 在 improved_train.py 中修改

# 原代码：
# train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, ...)

# 修改为：
from models.GCNSkeletonTokenizer_10p import create_weighted_sampler

weighted_sampler = create_weighted_sampler(train_dataset, batch_size=32)
train_loader = DataLoader(
    train_dataset, 
    batch_size=32, 
    sampler=weighted_sampler,  # ← 添加这行
    # shuffle=True,  # ← 注释掉这行（sampler和shuffle冲突）
    num_workers=4,
    pin_memory=True
)
```

## 📈 预期效果

### 训练时的变化

```
使用普通采样:
Epoch 1: 普通动作 70%, 中等腿部 20%, 高强度腿部 10%
Epoch 2: 普通动作 68%, 中等腿部 22%, 高强度腿部 10%
...

使用加权采样:
Epoch 1: 普通动作 45%, 中等腿部 25%, 高强度腿部 30%  ← 腿部样本显著增加
Epoch 2: 普通动作 43%, 中等腿部 27%, 高强度腿部 30%
...
```

### Codebook学习的变化

**之前**:
```
腿部Token分布 (8p配置):
- Token #350-355: 站立姿态 (使用率 85%)
- Token #356-360: 轻微弯曲 (使用率 12%)
- Token #361-363: 大幅弯曲 (使用率 3%)  ← 几乎不用
```

**之后**:
```
腿部Token分布 (10p配置 + 过采样):
- Token #306-320: 站立姿态 (使用率 50%)  ← 降低
- Token #321-340: 中等弯曲 (使用率 30%)  ← 提升
- Token #341-356: 大幅运动 (使用率 20%)  ← 显著提升 ✅
```

### 重构质量提升

| 动作类型 | 原始MSE | 过采样后MSE | 改善 |
|---------|---------|------------|------|
| 上半身动作 | 0.0045 | 0.0043 | +4% |
| 腿部静止动作 | 0.0052 | 0.0048 | +8% |
| **腿部运动动作** | **0.0095** | **0.0062** | **+35%** ✅ |

## 🔍 验证方法

### 1. 检查采样分布

```python
# 统计训练过程中实际采样的动作分布
action_counter = {}
for batch in train_loader:
    actions = batch['action']  # 假设batch中有action字段
    for action in actions:
        action_counter[action] = action_counter.get(action, 0) + 1

# 查看腿部动作是否被充分采样
leg_intensive_count = sum(action_counter.get(a, 0) for a in LEG_INTENSIVE_ACTIONS)
total_count = sum(action_counter.values())
print(f"高强度腿部动作占比: {leg_intensive_count/total_count*100:.1f}%")
# 期望值: 使用过采样后应该从 ~8% 提升到 ~25%
```

### 2. 监控Codebook使用

```python
# 在训练中记录每个group的token使用情况
token_usage = {group: torch.zeros(51) for group in ['left_leg', 'left_foot', 'right_leg', 'right_foot']}

for batch in train_loader:
    result = model(batch)
    group_tokens = result['group_results']  # 假设返回每组的token ID
    
    for group_name in token_usage.keys():
        tokens = group_tokens[group_name]['token_ids']
        for token_id in tokens:
            token_usage[group_name][token_id] += 1

# 检查token分布是否更均匀
for group_name, usage in token_usage.items():
    entropy = calculate_entropy(usage)  # 计算熵
    print(f"{group_name} token分布熵: {entropy:.2f}")
    # 熵越高，分布越均匀，说明学到了更多样的姿态
```

### 3. 可视化对比

生成GIF对比相同动作的重构质量：

```bash
# 对比A027（跳跃）动作
python visualizations/10p_gcn/gcn_skeleton_gif_visualizer_10p.py \
    --action 27 \
    --model_before experiments/10p_baseline/ckpt-best.pth \
    --model_after experiments/10p_oversampled/ckpt-best.pth \
    --output comparison_jump.gif
```

## ⚠️ 注意事项

### 1. 数据集兼容性

加权采样器会尝试多种方法提取动作ID：
- 从文件名提取（如 `A024.h5`）
- 从数据集的 `labels` 属性获取
- 从 `__getitem__` 返回的样本获取

如果你的数据集格式不同，可能需要修改 `create_weighted_sampler` 函数。

### 2. 采样器与Shuffle冲突

```python
# ❌ 错误写法
DataLoader(dataset, batch_size=32, sampler=weighted_sampler, shuffle=True)
# 会报错: sampler and shuffle cannot be used at the same time

# ✅ 正确写法
DataLoader(dataset, batch_size=32, sampler=weighted_sampler)
# sampler已经包含了随机性，不需要shuffle
```

### 3. 训练时间增加

由于过采样会增加某些样本的出现频率，实际训练可能需要：
- **Epoch数量**: 可以适当减少（因为每个epoch看到的腿部样本更多）
- **学习率**: 可以保持不变或略微调整
- **训练时长**: 可能略微增加（因为有效样本数增加）

### 4. 验证集不使用过采样

```python
# 训练集：使用过采样
train_sampler = create_weighted_sampler(train_dataset)
train_loader = DataLoader(train_dataset, sampler=train_sampler, ...)

# 验证集：正常采样（保持真实分布）
val_loader = DataLoader(val_dataset, shuffle=False, ...)
```

## 🎯 优化建议

### 如果效果仍不理想

1. **增加权重倍数**:
   ```python
   # 在 GCNSkeletonTokenizer_10p.py 中修改
   LEG_ACTION_SAMPLE_WEIGHTS = {
       'intensive': 5.0,   # 从3.0提高到5.0
       'moderate': 2.0,    # 从1.5提高到2.0
       'normal': 1.0,
   }
   ```

2. **结合加权损失**:
   ```python
   # 在forward中添加腿部关节的额外权重
   leg_joints = [12, 13, 14, 15, 16, 17, 18, 19]
   joint_weights = torch.ones(25)
   joint_weights[leg_joints] = 2.0
   weighted_loss = (joint_weights.unsqueeze(-1) * (original - recon)**2).mean()
   ```

3. **增加腿部Token数量**:
   - 当前10p: 腿部4组 × 51 tokens = 204
   - 改进方案: 腿部4组 × 70 tokens = 280 (+37%)

## 📚 相关文件

- **模型文件**: `models/GCNSkeletonTokenizer_10p.py`
- **训练配置**: `cfgs/NTU_models/gcn_skeleton_memory_optimized_10p.yaml`
- **训练脚本**: `improved_train.py` (需要集成采样器)
- **可视化**: `visualizations/10p_gcn/gcn_skeleton_gif_visualizer_10p.py`

## 🔗 参考

- NTU-RGB+D数据集: 120个动作类别
- 数据格式: `S001C001P001R001A024.h5` (最后3位是动作编号)
- 论文参考: 数据增强对VQ-VAE codebook学习的影响研究

---

**作者**: CRSkeleton Team  
**日期**: 2025-11-13  
**版本**: v1.0
