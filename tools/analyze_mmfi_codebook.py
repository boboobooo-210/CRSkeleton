import numpy as np
from scipy.stats import entropy
import os

# 1. 加载你的 MMFI Token 文件
npz_path = '/home/uo/myProject/CRSkeleton/data/MMFI_recon_tokens/MMFI_test_recon.npz'
data = np.load(npz_path, allow_pickle=True)
tokens = data['token_sequences'] # 这是一个对象数组，每个元素是 (T, 5)

# 2. 将所有视频片段的 Token 压平到一起，形状变为 (Total_Frames, 5)
all_tokens = np.vstack(tokens)
total_frames = all_tokens.shape[0]

print(f"{'='*50}")
print(f"📊 MMFI 零样本测试集 Token 分布分析")
print(f"总计动作帧数: {total_frames}")
print(f"{'='*50}")

part_names = ['躯干 (Torso)', '左臂 (L-Arm)', '右臂 (R-Arm)', '左腿 (L-Leg)', '右腿 (R-Leg)']
# 假设你的 5-Part 容量分配是: 躯干128, 四肢各512 (总计2176)
capacities = [128, 512, 512, 512, 512] 
total_unique = 0

for i in range(5):
    part_tokens = all_tokens[:, i]
    # 统计独立 Token 和出现频次
    unique_tokens, counts = np.unique(part_tokens, return_counts=True)
    num_unique = len(unique_tokens)
    total_unique += num_unique
    
    # 计算香农熵 (Perplexity 的基础)
    probs = counts / counts.sum()
    ent = entropy(probs)
    
    cap = capacities[i]
    util_rate = (num_unique / cap) * 100
    print(f"{part_names[i]:<15} | 激活: {num_unique:>3}/{cap} ({util_rate:>5.1f}%) | 信息熵: {ent:.3f}")

print(f"{'-'*50}")
print(f"🔥 总激活 Token 数: {total_unique} / 2176")
print(f"{'='*50}")