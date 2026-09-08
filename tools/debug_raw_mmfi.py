import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
# 导入你的提取器 (请确保路径正确)
from third_party_a_mmfitq.Ours.model import TemporalLightweightExtactorMMFI

# H36M 17 关节点拓扑连线 (用于在 matplotlib 中画线)
H36M_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3),        # 右腿 (Pelvis -> RHip -> RKnee -> RAnkle)
    (0, 4), (4, 5), (5, 6),        # 左腿 (Pelvis -> LHip -> LKnee -> LAnkle)
    (0, 7), (7, 8), (8, 9), (9, 10), # 脊柱到头 (Pelvis -> Spine -> Thorax -> Neck -> Head)
    (8, 11), (11, 12), (12, 13),   # 左臂 (Thorax -> LShoulder -> LElbow -> LWrist)
    (8, 14), (14, 15), (15, 16)    # 右臂 (Thorax -> RShoulder -> RElbow -> RWrist)
]

def draw_skeleton(ax, points_3d, title):
    """在指定的 axes 上绘制骨架"""
    # 提取 X, Y, Z
    xs = points_3d[:, 0]
    ys = points_3d[:, 1]
    zs = points_3d[:, 2]
    
    # 画点
    ax.scatter(xs, ys, zs, c='red', s=50, depthshade=True)
    
    # 标上索引号，方便你核对哪个点到底去了哪里
    for i in range(17):
        ax.text(xs[i], ys[i], zs[i], str(i), color='blue', fontsize=10)
        
    # 画线
    for connection in H36M_CONNECTIONS:
        idx1, idx2 = connection
        ax.plot([xs[idx1], xs[idx2]], 
                [ys[idx1], ys[idx2]], 
                [zs[idx1], zs[idx2]], 'g-', linewidth=2)
        
    ax.set_title(title, pad=20)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # 统一视角和比例
    ax.view_init(elev=20, azim=45)
    
    # 动态调整坐标轴范围，让图居中
    max_range = np.array([xs.max()-xs.min(), ys.max()-ys.min(), zs.max()-zs.min()]).max() / 2.0
    mid_x = (xs.max()+xs.min()) * 0.5
    mid_y = (ys.max()+ys.min()) * 0.5
    mid_z = (zs.max()+zs.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. 挂载模型
    ckpt_path = "third_party_a_mmfitq/Ours/ours_mmfi_best_v4_smoothed.pth"
    print(f"Loading Model: {ckpt_path}")
    model = TemporalLightweightExtactorMMFI()
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=False)
    
    # 兼容可能的键名差异
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    
    # 2. 读取一小段特征 (为了保证模型吃饱上下文，我们取 13 帧)
    feat_path = "/home/uo/myProject/CRSkeleton/third_party/NEWDATAMMFI/mmfi_featuremap_test.npy"
    print(f"Loading Features from: {feat_path}")
    features = np.load(feat_path, mmap_mode='r')
    
    # 随机取第 1000 帧到 1013 帧 (组成一个 13 帧的滑窗)
    start_idx = 1000
    seq_len = 13
    # 2. 读取一小段特征 (为了保证模型吃饱上下文，我们取 13 帧)
    # ... (之前的代码)
    clip = features[start_idx : start_idx + seq_len] # 原始形状是 (13, 8, 8, 5)
    
    # 🚀 核心修复：
    # 必须先用 .copy() 解决 UserWarning 中的 non-writable 问题
    # 然后进行维度转置，从 (T, H, W, C) 变为 (T, C, H, W)
    clip_corrected = clip.copy().transpose(0, 3, 1, 2) # 变为 (13, 5, 8, 8)
    
    # 转换为 tensor 并增加 Batch 维度 -> (1, 13, 5, 8, 8)
    tensor_input = torch.from_numpy(clip_corrected).unsqueeze(0).float().to(device)
    
    # 3. 推理提取
    with torch.no_grad():
        out = model(tensor_input) # 取决于你的模型，输出可能是 (1, 13, 51) 或被展平为 (13, 51)
        print(f"Raw Extractor Output Shape: {out.shape}")
        
        # 确保拿到中心帧的 51 维向量
        if out.dim() == 3:
            center_out = out[0, seq_len // 2, :] # (51,)
        else:
            center_out = out[seq_len // 2, :]    # (51,)
            
    print(f"Target 51-D vector shape for unpacking: {center_out.shape}")
    
    # ==========================================
    # 🧪 核心测试：两种维度解包方式对比
    # ==========================================
    
    # 方式 A：交替平铺 (view)
    # 假设数据是 [x1, y1, z1, x2, y2, z2 ...]
    points_A = center_out.view(17, 3).cpu().numpy()
    
    # 方式 B：分块平铺 (view + transpose)
    # 假设数据是 [x1...x17, y1...y17, z1...z17]
    points_B = center_out.view(3, 17).transpose(0, 1).cpu().numpy()
    
    # 4. 可视化
    fig = plt.figure(figsize=(15, 7))
    
    # 图 1
    ax1 = fig.add_subplot(121, projection='3d')
    draw_skeleton(ax1, points_A, "Method A: Sequential Unpacking\n.view(17, 3)")
    
    # 图 2
    ax2 = fig.add_subplot(122, projection='3d')
    draw_skeleton(ax2, points_B, "Method B: Block Unpacking\n.view(3, 17).transpose()")
    
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()