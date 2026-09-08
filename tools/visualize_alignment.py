import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import os

# ==================== 配置文件路径 ====================
NTU_FILE = "/home/uo/myProject/HumanPoint-BERT/data/NTU-RGB+D/S001C001P001R001A001.skeleton" 
MMFI_FILE = "/home/uo/myProject/CRSkeleton/data/MMFI_recon_tokens/MMFI_test_recon.npz"
OUTPUT_GIF = "skeleton_alignment_20frames.gif"
NUM_FRAMES = 20  
# ======================================================

# 真实的 17 个关节在 25 维数组中的绝对索引
VALID_17_JOINTS = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20]

# 17 个点对应的 16 根骨骼连线 (基于NTU 25点索引体系)
MMFI_17_PAIRS = [
    (0, 1), (1, 20), (20, 2), (2, 3),        # 躯干主轴: 盆骨->脊柱->胸口->颈部->头部
    (20, 4), (4, 5), (5, 6),                 # 左臂: 胸口->左肩->左肘->左腕
    (20, 8), (8, 9), (9, 10),                # 右臂: 胸口->右肩->右肘->右腕
    (0, 12), (12, 13), (13, 14),             # 左腿: 盆骨->左髋->左膝->左踝
    (0, 16), (16, 17), (17, 18)              # 右腿: 盆骨->右髋->右膝->右踝
]

def parse_ntu_skeleton_frames(file_path, num_frames=20):
    if not os.path.exists(file_path): return None
    all_frames = []
    with open(file_path, 'r') as f:
        lines = f.readlines()
        if not lines: return None
        frame_count = int(lines[0].strip())
        line_idx = 1
        for f_idx in range(min(frame_count, num_frames)):
            if line_idx >= len(lines): break
            body_count = int(lines[line_idx].strip())
            line_idx += 1
            if body_count == 0:
                all_frames.append(np.zeros((25, 3)))
                continue
            line_idx += 1 
            joint_count = int(lines[line_idx].strip())
            line_idx += 1
            joints = []
            for j in range(joint_count):
                parts = lines[line_idx].strip().split()
                joints.append([float(parts[0]), float(parts[1]), float(parts[2])])
                line_idx += 1
            all_frames.append(np.array(joints))
            for b in range(body_count - 1):
                line_idx += 1
                jc = int(lines[line_idx].strip())
                line_idx += 1 + jc
    return np.array(all_frames)

def load_mmfi_skeleton_frames(file_path, num_frames=20):
    if not os.path.exists(file_path): return None
    data = np.load(file_path, allow_pickle=True)
    skel_key = None
    for key in ['extracted_skeletons', 'extracted', 'reconstructed']:
        if key in data and len(data[key]) > 0:
            skel_key = key
            break
    if not skel_key: return None
    skel_seq = data[skel_key][0] 
    if len(skel_seq.shape) == 3:
        actual_len = min(skel_seq.shape[0], num_frames)
        return skel_seq[:actual_len]
    return np.repeat(skel_seq[np.newaxis, :, :], num_frames, axis=0)

def setup_axes(ax, title):
    """只初始化视角，取消死板的边缘限制"""
    ax.view_init(elev=15, azim=60)
    ax.set_title(title)

def set_dynamic_bounds(ax, skel_data):
    """呼吸式动态自适应镜头边界"""
    x, y, z = skel_data[:, 0], skel_data[:, 1], skel_data[:, 2]
    max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0 + 0.15
    mid_x = (x.max() + x.min()) * 0.5
    mid_y = (y.max() + y.min()) * 0.5
    mid_z = (z.max() + z.min()) * 0.5
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

def update_plot(frame_idx, ntu_frames, mmfi_frames, scatters, lines):
    ntu_skel = ntu_frames[frame_idx % len(ntu_frames)]
    mmfi_skel = mmfi_frames[frame_idx % len(mmfi_frames)]
    
    # 中心化对齐
    ntu_centered = ntu_skel - ntu_skel[0]
    mmfi_centered = mmfi_skel - mmfi_skel[0]
    
    # 过滤 17 点绘制散点 (避免渲染虚假手指)
    ntu_17 = ntu_centered[VALID_17_JOINTS]
    mmfi_17 = mmfi_centered[VALID_17_JOINTS]
    
    # 将数据的 (X宽度, Y高度, Z深度) 映射到 Matplotlib 的 (X, Z, Y) 轴以保持站立
    ntu_render_17 = np.column_stack((ntu_17[:, 0], ntu_17[:, 2], ntu_17[:, 1]))
    mmfi_render_17 = np.column_stack((mmfi_17[:, 0], mmfi_17[:, 2], mmfi_17[:, 1]))
    ntu_render_full = np.column_stack((ntu_centered[:, 0], ntu_centered[:, 2], ntu_centered[:, 1]))
    mmfi_render_full = np.column_stack((mmfi_centered[:, 0], mmfi_centered[:, 2], mmfi_centered[:, 1]))
    
    # 1. 更新散点
    scatters[0]._offsets3d = (ntu_render_17[:, 0], ntu_render_17[:, 1], ntu_render_17[:, 2])
    scatters[1]._offsets3d = (mmfi_render_17[:, 0], mmfi_render_17[:, 1], mmfi_render_17[:, 2])
    scatters[2]._offsets3d = (mmfi_render_full[[0], 0], mmfi_render_full[[0], 1], mmfi_render_full[[0], 2]) 
    scatters[3]._offsets3d = (ntu_render_17[:, 0], ntu_render_17[:, 1], ntu_render_17[:, 2])

    # 2. 动态自适应框缩放 (防止出界)
    set_dynamic_bounds(lines[0][0].axes, ntu_render_17)
    set_dynamic_bounds(lines[1][0].axes, mmfi_render_17)

    # 3. 更新连线 (只连真实的 16 根骨骼)
    for idx, (i, j) in enumerate(MMFI_17_PAIRS):
        # NTU
        lines[0][idx].set_data(ntu_render_full[[i, j], 0], ntu_render_full[[i, j], 1])  
        lines[0][idx].set_3d_properties(ntu_render_full[[i, j], 2])                  
        # MMFI
        lines[1][idx].set_data(mmfi_render_full[[i, j], 0], mmfi_render_full[[i, j], 1]) 
        lines[1][idx].set_3d_properties(mmfi_render_full[[i, j], 2])
        # Shadow
        lines[2][idx].set_data(ntu_render_full[[i, j], 0], ntu_render_full[[i, j], 1])
        lines[2][idx].set_3d_properties(ntu_render_full[[i, j], 2])

def main():
    ntu_frames = parse_ntu_skeleton_frames(NTU_FILE, NUM_FRAMES)
    mmfi_frames = load_mmfi_skeleton_frames(MMFI_FILE, NUM_FRAMES)
    
    if ntu_frames is None or mmfi_frames is None:
        print("❌ 数据加载失败")
        return

    fig = plt.figure(figsize=(12, 6))
    ax1 = fig.add_subplot(121, projection='3d')
    ax2 = fig.add_subplot(122, projection='3d')
    
    setup_axes(ax1, "Target: NTU RGB+D (Clean)")
    setup_axes(ax2, "Final Result: MMFi Radar (Aligned)")

    scatters = [
        ax1.scatter([], [], [], c='blue', s=25, alpha=0.8),
        ax2.scatter([], [], [], c='green', s=25, alpha=0.8),
        ax2.scatter([], [], [], c='gold', s=100, marker='*'), # 骨盆标星
        ax2.scatter([], [], [], c='blue', s=15, alpha=0.15)   # 影子
    ]
    
    lines = [[ax1.plot([], [], [], c='blue', lw=2)[0] for _ in MMFI_17_PAIRS],
             [ax2.plot([], [], [], c='green', lw=2)[0] for _ in MMFI_17_PAIRS],
             [ax2.plot([], [], [], c='blue', lw=1, alpha=0.15)[0] for _ in MMFI_17_PAIRS]]

    ani = FuncAnimation(fig, update_plot, frames=NUM_FRAMES, 
                        fargs=(ntu_frames, mmfi_frames, scatters, lines),
                        interval=100)

    print(f"🔄 正在生成高清自适应 GIF: {OUTPUT_GIF}...")
    ani.save(OUTPUT_GIF, writer='pillow')
    print(f"✅ 完成！")

if __name__ == "__main__":
    main()