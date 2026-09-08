import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import os
# 映射
# NTU 25 关节点的连线规则
conn_25 = [
    (0, 1), (1, 20), (20, 2), (2, 3), # 脊柱 (Spine)
    (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (7, 22), # 左臂 (Left arm)
    (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (11, 24), # 右臂 (Right arm)
    (0, 12), (12, 13), (13, 14), (14, 15), # 左腿 (Left leg)
    (0, 16), (16, 17), (17, 18), (18, 19)  # 右腿 (Right leg)
]

def plot_skeleton(data, frame_idx=0):
    """
    绘制指定帧的 3D 骨架
    data shape: (3, T, 25, 1) -> (Channels, Frames, Joints, Persons)
    """
    # 提取第 frame_idx 帧，第 0 个人的 XYZ 坐标
    # shape 变成 (3, 25)
    joints = data[:, frame_idx, :, 0]
    
    x = joints[0, :]
    y = joints[1, :]
    z = joints[2, :]

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 画出 25 个关节点 (红色圆点)
    ax.scatter(x, z, y, c='red', s=50, alpha=0.8)  # 注意：这里将 Y 和 Z 轴互换了一下，通常在 3D 绘图中这样站立得更直

    # 根据连线规则画骨骼 (蓝色线条)
    for (i, j) in conn_25:
        # 画线连接点 i 和点 j
        ax.plot([x[i], x[j]], [z[i], z[j]], [y[i], y[j]], color='blue', linewidth=2)

    # 标记特殊部位（选做：比如标出头和骨盆，方便辨认方向）
    ax.text(x[3], z[3], y[3], 'Head', color='black', fontsize=12)
    ax.text(x[0], z[0], y[0], 'Pelvis', color='black', fontsize=12)

    # 统一坐标轴的比例，防止骨架被拉伸变形
    max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
    mid_x = (x.max()+x.min()) * 0.5
    mid_y = (y.max()+y.min()) * 0.5
    mid_z = (z.max()+z.min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_z - max_range, mid_z + max_range)
    ax.set_zlim(mid_y - max_range, mid_y + max_range)

    ax.set_xlabel('X Axis')
    ax.set_ylabel('Z Axis (Depth)')
    ax.set_zlabel('Y Axis (Height)')
    ax.set_title(f'Skeleton Visualization - Frame {frame_idx}')

    plt.show()

def main():
    # 指向你刚刚转换好的 NTU 格式目录
    target_file = "data/HumanML3D/ntu_format_joints/000000.npy"
    
    if not os.path.exists(target_file):
        print(f"找不到文件: {target_file}")
        return

    print(f"正在加载数据: {target_file}")
    data = np.load(target_file)
    print(f"数据维度: {data.shape}")

    # 我们挑第 30 帧画出来看看（因为第 0 帧有时候是静止准备状态）
    target_frame = min(30, data.shape[1] - 1) 
    plot_skeleton(data, frame_idx=target_frame)

if __name__ == "__main__":
    main()