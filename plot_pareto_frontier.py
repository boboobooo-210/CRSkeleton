import matplotlib.pyplot as plt
import numpy as np

# --- 1. 专为 LaTeX PDF 优化的全局设置 ---
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    # 强制嵌入 TrueType 字体，确保 PDF 放大依然锐利，且文字可复制
    'pdf.fonttype': 42,  
    'ps.fonttype': 42,
    
    # 字体与线宽比例协调
    'axes.labelsize': 17,    
    'axes.titlesize': 18,    
    'xtick.labelsize': 14,   
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'axes.linewidth': 0.8,   
})

# --- 2. 数据定义 ---
datasets = {
    "Random Split": [
        ("mmMesh", 68.12, 24.02),
        ("MARS", 71.47, 27.84),
        ("HuPR", 71.94, 33.43),
        ("CNN-LSTM", 68.46, 19.84),
        ("CNN-Transformer", 61.82, 24.05),
        ("Ours", 61.96, 16.01)
    ],
    "Cross-Subject Split": [
        ("mmMesh", 64.99, 43.57),
        ("MARS", 63.26, 25.99),
        ("HuPR", 71.49, 35.16),
        ("CNN-LSTM", 63.92, 18.14),
        ("CNN-Transformer", 54.61, 27.15),
        ("Ours", 52.88, 17.58)
    ],
    "Cross-Scene Split": [
        ("mmMesh", 101.00, 53.15),
        ("MARS", 96.91, 31.43),
        ("HuPR", 96.72, 33.86),
        ("CNN-LSTM", 93.76, 21.66),
        ("CNN-Transformer", 89.65, 32.98),
        ("Ours", 88.84, 19.55)
    ]
}

# --- 3. 绘图与排版 ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

COLOR_OURS = '#C44E52'  # 通透的深胭脂红
COLOR_OTHER = '#4C72B0' # 清晰的学术蓝

for ax, (title, data) in zip(axes, datasets.items()):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    names = [d[0] for d in data]
    mpjpe = [d[1] for d in data]
    jitter = [d[2] for d in data]

    # 计算 Pareto Frontier
    pareto_data = sorted(data, key=lambda x: x[1])
    pareto_front = [pareto_data[0]]
    for current in pareto_data[1:]:
        if current[2] < pareto_front[-1][2]:
            pareto_front.append(current)

    px = [d[1] for d in pareto_front]
    py = [d[2] for d in pareto_front]

    # 细化连线
    ax.plot(px, py, linestyle='--', color='#B0B0B0', alpha=0.7, linewidth=1.2, zorder=1, 
            label='Pareto Frontier' if title == "Cross-Scene Split" else "")

    x_range = max(mpjpe) - min(mpjpe)
    y_range = max(jitter) - min(jitter)

    # 绘制散点与标签
    for i, name in enumerate(names):
        if name == "Ours":
            # 散点尺寸 s 已经保持在有呼吸感的精细比例（如需微调，更改 s=280 这个数值即可）
            ax.scatter(mpjpe[i], jitter[i], color=COLOR_OURS, s=420, marker='*', edgecolors='white', linewidths=0.5, zorder=5, 
                       label='Ours' if title == "Cross-Scene Split" else "")
            ax.text(mpjpe[i], jitter[i] - y_range * 0.05, "Ours", fontsize=15, color=COLOR_OURS, ha='center', va='top', zorder=6)
        else:
            # 其他对比方法的散点大小设置在 s=100
            ax.scatter(mpjpe[i], jitter[i], color=COLOR_OTHER, s=200, alpha=0.75, edgecolors='white', linewidths=1.5, zorder=3)
            if name == "mmMesh":
                ax.text(mpjpe[i], jitter[i] - y_range * 0.07, name, fontsize=14, color='#222222', ha='center', va='top', zorder=4)
            else:
                ax.text(mpjpe[i] + x_range * 0.04, jitter[i], name, fontsize=14, color='#222222', verticalalignment='center', zorder=4)

    # 轴标题与刻度设置
    ax.set_title(title, pad=15)
    ax.set_xlabel("Absolute Spatial Error: MPJPE (mm) ↓", labelpad=10)
    
    # 余量调整
    x_margin = x_range * 0.18 
    y_margin = y_range * 0.15
    
    # 【核心修复】：显著增大顶部余量（从 1.5 倍提升至 4.0 倍），将散点全部向下推，为右上角 Legend 留出绝对充足的空白空间！
    y_top_margin = y_margin * 4.0
    
    ax.set_xlim(min(mpjpe) - x_margin, max(mpjpe) + x_margin * 1.8)
    ax.set_ylim(min(jitter) - y_margin, max(jitter) + y_top_margin)
    
    # 淡化网格线
    ax.grid(True, linestyle='--', alpha=0.3, color='#AAAAAA', linewidth=0.8, zorder=0)

# 只在第一个图显示 Y 轴标签
axes[0].set_ylabel("Temporal Instability: Jitter (mm/f²) ↓", labelpad=10)

# 图例样式
legend = axes[2].legend(loc='upper right', fontsize=15, 
                        frameon=True, fancybox=False, shadow=False, 
                        facecolor='white', edgecolor='#DDDDDD')
legend.get_frame().set_alpha(0.9)

plt.tight_layout()

# --- 4. 导出为高品质紧凑 PDF ---
out_pdf = 'pareto_frontier_tradeoff_3splits_2.pdf'
plt.savefig(out_pdf, format='pdf', bbox_inches='tight', pad_inches=0.05)
print(f"✅ 生成完毕！已保存为可直接用于 LaTeX 的文件: {out_pdf}")