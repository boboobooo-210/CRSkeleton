import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import pandas as pd
import re
import matplotlib.lines as mlines

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("❌ 请先运行: pip install sentence-transformers scikit-learn seaborn pandas")
    exit(1)

# MM-Fi dataset 27 action dictionary
MMFI_27_CLASSES = {
    0: 'Stretching_relaxing', 1: 'Chest_expansion_horizontal', 2: 'Chest_expansion_vertical',
    3: 'Twist', 4: 'Twist_right', 5: 'Mark_time', 6: 'Limb_extension_left',
    7: 'Limb_extension_right', 8: 'Left_lunge', 9: 'Right_lunge', 10: 'Limb_extension_both',
    11: 'Squat', 12: 'Raising_left_hand', 13: 'Raising_right_hand', 14: 'Lunge_toward_left_side',
    15: 'Lunge', 16: 'Waving', 17: 'Waving_right_hand', 
    18: 'Picking_up_things', 19: 'Throwing_toward_left_side', 20: 'Throwing',
    21: 'Kicking_toward_left_side', 22: 'Kicking_toward_right_side', 23: 'Body_extension_left',
    24: 'Body_extension_right', 25: 'Jumping_up', 26: 'Bowing'
}

def get_action_label(act_id):
    name = MMFI_27_CLASSES.get(act_id, 'Unknown')
    return f"{name} (ID: {act_id})"

def main():
    parser = argparse.ArgumentParser(description="Generate Semantic T-SNE plot.")
    parser.add_argument("--results_file", type=str, required=True, help="Path to JSONL results file.")
    parser.add_argument("--output_png", type=str, default="results/semantic_tsne_new.png", help="Output PNG path.")
    args = parser.parse_args()

    print(f"📂 读取文件: {args.results_file}...")
    
    pred_labels = []
    reasoning_texts = []
    
    with open(args.results_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('// '):
                line = line[3:]
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
                
            gt_id = data.get("gt_action_id")
            if gt_id not in [3, 10, 15, 16, 20]:  
                continue
                
            llm_text = data.get("llm_action", "")
            match = re.search(r'```json\s*(\{.*?\})\s*```', llm_text, re.DOTALL)
            if not match:
                match = re.search(r'(\{.*\})', llm_text, re.DOTALL)
                
            if match:
                try:
                    llm_json = json.loads(match.group(1))
                    dom_anchor = llm_json.get("Dominant_Kinematic_Anchor", "")
                    ex_out = llm_json.get("Exclusion_Reasoning", "")
                    fallback_text = llm_json.get("Radar_Translation_and_Noise_Filtering", 
                                       llm_json.get("Reasoning", 
                                       llm_json.get("Symptom_Match", "")))
                    
                    if dom_anchor or ex_out:
                        combined_text = f"{dom_anchor} {ex_out}".strip()
                    else:
                        combined_text = fallback_text.strip()
                        
                    top1 = llm_json.get("Top_1_ID")
                    
                    if combined_text and top1 is not None:
                        pred_labels.append(int(top1))
                        reasoning_texts.append(combined_text)
                except json.JSONDecodeError:
                    pass

    if len(reasoning_texts) == 0:
        print("❌ 没有找到有效的推理文本或符合条件的5个ZSL类！")
        return
    
    print(f"✅ 成功加载 {len(reasoning_texts)} 条推理记录。开始提取语义特征...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(reasoning_texts, show_progress_bar=False)
    
    print("🧠 计算 T-SNE 降维...")
    tsne = TSNE(n_components=2, perplexity=min(30, max(5, len(reasoning_texts)-1)), random_state=42, init='pca', learning_rate='auto')
    embeds_2d = tsne.fit_transform(embeddings)

    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10
    plt.rcParams['legend.fontsize'] = 10
    plt.rcParams['figure.dpi'] = 300
    
    df = pd.DataFrame({
        'x': embeds_2d[:, 0],
        'y': embeds_2d[:, 1],
        'Pred_Class_Raw': pred_labels,
        'Pred_Class': [get_action_label(p) for p in pred_labels]
    })


    unique_preds = sorted(df['Pred_Class_Raw'].unique())
    
    # 独家定制：11种高区分度、无塑料感的高级学术色（Hex码）
    custom_hex_colors = [
        "#4E79A7",  # 1. 经典暗蓝
        "#F28E2B",  # 2. 柔和橘橙
        "#EDC948",  # 7. 姜黄色
        "#D35E60",  # 4. 砖红色 (完美平替刺眼的纯红！)
        "#B07AA1",  # 5. 灰紫色
        "#9C755F",  # 6. 栗棕色
        
        "#59A14F",  # 3. 稳重森林绿
        "#76B7B2",  # 8. 青蓝色
        "#FF9DA7",  # 9. 脏粉色
        "#BAB0AC",  # 10. 银灰色
        "#4A6990"   # 11. 灰湖蓝 (确保第11个颜色与前面截然不同)
    ]
    
    # 根据实际类别数量截取颜色
    color_map = sns.color_palette(custom_hex_colors[:len(unique_preds)])
    
    color_dict_raw = dict(zip(unique_preds, color_map))
    color_dict = {get_action_label(k): v for k, v in color_dict_raw.items()}

    # unique_preds = sorted(df['Pred_Class_Raw'].unique())
    # n_classes = len(unique_preds)
    
    # # 【精准修复】：直接传入参数名和值，去掉多余的字符串
    # color_map = sns.husl_palette(n_colors=n_classes, s=0.5, l=0.65)
    
    # color_dict_raw = dict(zip(unique_preds, color_map))
    # color_dict = {get_action_label(k): v for k, v in color_dict_raw.items()}


    # unique_preds = sorted(df['Pred_Class_Raw'].unique())
    # palette_choice = 'tab20' if len(unique_preds) > 10 else 'tab10'
    # # color_map = sns.color_palette(palette_choice, n_colors=len(unique_preds))

    # color_map = sns.color_palette("muted", n_colors=len(unique_preds))
    # color_dict_raw = dict(zip(unique_preds, color_map))
    # color_dict = {get_action_label(k): v for k, v in color_dict_raw.items()}

    plt.figure(figsize=(8, 8))
    sns.set_theme(style="ticks", rc={"axes.grid": False, "font.family": "serif", "font.serif": ["Times New Roman"], "axes.linewidth": 1.2 })
    
    # scatter = sns.scatterplot(
    #     data=df,
    #     x='x', y='y',
    #     hue='Pred_Class',      
    #     palette=color_dict,
    #     s=90,                  
    #     alpha=0.8,             
    #     edgecolor='black',
    #     linewidth=0.5
    # )
    # 【优化3】白边替换黑边，缩小尺寸增加呼吸感
    scatter = sns.scatterplot(
        data=df,
        x='x', y='y',
        hue='Pred_Class',      
        palette=color_dict,
        s=120,                    # 稍微缩小散点 (从 90 降到 70)
        alpha=0.95,              # 保持一定的透明度
        # edgecolor='none',       # 核心改变：纯白描边
        # linewidth=0.0001,           # 白边可以稍微粗一点点，分割效果更好
        edgecolor=(1, 1, 1, 0.3), 
        linewidth=0.05,           # 恢复一点线宽，否则半透明后会看不见
        zorder=3                 # 确保点在坐标轴网格之上
    )
    
    # 【已修改】：删除内部标题，完全交由 LaTeX 的 \caption 处理
    plt.xlabel("T-SNE Component 1")
    plt.ylabel("T-SNE Component 2")
    
    # 【核心逻辑】：区分核心类和边缘类
    core_zsl_ids = [3, 10, 15, 16, 20]
    core_preds = [p for p in unique_preds if p in core_zsl_ids]
    other_preds = [p for p in unique_preds if p not in core_zsl_ids]

    pred_handles = []
    
    # 1. 核心类 (加 ★)
    for p_raw in core_preds:
        # label_str = f"★ {get_action_label(p_raw)}"
        label_str = fr"$\bigstar$ {get_action_label(p_raw)}"
        handle = mlines.Line2D([], [], color='white', marker='o', 
                               markerfacecolor=color_dict_raw[p_raw],
                               markeredgecolor='white', # 换成白色
                               markeredgewidth=1.0,     # 图例描边宽度
                               markersize=11,           # 稍微调小一点，显得更精致
                               label=label_str)
        pred_handles.append(handle)
        
    # 2. 边缘类 (普通文字)
    for p_raw in other_preds:
        label_str = get_action_label(p_raw)
        handle = mlines.Line2D([], [], color='white', marker='o', 
                               markerfacecolor=color_dict_raw[p_raw],
                               markeredgecolor='white', # 换成白色
                               markeredgewidth=1.0,
                               markersize=11, 
                               label=label_str)
        pred_handles.append(handle)


    # 1. 核心类 (加 ★，大圆点)
    # for p_raw in core_preds:
    #     label_str = f"★ {get_action_label(p_raw)}"
    #     handle = mlines.Line2D([], [], color='white', marker='o', 
    #                            markerfacecolor=color_dict_raw[p_raw],
    #                            markeredgecolor='black', markersize=11, 
    #                            label=label_str)
    #     pred_handles.append(handle)
        
    # # 2. 边缘类 (普通文字，小圆点)
    # for p_raw in other_preds:
    #     label_str = get_action_label(p_raw)
    #     handle = mlines.Line2D([], [], color='white', marker='o', 
    #                            markerfacecolor=color_dict_raw[p_raw],
    #                            markeredgecolor='black', markersize=11, 
    #                            label=label_str)
    #     pred_handles.append(handle)
        
    legend_cols = 3 if len(pred_handles) > 6 else 2
    
    first_legend = plt.legend(handles=pred_handles, 
                              bbox_to_anchor=(0.5, -0.10), 
                              loc='upper center', 
                              borderaxespad=0., 
                              frameon=False, 
                              ncol=legend_cols,
                            #   title='Predicted Action (★ Target ZSL Classes)', 
                            #   title=r'Predicted Action ($\star$ Target ZSL Classes)',
                              title=r'Predicted Action ($\bigstar$ Target ZSL Classes)',
                              title_fontproperties={'weight':'bold'})
    plt.gca().add_artist(first_legend)


    # 把之前代码里的 output_png 换成 pdf 后缀即可
    output_filename = args.output_png.replace('.png', '.pdf') 
    
    plt.savefig(output_filename, format='pdf', bbox_inches='tight', bbox_extra_artists=(first_legend,))
    print(f"🌟 矢量图绘图完成！请将 {output_filename} 插入 LaTeX！")
    
    plt.savefig(args.output_png, dpi=300, bbox_inches='tight', bbox_extra_artists=(first_legend,))
    print(f"🌟 绘图完成！无标题、图例精细分组版已生成：{args.output_png}")

if __name__ == "__main__":
    main()