# Compositional Radar Skeleton & LLM Alignment (组合式雷达骨架与大模型语义对齐)

本项目提出了一种**基于组合式 VQ-VAE (Compositional VQ-VAE)** 的雷达人体感知框架。不同于传统的端到端识别，我们主张：**“动作是由姿态积木搭建的时序结构”**。

通过将人体骨架分解为 **5个语义部位** (Torso, Left Arm, Right Arm, Left Leg, Right Leg)，我们将无限的动作空间降维为有限的 **离散 Token 组合**。项目核心在于让 VQ-VAE (Phase 1) 学习“积木形态”，让 LLM (Phase 3) 学习“积木搭建逻辑”，从而实现对未见动作的推理能力。

---

## 🏗️ 架构全景 (System Architecture)

| 阶段 | 核心任务 | 输入 / 输出 | 关键技术 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **P1** | **骨架离散化 (Tokenizer)** | 骨架序列 $\to$ Frame-wise Tokens | Context-Aware GCN, 5-Part VQ-VAE | ✅ 稳定 |
| **P2** | **语义标注 (Annotation)** | Token ID $\to$ 解剖学描述 | 5-Part Body Decoupling, VLM 辅助 | ✅ 完成 |
| **P3** | **序列对齐 (Sequence Alignment)** | $[T_1, T_2, ...]$ $\to$ 动作思维链 | Instruction Tuning, Chain-of-Thought | 🚧 开发中 |
| **P4** | **雷达映射 (Radar Mapping)** | 雷达点云 $\to$ Token 序列 | Cross-Modal Projection, Denoising | 📅 计划中 |

---

## 完整项目执行流程 (Updated 2025.12, 5-Part Version)

### Phase 1: 模型训练 (Model Training)

#### 1. 训练骨架提取模块 (TemporalLightweight Extractor)
**当前版本**: `Local-Global Spatio-Temporal Extractor (v11 Smoothed)`
**核心模型**: `third_party_a_mmfitq/Ours/model.py`
**训练脚本**: `third_party_a_mmfitq/Ours/train_ours_mmfi.py`
```bash
cd third_party_a_mmfitq/Ours/
python train_ours_mmfi.py --epochs 100 --batch_size 32
```
**模型特点与架构 (Architecture Overview)**:
本项目摒弃了传统 3D-CNN / Transformer 的冗余设计，提出极简的时序空洞网络：
- **Spatial Lightweight Backbone**: 基于深度可分离卷积 `(DepthwiseSeparableConv2d)` 聚合雷达 $8\times8$ 稀疏特征，极简压缩防止在低维数据上过拟合。
- **Temporal TCN Module**: 利用多层扩展空洞卷积 `(Dilation=2, 4)` 捕获 $T$ 帧时间上下文（前向与后向长程联系），这是维持强 **物理运动惯性 (Kinematics)** 、使得 Jitter 断崖式下降的核心原因。

```mermaid
graph TD
    A[Radar Sequence <br/> B, T, 5, 8, 8] --> B(Spatial Backbone <br/> Depthwise Separable Conv)
    B -->|B*T, 64, 4, 4| C[Flatten & Reshape]
    C -->|B, 1024, T| D(Temporal TCN Module <br/> Dilated Conv1D d=2,4)
    D -->|B, 128, T| E[Kinematic Regressor <br/> MLP + Dropout]
    E --> F((Output 3D Skeleton <br/> B, T, 19×3))
    
    style B fill:#e1f5fe,stroke:#31708f
    style D fill:#e8f5e9,stroke:#00695c
    style E fill:#fff3e0,stroke:#e65100
```

- **验证及基线对比**: 项目内置了 `third_party/evaluate_skeleton_metrics.py` 提供与业内 SOTA (HuPR, mmMesh, RAPTR, RT-POSE, MARS) 架构在各类核心指标上的严格定量对比。
  
  ### 📊 码本导向的特征平滑度与精度平衡 (Codebook-Oriented Extraction Validation)
  提取模块的终极使命并非在传统的绝对定位误差（MPJPE）上无休止地内卷，而是为下游极其敏感的 VQ-VAE （五部位码本重构模块）输送**严禁突变跳跃的、极其平滑的**准连续输入底层。
  我们在统一的 MMFi Cross-Subject (100-Epoch) Benchmark 协议下完成了联合拔测，数据体现了我们完美的设计折中：

  - **Jitter (19.82 mm/f² ↓)**: 雷达模态下**最核心**的输入连续性指标！传统 SOTA（如 RAPTR、MARS）为了追求 MPJPE，高频抖动往往在 27~30+，这会导致 VQ-VAE 量化时的 Token 索引陷入“边界反复横跳 (Boundary Flipping)”，散播致命的语义幻觉。而我们的 1D 定制平滑层将抖动强力压制到了惊人的 **19.82**，大幅逼近真实生理平滑度，从输入端清除了大模型的幻觉杂音。
  - **PA-MPJPE (70.92mm ↓)** / **MPJPE (90.04mm ↓)**: 基于普氏对齐后的结构误差。在保证极致平滑的同时，得益于 Transformer 全局视野与 CNN 跳跃连接的融合，我们的空间精度依然击败了同领域的 mmDiff (94.63) 和 HuPR (94.50)，死死咬住了最优骨架的位置漂移底线。
  - **PCK@5cm (50.53% ↑)**: 以极严苛的 5cm 容忍阈值计算关键点正确率，证明绝大多数部位的关键点位置依旧可信，为下游“局部解耦”保留了完美的高分辨物理先验。

- **可视化验证**: `vis_mmfi_side_by_side.py`
  - 支持无后处理、实时时序平滑输出的三维骨架可视化。

#### 2. 训练骨架重构模块 (Skeleton Tokenizer)
**当前版本**: `5-Part GCN Tokenizer` (5部位解耦分词器)
**训练脚本**: `main.py`
```bash
python main.py \
    --config cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml \
    --exp_name gcn_skeleton_context_aware_5p_best_bone_update_final
```
**关键配置**:
- 语义组: 5组 (Torso, L_Arm, R_Arm, L_Leg, R_Leg)
- 码本大小: 每组 64-128 Tokens
- 检查点路径: `experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth`

---

### Phase 2: 数据集处理与Token化 (Data Processing)

#### 3. 运行提取-重构流水线 (Pipeline Demo)
**流水线脚本**: `tools/run_multi_group_pipeline.py`
```bash
python tools/run_multi_group_pipeline.py --mode 5p
```
**功能**: 验证 "视频 -> 骨架提取 -> 5p Tokenizer -> 骨架重构" 的完整链路。

#### 4. 码本使用率分析 (Codebook Usage Analysis)
**脚本**: 
- MARS (目标域): `tools/skeleton_extraction_reconstruction_saver.py`
- NTU (源域): `analyze_ntu_codebook_usage.py`

**执行命令**:
```bash
# 分析 MARS 数据集 (使用 5p 预训练模型)
python tools/skeleton_extraction_reconstruction_saver.py \
    --groups 5 \
    --model_path ours_mmfi_best_v4_smoothed.pth \
    --gcn_ckpt experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth \
    --gcn_cfg cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml

# 分析 NTU 数据集
python analyze_ntu_codebook_usage.py \
    --config cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml \
    --checkpoint experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth
```

#### 5. [关键步骤] 5p 码本语义标注 (Codebook Annotation)
**脚本**: `tools/token_codebook_annotator.py` (标注工具) / `tools/generate_joint_annotation_gifs.py` (生成可视化素材)
**可视化目录**: `annotation_bone_update_5p_final` (可自定义)

**标注策略**:
5p 模型将人体分为 5 个独立的语义部分。每个部分 (如左臂) 的 Token 仅代表该部分的局部姿态，不包含其他部分信息，极大降低了语义歧义。

**执行步骤**:
1. **生成素材**: 
   ```bash
   python tools/generate_joint_annotation_gifs.py \
       --config cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml \
       --checkpoint experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth \
       --output_dir annotation_bone_update_5p_final \
       --samples_per_pair 3 \
       --min_frequency 5 \
       --vis_mode recon \
       --max_batches -1
   ```
   该脚本会扫描全量数据集，生成每个 Token (组合) 的 360° 旋转 GIF。支持断点续传。

2. **标注**: 
   ```bash
   # 使用优化后的Prompt自动批注，结果保存到专属目录
   python annotation_tools_final/scripts/batch_llm_annotator_gemini.py \
       --input_dir annotation_bone_update_5p_final \
       --workers 4
   ```
   脚本会读取 Prompt（包含空间交互与几何检测逻辑），为每个 Token 生成带 [Zone] 和 [State] 标签的结构化描述。
   
3. **输出**: `annotation_tools_final/Gemini_responses_5p_final_final_250305/*.json`

---

### Phase 3: LLM集成与对齐 (LLM Integration)

**目标**：教会 LLM 阅读由 5p Token 组成的“积木序列”。

#### 6. 转换Token字典格式
将标注好的 JSON 转换为 LLM 推理所需的扁平化字典。

**脚本**: `annotation_tools_final/scripts/merge_gemini_annotations.py`

```bash
# 读取标注目录合并出最终字典
python annotation_tools_final/scripts/merge_gemini_annotations.py \
  --input_dir annotation_tools_final/Gemini_responses_5p_final_final_250305 \
  --output llm_tools/token_dictionary_250305.json
```

#### 7. 提取 5p Token 序列 (用于推理)

**任务**: 准备两种数据源的 Token 序列，分别用于基准验证 (NTU) 和实战测试 (MARS)。

#### Step 7A: 提取 NTU 验证集 Token (Oracle Baseline)
`data/NTU_val_tokens.npz` 代表了使用完美骨架提取出的完美 Token，用于测试 "Token -> LLM" 这一环节的理论上限。

```bash
python tools/save_ntu_tokens.py \
    --config cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml \
    --checkp
    oint experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth \
    --output_file data/NTU_val_tokens.npz \
    --batch_size 1 \
    --subset val
```

#### Step 7B: 提取 MARS 测试集 Token (Radar Real-world)
`data/MARS_recon_tokens_5p/test_recon.npz` 是真正的端到端流程产物。它经历了 "雷达 -> 骨架提取 -> Tokenizer" 的完整过程，包含了所有前端误差，用于评估系统的真实性能。

**脚本**: `tools/skeleton_extraction_reconstruction_saver.py`

```bash
# 生成 MARS 测试集 Token 序列及重构骨架
python tools/skeleton_extraction_reconstruction_saver.py \
    --extractor ours_mmfi_best_v4_smoothed.pth \
    --gcn_ckpt experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth \
    --gcn_cfg cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml \
    --out_dir data/MARS_recon_tokens_5p \
    --batch_size 32 \
    --validate /home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_validate.npy \
    --test /home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_test.npy \
    --auto
```
*注：该脚本会自动进行骨架提取和Token化，无需分步执行。*

#### 8. 执行 LLM 推理 (Inference)
**核心脚本**: `llm_tools/infer_action_with_api.py`

```bash
# 需要提前设置 GEMINI_API_KEY 环境变量
export GEMINI_API_KEY='your-api-key'

# 执行基于 MARS 数据集的全景时序推理 (连续叙事模式)
python llm_tools/infer_action_with_api.py \
    --data_file data/MARS_recon_tokens_5p/test_recon.npz \
    --output_file results/mars_test_objective_descriptions.jsonl \
    --token_dict llm_tools/token_dictionary_250305.json \
    --dataset_type MARS \
    --target_frames 120 \
    --step 60

python llm_tools/infer_action_with_api.py \
    --data_file data/MARS_recon_tokens_5p/test_recon.npz \
    --output_file results/mars_test_objective_descriptions.jsonl \
    --token_dict llm_tools/token_dictionary_250305.json \
    --dataset_type MMFI \
    --target_frames 120 \
    --step 60
```

> **原理**: LLM 将接收经过字典映射后的各部位连续描述（如 0-20帧: 左手挥动, 右手静止），通过上下文能力输出对目标全身在整段时间内动作的无幻觉“连续叙事”剖析。

#### 9. 推理与提取效果多维验证 (Multi-Modal Verification, Updated 2026-03-09)
**脚本**: `visualize_3_skeletons.py`

在2026年3月的更新中，我们引入了带 **时间卷积约束(TCN)** 和 **运动学连续性损失(Kinematic Loss)** 的全新骨架提取网络 `ours_mmfi_best_v4_smoothed.pth`。同时修复了数据传递至 D-VAE 时的 **逆归一化形变(Un-normalization Scale Artifacts)** 问题，还原了绝对真实的物理空间尺度。

使用以下命令可在统一物理空间下同屏对比观察骨架平滑度和重构表现：

```bash
# 生成包含 Ground Truth, 雷达提取(时序平滑 19 Joints), 及 码本重构(VQ-VAE离散化 25 Joints) 的骨架三窗对比动图 
python visualize_3_skeletons.py \
    --recon_file data/MARS_recon_tokens_5p_260309/test_recon.npz \
    --extracted_file predictions_ours_mmfi_v11.npy \
    --out_dir verification_3_types_unnormalized \
    --indices 0_0 1_1 2_2 3_3
```

> **注：** 雷达提取端(Radar Extracted)现已高度平滑。然而，VQ-VAE重构结果(`Reconstructed`)包含少量“阶梯跳变”抖动属于绝对预期内行为（由离散化 Voronoi 最短距离匹配强制抽帧引发）。VQ-VAE的使命是抽取高级离散语义 Token 而非插值平滑，这种“平滑特征向断层状离散度的置换妥协”正是为下游大模型(LLM) 准备字典级表征必须付出的物理代价。

---

## 📂 关键文件索引 (Project Inventory)

### 1. 模型与训练 (Training)
- **骨架提取 (Extractor)**: `third_party_a_mmfitq/Ours/model.py`
- **5p Tokenizer**: `models/GCNSkeletonTokenizer_5p_bone_update.py`
- **训练入口 (Main)**: `main.py`
- **配置**: `cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml`

### 2. 数据处理与分析 (Data & Analysis)
- **NTU Token 提取**: `tools/save_ntu_tokens.py`
- **MARS Token 提取**: `tools/skeleton_extraction_reconstruction_saver.py`
- **流水线验证 (Pipeline)**: `tools/run_multi_group_pipeline.py`
- **码本分析**: `analyze_ntu_codebook_usage.py`

### 3. LLM 工具链 (LLM Tools)
- **字典构建**: `annotation_tools_final/scripts/merge_gemini_annotations.py`
- **动作推理**: `llm_tools/infer_action_with_api.py`
- **结果与提取验证**: `visualize_3_skeletons.py`
- **素材生成**: `tools/generate_joint_annotation_gifs.py`

---

## License
This project is licensed under the MIT License.

## 📂 Essential File Manifest (项目核心文件清单)

为了方便迁移和复现，以下列出了完整运行 5-Part Pipeline 所需的最小文件集合：

### 1. Root & Configs
- `main.py` (训练入口)
- `requirements.txt` (环境依赖)
- `README.md` (说明文档)
- `cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml` (核心 VQ-VAE 配置)

### 2. Phase 1: Skeleton & Tokenizer
- `third_party_a_mmfitq/Ours/model.py` (骨架提取模型)
- `models/GCNSkeletonTokenizer_5p_bone_update.py` (5-Part VQ-VAE 模型)
- `visualizations/skeleton_extraction_final/vis_skeleton_extractor_final.py` (骨架提取验证)

### 3. Phase 2: Data Pipeline & Visualization
- `tools/run_multi_group_pipeline.py` (端到端流水线演示入口)
- `tools/skeleton_extraction_reconstruction_pipeline.py` (流水线核心逻辑类)
- `tools/skeleton_extraction_reconstruction_saver.py` (MARS Token 提取与重构)
- `analyze_ntu_codebook_usage.py` (NTU 码本统计分析)
- `tools/save_ntu_tokens.py` (NTU 验证集 Token 提取)
- `visualizations/gif_5p_final/generate_reconstruction_gifs.py` (Token 可视化 GIF 生成)

### 4. Phase 3: LLM Integration (Annotation & Inference)
- `annotation_tools_final/scripts/batch_llm_annotator_gemini.py` (Gemini 批量标注脚本)
- `llm_tools/build_token_dictionary.py` / `annotation_tools_final/scripts/merge_gemini_annotations.py` (Token 字典构建)
- `llm_tools/infer_action_with_api.py` (动作推理验证)
- `visualize_3_skeletons.py` / `verify_inference_samples.py` (三方视角及推理效果GIF验证)

### 5. Essential Libraries (Do Not Delete)
- **Datasets**: 
  - `datasets/NTUDataset.py`, `datasets/MARSDataset.py`
  - `datasets/build.py`, `datasets/__init__.py`
- **Tools (Utils)**:
  - `tools/builder.py`, `tools/runner.py`
- **Utils**:
  - `utils/config.py`, `utils/logger.py`, `utils/misc.py`, `utils/parser.py`, `utils/registry.py`


## Academic Baselines & Evaluation (`third_party/`)

The `third_party` directory serves as the master directory for skeleton extraction baseline comparison experiments.

### HuPR Baseline Instructions
All HuPR-related experimental setups, models, and results are contained in `third_party/HuPR`:
- **Training the Baseline:** 
  ```bash
  cd third_party/HuPR
  python train_hupr_baseline.py --epochs 100 --batch_size 64
  ```

### Evaluation Protocol
The comprehensive metric evaluation script is located at `third_party/evaluate_skeleton_metrics.py`. It computes MPJPE, PA-MPJPE, PCK, Jitter, and Bone Length Std across our model and baselines.
- **Run Evaluation:**
  ```bash
  cd third_party
  python evaluate_skeleton_metrics.py
  ```

### mmMesh Baseline Instructions
All mmMesh-related experimental setups, models, and results are contained in `third_party/mmMesh`:
- **Training the Baseline:** 
  ```bash
  cd third_party/mmMesh
  python train_mmmesh_baseline.py --epochs 100 --batch_size 64
  ```

### RAPTR Baseline Instructions
All RAPTR-related experimental setups, models, and results are contained in `third_party/RAPTR`:
- **Training the Baseline:** 
  ```bash
  cd third_party/RAPTR
  python train_raptr_baseline.py --epochs 100 --batch_size 64
  ```

### 评估骨架提取模块
third_party_a_mmfitq/Ours

### 画骨架提取模块效果图
plot_pareto_frontier.py

### 2176版本的单一量化码本重构模块训练
python main.py --config cfgs/NTU_models/gcn_skeleton_whole_body_1p.yaml --exp_name gcn_skeleton_whole_body_1p_ablation

python main.py --config cfgs/NTU_models/gcn_skeleton_whole_body_1p_512.yaml --exp_name gcn_skeleton_whole_body_1p_512_ablation

### 2176版本的单一量化码本重构模块token利用率
conda run -n pb_final python analyze_ntu_codebook_usage.py --config cfgs/NTU_models/gcn_skeleton_whole_body_1p_512.yaml --checkpoint experiments/gcn_skeleton_whole_body_1p_512/NTU_models/gcn_skeleton_whole_body_1p_512_ablation/ckpt-best.pth --batch_size 64 --split val --output data/whole_body_1p_512_usage.json




### 1024版本的单一量化码本重构模块训练
conda run -n pb_final python main.py --config cfgs/NTU_models/gcn_skeleton_whole_body_1p_1024.yaml --exp_name gcn_skeleton_whole_body_1p_1024_ablation
### 1024版本的单一量化码本重构模块token利用率
conda run -n pb_final python analyze_ntu_codebook_usage.py --config cfgs/NTU_models/gcn_skeleton_whole_body_1p_1024.yaml --checkpoint experiments/gcn_skeleton_whole_body_1p_1024_ablation/NTU_models/GCNSkeletonTokenizer_1p/ckpt-best.pth --batch_size 64 --split val --output data/whole_body_1p_1024_usage.json

### 2176的十部位码本重构模块训练
conda run -n pb_final python main.py --config cfgs/NTU_models/gcn_skeleton_context_aware_10p_large_2176.yaml --exp_name gcn_skeleton_10p_large_ablation
### 2176的十部位码本重构模块token利用率
conda run -n pb_final python analyze_ntu_codebook_usage.py --config cfgs/NTU_models/gcn_skeleton_context_aware_10p_large_2176.yaml --checkpoint experiments/gcn_skeleton_context_aware_10p_large_2176/NTU_models/gcn_skeleton_10p_large_ablation/ckpt-best.pth --batch_size 64 --split val --output data/10p_large_2176_usage_new.json

### 跨域MMFI数据集上码本激活率
conda run --no-capture-output -n pb_final python run_gt_cross_domain_decay.py

python update_markdown.py   更新md文件

### 执行推理
python llm_tools/infer_action_with_api.py     --data_file data/HumanML3D/HumanML3D_test_tokens.npz     --output_file results/h3d_test_captions.jsonl     --token_dict llm_tools/token_dictionary_250305.json     --dataset_type HumanML3D     --target_frames 60     --step 1 --limit 50

### 将output_file results/h3d_test_captions.jsonl转成npy
data/HumanML3D/convert_to_eval_format.py

### 将npy转成大白话
python  data/HumanML3D/convert_to_eval_format_next.py

### 使用results/h3d_test_captions.jsonl对BERTScore，BLEU，ROUGE，CIDEr做评估
python eval_nlp.py

### 实验三
# 步骤 1. 利用预训提取器与码本，生成跨受试者滑窗 token
conda run -n pb_final python tools/skeleton_extraction_reconstruction_saver.py --dataset_type MMFI --split_type cross_subject_split --extractor third_party_a_mmfitq/MARS/mars_mmfi_best_cross_subject_split.pth

# 步骤 2. 交由 LLM 零样本纯逻辑推理
conda run -n pb_final python llm_tools/infer_action_with_api.py --dataset_type MMFI --data_file data/MMFI_recon_tokens/MMFI_cross_subject_split_recon.npz ...

# 步骤 3. 对比 TENT 等方法的准确率
conda run -n pb_final python llm_tools/eval_mmfi_zeroshot.py --results_file results/mmfi_cross_subject_results.jsonl


### 实验三当前已有：


### 接下来训练方案：
# 1、训练random,cross-env数据集划分方法的骨架提取模块：


# 2、训练开展上面的是实验：
随机划分： 
conda run -n pb_final python llm_tools/infer_action_with_api.py --dataset_type MMFI --data_file data/MMFI_recon_tokens/MMFI_random_split_recon.npz
与TENT对比
conda run -n pb_final python llm_tools/eval_mmfi_zeroshot.py --results_file results/MMFI_random_results.jsonl


# 环境划分：
conda run -n pb_final python llm_tools/infer_action_with_api.py --dataset_type MMFI --data_file data/MMFI_recon_tokens/MMFI_cross_scene_split_recon.npz
与TENT对比
conda run -n pb_final python llm_tools/eval_mmfi_zeroshot.py --results_file results/MMFI_cross_scene_results.jsonl

conda run -n pb_final python llm_tools/infer_action_with_api.py --dataset_type MMFI --data_file data/MMFI_recon_tokens/MMFI_cross_subject_split_recon.npz --output_file results/final_MMFI_inference_5_results.jsonl


conda run -n pb_final python llm_tools/eval_mmfi_zeroshot.py --results_file results/MMFI_cross_subject_norule_results.jsonl
