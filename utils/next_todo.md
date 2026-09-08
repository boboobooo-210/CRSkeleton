# 🚀 Next Phase Experimental Roadmap: Cross-Domain & Codebook Generalization
*(下一阶段实验规划：跨域泛化与码本抗坍塌性验证)*

## 📌 核心目标 (Core Objectives)
为了让论文在 AAAI/CVPR 具备极强的泛化性（Generalization）说服力，接下来的重点分为两大数据维度验证：
1. **纯净度验证 (Extractor Transferability)**：换个雷达，我们的提取器依然能提取平滑、合乎物理规律的骨架。
2. **抗坍塌验证 (Codebook Usage)**：换个数据集，面对没见过的动作，全身码本 (Whole-body) 大面积死码，而我们的解耦码本 (5-Part) 依然高效活跃。

---

## 🛠️ Step 1: 引入与预处理新数据集 (Cross-Dataset Preparation)
**目标**：寻找并清洗一个包含 "毫米波雷达 (mmWave) + 3D姿态真实标签 (GT)" 的高质量开源数据集。
* [ ] **调研并下载数据集**（候选推荐：`MMFi`, `HIBER`, 或 `mmBody`）。
* [ ] **数据对齐**：将新数据集的雷达特征格式转换为我们网络接收的 `(B, T, C, H, W)` 或类似格式。
* [ ] **骨架拓扑对齐**：将新数据集的真实 3D 骨架关节点映射到我们现有的 19 关节点或统一的标准格式。

## 🎯 Step 2: 骨架提取器的零样本跨域评估 (Zero-Shot Extractor Evaluation)
**目标**：证明不需要在新数据上微调，我们的 Extractor 也能抵抗不同雷达型号和环境带来的新型多径噪点。
* [ ] **加载 MARS 预训练权重** (`mars_optimized_final_260309_best.pth`)。
* [ ] **直接推理 (Zero-Shot Inference)**：在新数据集的 Test Set 上直接输出提取的 3D 骨架，保存为 `.npy`。
* [ ] **评测指标计算 (Metrics Calculation)**：必须严格跑一遍 `evaluate_ablation.py` 的逻辑：
    * **MPJPE / PA-MPJPE** (基于 Root-aligned 根节点对齐，展现姿态准度，剔除绝对测距误差)。
    * **PCK@5cm** (展现可用率)。
    * **Jitter & Bone Length Std** (最关键，证明我们的骨架没有因为遇到新雷达的高频噪点而像视觉模型那样“抽搐乱舞”)。

## 🧩 Step 3: [DONE] VQ-VAE 码本抗坍塌实验 (Codebook Anti-Collapse Analysis)
**状态：已完成 (Completed)**
* [x] **理论与实验验证跑通**：已在 `third_party_codebook/evaluate_codebook_collapse.py` 中测算出 NTU (Source) 存在 155万唯一姿态，并通过困惑度 (PPX) 与激活率 (Utilization) 定理，数学上证明了 Whole-Body 全局表征导致的灾难，和 5-Part 部件化极佳的组合泛化健康度。
* [x] **文本沉淀**：极具威慑力的对比论证已在 `utils/good_paper.md` Section 4.3 呈现。不需要为其他顶会跑重训代码，基于理论上限的计算降维打击足矣。

## 🚀 最新更新接下来的优先级：
此时架构的“特征提取(前端)”和“重构抗坍塌(中端)”都已完成硬核论证，当前面临的**两大剩余路线**为双管齐下：

**路线 A：大模型零样本动作语义对齐 (Zero-shot LLM Inference & Action Interpretation)**
* [ ] 拿本阶段得到的 Token（比如 MARS Test Set 下的），经过我们已构建的 `infer_action_with_api.py` (LLM 后端)，提取并形成思维链（CoT）推理词段。
* [ ] **核心论点**：证明正是由于 Step 3 中保住了极佳离散形态，才让不可读的雷达点云，能够完美被当前主流纯文本 LLM 进行零样本推理，赋予语义理解层面的降维打击。

**路线 B：骨架提取前端的绝对纯净度验证 (Cross-Domain Point Cloud Extractor Transfer)**
* [ ] 必须寻找一个新的 OOD 毫米波雷达数据集（如 MMFi、HIBER 等）。
* [ ] 不在该数据集上做任何微调（Zero-Shot），只使用 MARS 的最佳 checkpoint 剥离出骨架。
* [ ] 论证面对由于硬件更换、场景截然不同所产生的新型多径噪点，雷达到拓扑图的前端映射依然能输出符合人体物理约束（无严重抖动）的干净骨架。

## 🧠 Step 4: 大模型跨域语义推理准备 (Zero-shot LLM Inference Pipeline)
**目标**：用最终的自然语言验证收尾。
* [ ] 将 Step 3 生成的跨域 Token 序列导入 LLM。
* [ ] 利用现有的字典和 `infer_action_with_api.py` 生成动作描述。
* [ ] 对比看看，基于 Whole-body 坍塌码本生成的描述（胡言乱语），与基于 5-Part 码本生成的描述（解剖学精准描述）之间的巨大差异。

---
*Created on: 2026-03-25*
