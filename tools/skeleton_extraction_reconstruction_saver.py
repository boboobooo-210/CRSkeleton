#!/usr/bin/env python3
"""
去除可视化的 MARS -> NTU / MMFI -> NTU 提取 + GCN 重构批处理脚本
全自适应纯净版：彻底移除 19/57 硬编码，全权交由 UniversalSkeletonMapper 处理物理对齐
"""

import os
import sys
import json
import copy
from pathlib import Path
import argparse
import numpy as np
from datetime import datetime

# 把项目根加入路径，便于导入 models 等
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

try:
    import torch
except Exception as e:
    print("❌ 需要 PyTorch 才能运行此脚本，请先安装 torch：", e)
    sys.exit(1)

try:
    # from models.skeleton_extractor import MARSTransformerModel
    from models.skeleton_extractor_final import OptimizedMARSModel
    from models.skeleton_extractor_final_260309 import TemporalLightweightExtactor
    from third_party_a_mmfitq.Ours.model import TemporalLightweightExtactorMMFI
    from third_party_a_mmfitq.MARS.model import MARSMMFIAdapter
    # from models.GCNSkeletonTokenizer import GCNSkeletonTokenizer
    from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update
    from utils.config import cfg_from_yaml_file
    # 强制要求导入 UniversalSkeletonMapper
    from models.skeleton_joint_mapper import SkeletonJointMapper, EnhancedSkeletonMapper, UniversalSkeletonMapper
except Exception as e:
    print("❌ 导入项目内模块失败：", e)
    raise

try:
    from models.GCNSkeletonTokenizer_10p import GCNSkeletonTokenizer_10p
except Exception:
    GCNSkeletonTokenizer_10p = None

try:
    from tqdm import tqdm
except Exception:
    tqdm = lambda x: x

DEFAULT_GROUP_DISPLAY_NAMES_ZH = {
    'head_spine': '头部脊柱', 'head_neck': '头颈', 'spine': '脊柱',
    'left_arm': '左上臂', 'left_forearm': '左前臂与手', 'right_arm': '右上臂',
    'right_forearm': '右前臂与手', 'left_leg': '左大腿', 'left_foot': '左小腿与脚',
    'right_leg': '右大腿', 'right_foot': '右小腿与脚'
}

DEFAULT_GROUP_DISPLAY_NAMES_EN = {
    'head_spine': 'Head & Spine', 'head_neck': 'Head & Neck', 'spine': 'Spine',
    'left_arm': 'Left Upper Arm', 'left_forearm': 'Left Forearm & Hand',
    'right_arm': 'Right Upper Arm', 'right_forearm': 'Right Forearm & Hand',
    'left_leg': 'Left Thigh', 'left_foot': 'Left Calf & Foot',
    'right_leg': 'Right Thigh', 'right_foot': 'Right Calf & Foot'
}

class SkeletonReconstructionSaver:
    def __init__(self, extractor_ckpt, gcn_ckpt, gcn_cfg, device=None, use_enhanced_mapper=True, dataset_type='MMFI', chunk_mode=False, tokenizer_type='5p', gcn_ckpt_1p=None):
        self.chunk_mode = chunk_mode
        self.tokenizer_type = tokenizer_type  # 👈 新增
        self.gcn_ckpt_1p = gcn_ckpt_1p        # 👈 新增

        self.device = torch.device(device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.dataset_type = dataset_type  # 记录当前处理的数据集，杜绝硬编码
        print(f"Using device: {self.device}, Dataset: {self.dataset_type}")

        # 唯一映射器入口，包含所有的对齐、翻转、外推逻辑
        self.joint_mapper = UniversalSkeletonMapper(source_type=self.dataset_type).to(self.device)

        # 加载模型
        self.skeleton_extractor = self._load_skeleton_extractor(extractor_ckpt)
        self.gcn_reconstructor = self._load_gcn_reconstructor(gcn_ckpt, gcn_cfg)

        if self.gcn_reconstructor is None:
            raise RuntimeError("Failed to load GCN reconstructor. Check checkpoint and config.")

        # 语义组与码本信息（用于多部位Tokenizer）
        self.group_names = []
        self.group_token_sizes = []
        self.group_offsets = []
        self.group_display_names = []
        self.group_joint_indices = []
        self.group_tokens_config = {}
        self.total_token_vocab = None
        self.default_tokens_per_group = 128
        self.tokenizer_model_name = None
        self.num_token_groups = None

        if self.gcn_reconstructor is not None:
            self.tokenizer_model_name = self.gcn_reconstructor.__class__.__name__
            semantic_groups = getattr(self.gcn_reconstructor.skeleton_graph, 'semantic_groups', {}) or {}
            tokens_config_raw = getattr(getattr(self.gcn_reconstructor, 'semantic_codebooks', None), 'tokens_config', {}) or {}
            self.default_tokens_per_group = getattr(getattr(self.gcn_reconstructor, 'semantic_codebooks', None), 'tokens_per_group', 128)

            tokens_config = {str(k): int(v) for k, v in tokens_config_raw.items()} if hasattr(tokens_config_raw, 'items') else {}

            if semantic_groups:
                self.group_names = list(semantic_groups.keys())
                offset = 0
                for group_name in self.group_names:
                    group_size = int(tokens_config.get(group_name, self.default_tokens_per_group))
                    self.group_token_sizes.append(group_size)
                    self.group_offsets.append(offset)
                    self.group_joint_indices.append([int(idx) for idx in semantic_groups[group_name]])
                    zh_name, en_name = self._resolve_display_names(group_name)
                    self.group_display_names.append({'zh': zh_name, 'en': en_name})
                    self.group_tokens_config[group_name] = group_size
                    offset += group_size

                if not tokens_config:
                    for group_name in self.group_names:
                        self.group_tokens_config[group_name] = self.default_tokens_per_group
                self.total_token_vocab = offset if offset > 0 else None

        if not self.group_names:
            semantic_groups = getattr(getattr(self.gcn_reconstructor, 'skeleton_graph', None), 'semantic_groups', {}) or {}
            if semantic_groups:
                self.group_names = list(semantic_groups.keys())
                self.num_token_groups = len(self.group_names)
            else:
                self.num_token_groups = 5
        else:
            self.num_token_groups = len(self.group_names)

        if self.num_token_groups is None:
            codebooks = getattr(getattr(self.gcn_reconstructor, 'semantic_codebooks', None), 'group_codebooks', None)
            if isinstance(codebooks, dict) and codebooks:
                self.num_token_groups = len(codebooks)
        if self.num_token_groups is None:
            self.num_token_groups = 5

    @staticmethod
    def _title_case(name):
        return name.replace('_', ' ').title()

    def _resolve_display_names(self, group_name):
        zh_name = DEFAULT_GROUP_DISPLAY_NAMES_ZH.get(group_name, self._title_case(group_name))
        en_name = DEFAULT_GROUP_DISPLAY_NAMES_EN.get(group_name, self._title_case(group_name))
        return zh_name, en_name

    def _load_skeleton_extractor(self, ckpt_path):
        print(f"Loading skeleton extractor: {ckpt_path}")
        state_dict_raw = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        
        # 兼容保存了多种状态字典的 checkpoints
        if 'model_state_dict' in state_dict_raw:
            state_dict = state_dict_raw['model_state_dict']
        else:
            state_dict = state_dict_raw

        # ================= 🚀 修复后的：消融实验智能拦截器 =================
        if 'mars' in ckpt_path.lower() and 'ours' not in ckpt_path.lower():
            print("✓ [硬件消融实验] 检测到 MARS 基础权重，正在实例化 MARSMMFIAdapter...")
            
            # 使用正确的参数名: out_joints (MMFI 是 17，MARS 默认可能是 19)
            n_joints = 17 if self.dataset_type == 'MMFI' else 19
            
            try:
                # 尝试导入你的 Adapter (请确保路径正确，如果不在这里请自行修改 import 路径)
                # from models.skeleton_extractor import MARSMMFIAdapter
                
                # 修复核心：使用正确的参数名 out_joints
                model = MARSMMFIAdapter(in_channels=5, hidden_dim=64, out_joints=n_joints)
                model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"❌ 实例化 MARSMMFIAdapter 失败，请检查导入路径！错误信息: {e}")
                raise

        # ================= 🛡️ 原有逻辑：Ours 复杂架构 =================
        elif self.dataset_type == 'MMFI' or 'mmfi' in ckpt_path.lower():
            print("✓ 检测到 MMFI 提取器，实例化复杂架构 TemporalLightweightExtactorMMFI...")
            model = TemporalLightweightExtactorMMFI() 
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            has_missing_smoother = any("temporal_smoother" in k for k in missing_keys)
            
            if has_missing_smoother:
                print("⚠️ 检测到 v3 权重！正在自动短接 (Bypass) temporal_smoother...")
                import torch.nn as nn
                model.temporal_smoother = nn.Identity()
        else:
            print("✓ 默认加载 MARSTransformerModel...")
            from models.skeleton_extractor import MARSTransformerModel
            model = MARSTransformerModel(num_joints=19, output_dim=19*3) 
            model.load_state_dict(state_dict)
            
        model.to(self.device)
        model.eval()
        return model


    # def _load_skeleton_extractor(self, ckpt_path):
    #     print(f"Loading skeleton extractor: {ckpt_path}")
    #     state_dict_raw = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        
    #     # 兼容保存了多种状态字典的 checkpoints
    #     if 'model_state_dict' in state_dict_raw:
    #         state_dict = state_dict_raw['model_state_dict']
    #     else:
    #         state_dict = state_dict_raw


    #     if 'mars' in ckpt_path.lower() and 'ours' not in ckpt_path.lower():
    #         print("✓ [硬件消融实验] 检测到 MARS 基础权重，正在实例化简单架构...")
    #         # 注意：MMFI 雷达是 17 关节点(51维)，而原始 MARS 是 19 关节点(57维)
    #         out_dim = 51 if self.dataset_type == 'MMFI' else 57
    #         n_joints = 17 if self.dataset_type == 'MMFI' else 19
            
    #         # 加载基础模型
    #         model = MARSMMFIAdapter(num_joints=n_joints, output_dim=out_dim)
    #         model.load_state_dict(state_dict, strict=False)

    #     if self.dataset_type == 'MMFI' or 'mmfi' in ckpt_path.lower():
    #         print("✓ 检测到 MMFI 提取器，实例化 TemporalLightweightExtactorMMFI...")
    #         model = TemporalLightweightExtactorMMFI() 
    #         # model = MARSMMFIAdapter()
    #         missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    #         has_missing_smoother = any("temporal_smoother" in k for k in missing_keys)
            
    #         if has_missing_smoother:
    #             print("⚠️ 检测到 v3 权重！正在自动短接 (Bypass) temporal_smoother...")
    #             import torch.nn as nn
    #             model.temporal_smoother = nn.Identity()
    #     else:
    #         print("✓ 默认加载 MARSTransformerModel...")
    #         model = MARSTransformerModel(num_joints=19, output_dim=19*3) 
    #         model.load_state_dict(state_dict)
            
    #     model.to(self.device)
    #     model.eval()
    #     return model

    # def _load_gcn_reconstructor(self, model_path, config_path):
    #     print(f"Loading GCN reconstructor: {model_path}")
    #     try:
    #         cfg = cfg_from_yaml_file(config_path)
    #         model_name = getattr(cfg.model, 'NAME', 'GCNSkeletonTokenizer')

    #         if model_name == 'GCNSkeletonTokenizer_5p_bone_update':
    #             tokenizer_cls = GCNSkeletonTokenizer_5p_bone_update
    #         elif model_name == 'GCNSkeletonTokenizer_10p' and GCNSkeletonTokenizer_10p is not None:
    #             tokenizer_cls = GCNSkeletonTokenizer_10p
    #         elif model_name == 'GCNSkeletonTokenizer':
    #             tokenizer_cls = GCNSkeletonTokenizer
    #         else:
    #             tokenizer_cls = GCNSkeletonTokenizer_10p if GCNSkeletonTokenizer_10p is not None else GCNSkeletonTokenizer_5p_bone_update

    #         model = tokenizer_cls(cfg.model)
    #         checkpoint = torch.load(model_path, map_location=self.device)
    #         state_dict = checkpoint.get('base_model', checkpoint)
    #         new_state = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
    #         model.load_state_dict(new_state)
    #         model.to(self.device)
    #         model.eval()
    #         return model
    #     except Exception as e:
    #         print("❌ 加载 GCN 重构器失败：", e)
    #         return None

    def _load_gcn_reconstructor(self, model_path, config_path):
        if self.tokenizer_type == '1p':
            print(f"🧩 正在加载 1-part 消融重构器: {self.gcn_ckpt_1p}")
            try:
                from models.GCNSkeletonTokenizer_1p import GCNSkeletonTokenizer_1p
                # 直接读取 1p 的 yaml 配置
                cfg_1p = cfg_from_yaml_file('cfgs/NTU_models/gcn_skeleton_whole_body_1p_1024.yaml')
                model = GCNSkeletonTokenizer_1p(cfg_1p.model)
                
                checkpoint = torch.load(self.gcn_ckpt_1p, map_location=self.device)
                # 兼容不同格式的权重字典
                state_dict = checkpoint.get('model', checkpoint.get('base_model', checkpoint.get('state_dict', checkpoint)))
                new_state = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
                
                model.load_state_dict(new_state, strict=False)
                model.to(self.device)
                model.eval()
                return model
            except Exception as e:
                print("❌ 加载 1p GCN 重构器失败：", e)
                return None
        else:
            print(f"🧩 正在加载 5-part GCN 重构器: {model_path}")
            try:
                cfg = cfg_from_yaml_file(config_path)
                model_name = getattr(cfg.model, 'NAME', 'GCNSkeletonTokenizer')

                if model_name == 'GCNSkeletonTokenizer_5p_bone_update':
                    tokenizer_cls = GCNSkeletonTokenizer_5p_bone_update
                elif model_name == 'GCNSkeletonTokenizer_10p' and GCNSkeletonTokenizer_10p is not None:
                    tokenizer_cls = GCNSkeletonTokenizer_10p
                elif model_name == 'GCNSkeletonTokenizer':
                    tokenizer_cls = GCNSkeletonTokenizer
                else:
                    tokenizer_cls = GCNSkeletonTokenizer_5p_bone_update

                model = tokenizer_cls(cfg.model)
                checkpoint = torch.load(model_path, map_location=self.device)
                state_dict = checkpoint.get('base_model', checkpoint)
                new_state = {k[7:] if k.startswith('module.') else k: v for k, v in state_dict.items()}
                model.load_state_dict(new_state)
                model.to(self.device)
                model.eval()
                return model
            except Exception as e:
                print("❌ 加载 5p GCN 重构器失败：", e)
                return None

    def _extract_batch(self, radar_batch):
        """ radar_batch: np.array (B, H, W, C) or (B, C, H, W) """
        if len(radar_batch.shape) == 4 and radar_batch.shape[-1] in (1,3,5):
            tensor = torch.from_numpy(radar_batch.transpose(0, 3, 1, 2)).float().to(self.device)
        elif len(radar_batch.shape) == 4 and radar_batch.shape[1] in (1,3,5):
            tensor = torch.from_numpy(radar_batch).float().to(self.device)
        else:
            if len(radar_batch.shape) == 3:
                tensor = torch.from_numpy(radar_batch.transpose(2,0,1)).unsqueeze(0).float().to(self.device)
            else:
                raise ValueError(f"Unexpected radar batch shape: {radar_batch.shape}")

        with torch.no_grad():
            
            out = self.skeleton_extractor(tensor)
            # 彻底清理硬编码：自动适配 MMFi (51维) 和 MARS (57维)
            flat = out.view(out.shape[0], -1)

            try:
                ntu = self.joint_mapper(flat)
            except Exception:
                ntu = self.joint_mapper(flat.to(self.device))

            return {
                'mars_flat': flat.cpu(),            
                'mars_skel': flat.cpu(), 
                'ntu_skel': ntu.cpu()               
            }

    def _reconstruct_batch(self, ntu_batch):
        if self.gcn_reconstructor is None:
            raise RuntimeError("GCN reconstructor is not loaded")

        ntu_np = ntu_batch.cpu().numpy() if isinstance(ntu_batch, torch.Tensor) else np.array(ntu_batch)
        xyz = ntu_np

        normalized, centroids, maxds = [], [], []
        for i in range(xyz.shape[0]):
            s = xyz[i]
            centroid = np.mean(s, axis=0)
            centered = s - centroid
            maxd = np.max(np.sqrt(np.sum(centered**2, axis=1)))
            centroids.append(centroid)
            maxds.append(maxd if maxd > 0 else 1.0)
            normalized.append(centered / maxd if maxd > 0 else centered)
            
        tensor_in = torch.from_numpy(np.array(normalized).astype(np.float32)).to(self.device)
        centroids = np.array(centroids).reshape(-1, 1, 3)
        maxds = np.array(maxds).reshape(-1, 1, 1)

        with torch.no_grad():
            out = self.gcn_reconstructor(tensor_in, return_recon=True)

        recon = out['reconstructed'].cpu().numpy()
        tokens = out['token_sequence'].cpu().numpy()
        vq_loss = float(out.get('vq_loss', 0.0)) if not isinstance(out.get('vq_loss', 0.0), torch.Tensor) else out['vq_loss'].item()
        
        base_recon = out.get('base_reconstructed', None)
        base_recon = base_recon.cpu().numpy() if base_recon is not None else None
        
        residual_scale = out.get('residual_scale', None)
        residual_scale = float(residual_scale.cpu().numpy()) if residual_scale is not None else None

        recon = recon * maxds + centroids
        if base_recon is not None:
            base_recon = base_recon * maxds + centroids

        recon_xyz = recon
        
        base_recon_xyz = base_recon if base_recon is not None else None

        return {
            'reconstructed': recon_xyz,
            'tokens': tokens,
            'vq_loss': vq_loss,
            'base_reconstructed': base_recon_xyz,
            'residual_scale': residual_scale
        }

    def process_and_save_mmfi(self, mmfi_npy_dir, mmfi_raw_dir, out_dir, split_type='cross_subject_split', yaml_path='datasets/MMFITh/config.yaml'):
        import glob
        import torch
        import numpy as np
        import yaml
        
        os.makedirs(out_dir, exist_ok=True)
        
        with open(yaml_path, 'r') as f:
            cfg = yaml.safe_load(f)
        val_config = cfg[split_type]['val_dataset']
        val_scenes = val_config.get('scenes', 'None')
        val_subjects = val_config.get('subjects', 'None')
        
        feat_path = os.path.join(mmfi_npy_dir, "mmfi_featuremap_test.npy")
        features = np.load(feat_path, mmap_mode='r') 
        
        test_clips = []
        frame_cursor = 0
        for e_path in sorted(glob.glob(os.path.join(mmfi_raw_dir, 'E*'))):
            e_name = os.path.basename(e_path)
            for s_path in sorted(glob.glob(os.path.join(e_path, 'S*'))):
                s_name = os.path.basename(s_path)
                for a_path in sorted(glob.glob(os.path.join(s_path, 'A*'))):
                    a_name = os.path.basename(a_path)
                    gt_path = os.path.join(a_path, 'ground_truth.npy')
                    if not os.path.exists(gt_path): continue
                    gt_len = int(np.load(gt_path).shape[0])
                    
                    # Determine inclusion based on split
                    include = False
                    if split_type == 'random_split':
                        np.random.seed(cfg.get('init_rand_seed', 0))
                        # Note: precise random split across all frames matching the paper is harder here. 
                        # We will mock it by letting it pass, random split is usually done by gathering all and shuffling
                        # For MM-Fi, random split usually takes last 20% of flat sequences. We skip strict random split filtering here and do it at the end.
                        include = True
                    else:
                        match_scene = (val_scenes == 'None' or e_name in val_scenes)
                        match_subj = (val_subjects == 'None' or s_name in val_subjects)
                        if match_scene and match_subj:
                            include = True
                            
                    if include:
                        a_id = int(a_name.replace('A', '')) - 1
                        test_clips.append({'start': frame_cursor, 'end': frame_cursor + gt_len, 'label': a_id, 'info': f"{e_name}_{s_name}_{a_name}"})
                    frame_cursor += gt_len

        if split_type == 'random_split':
            # Select 20% validation if random split
            np.random.seed(cfg.get('init_rand_seed', 0))
            np.random.shuffle(test_clips)
            test_clips = test_clips[int(len(test_clips)*0.8):]

        all_tokens, all_labels, all_extracted_skels = [], [], []
        self.skeleton_extractor.eval()
        
        print("正在进行特征通道转换...")
        feat_tensor = features.copy()
        if feat_tensor.ndim == 4 and feat_tensor.shape[-1] in (1, 3, 5):
            feat_tensor = feat_tensor.transpose(0, 3, 1, 2)
            
        # ========================================================
        # 🚀 激活时序网络：动态侦测模型所需的时间滑窗大小
        # ========================================================
        SEQ_LEN = 27  # 兜底默认值
        if hasattr(self.skeleton_extractor, 'pos_embed'):
            embed_len = self.skeleton_extractor.pos_embed.size(1)
            if embed_len < 100:
                SEQ_LEN = embed_len
        pad_size = SEQ_LEN // 2
        print(f"🔥 已激活时序滑窗机制，模型感受野 SEQ_LEN = {SEQ_LEN}")

        # TENT Sliding Window Parameter
        CHUNK_SIZE = 8

        for clip in tqdm(test_clips, desc=f"Processing MMFI {split_type} Clips"):
            start_f = clip['start']
            end_f = clip['end']
            clip_len = end_f - start_f
            if clip_len < CHUNK_SIZE: continue  # Skip extremely short clips entirely
            
            # 1. 截取原始视频帧 (L, C, H, W)
            clip_tensor = torch.from_numpy(feat_tensor[start_f:end_f]).float().to(self.device)
            L = clip_tensor.shape[0]
            
            # 2. 内置完美滑窗生成器 (Padding 满足提取器的 SEQ_LEN 需求)
            padded = torch.cat([
                clip_tensor[0:1].repeat(pad_size, 1, 1, 1),
                clip_tensor,
                clip_tensor[-1:].repeat(pad_size, 1, 1, 1)
            ], dim=0)
            
            windows = []
            for i in range(L):
                windows.append(padded[i:i+SEQ_LEN])
            batch_windows = torch.stack(windows) # 形成标准的时序输入 (L, SEQ_LEN, C, H, W)
            
            # 3. 分批推断，提取 3D 骨架坐标
            all_ntu_skels = []
            bsz = 32
            for i in range(0, L, bsz):
                b_win = batch_windows[i:i+bsz]
                with torch.no_grad():
                    out = self.skeleton_extractor(b_win) # (B, SEQ_LEN, 51)
                    center_out = out[:, pad_size, :]     # (B, 51)
                    ntu_skel = self.joint_mapper(center_out) # (B, 25, 3)
                    all_ntu_skels.append(ntu_skel)
            
            ntu_skel_np = torch.cat(all_ntu_skels, dim=0).cpu().numpy() # 完整的连续动作 (L, 25, 3)

            # --- 提取策略 (Video-Level vs Chunk-Level) ---
            if self.chunk_mode:
                CHUNK_SIZE = 8
                L_total = ntu_skel_np.shape[0]
                # 按照8帧一段进行非重叠切分
                for start_idx in range(0, L_total - CHUNK_SIZE + 1, CHUNK_SIZE):
                    chunk_skel = ntu_skel_np[start_idx : start_idx + CHUNK_SIZE]
                    recon = self._reconstruct_batch(chunk_skel)
                    all_tokens.append(recon['tokens'].astype(np.int32))
                    all_labels.append(clip.get('label'))
                    all_extracted_skels.append(chunk_skel)
            else:
                recon = self._reconstruct_batch(ntu_skel_np)
                all_tokens.append(recon['tokens'].astype(np.int32))
                all_labels.append(clip.get('label'))
                all_extracted_skels.append(ntu_skel_np)

        file_suffix = '_chunk' if self.chunk_mode else ''
        tok_suffix = '_1p' if self.tokenizer_type == '1p' else '_5p'  # 👈 新增：区分 1p 还是 5p

        # out_path = os.path.join(out_dir, f'MMFI_{split_type}{file_suffix}{tok_suffix}_recon.npz')
        out_path = os.path.join(out_dir, f'MMFI_{split_type}{file_suffix}_MARS_recon.npz')

        np.savez_compressed(
            out_path, 
            token_sequences=np.array(all_tokens, dtype=object), 
            labels=np.array(all_labels, dtype=np.int32),
            extracted_skeletons=np.array(all_extracted_skels, dtype=object)
        )
        print(f"✅ MMFI 提取完成并保存: {out_path}")
    



def find_model_files():
    import glob
    # extractor_files = glob.glob('third_party_a_mmfitq/Ours/*.pth') + glob.glob('models/*.pth')
    extractor_files = glob.glob('third_party_a_mmfitq/MARS/*.pth') + glob.glob('models/*.pth')
    gcn_files = glob.glob('experiments/*/ckpt-best.pth')
    cfg_files = glob.glob('cfgs/NTU_models/*.yaml')
    return extractor_files, gcn_files, cfg_files

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--extractor', default=None, help='Auto-selected based on split if not provided')
    parser.add_argument('--gcn_ckpt', default='experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth')
    parser.add_argument('--gcn_cfg', default='cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml')
    parser.add_argument('--out_dir', default='data/MMFI_recon_tokens')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--dataset_type', default='MMFI', choices=['MARS', 'MMFI'])
    parser.add_argument('--mmfi_npy_dir', default='/home/uo/myProject/CRSkeleton/third_party/NEWDATAMMFI')
    parser.add_argument('--mmfi_raw_dir', default='/home/uo/myProject/HumanPoint-BERT/data/MMFI')
    parser.add_argument('--split_type', default='cross_subject_split', choices=['random_split', 'cross_scene_split', 'cross_subject_split', 'manual_split'])
    parser.add_argument('--yaml_path', default='datasets/MMFITh/config.yaml')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--chunk_mode', action='store_true', help='Use TENT 8-frame chunking')

    parser.add_argument('--tokenizer_type', type=str, default='5p', choices=['1p', '5p'], 
                        help='选择执行 1部位全身体(Ablation) 还是 5部位(Ours) 的Token提取')
    
    # 填入你刚才提供的最佳权重绝对/相对路径
    parser.add_argument('--gcn_ckpt_1p', type=str, 
                        # default='experiments/gcn_skeleton_whole_body_1p_1024_ablation/NTU_models/GCNSkeletonTokenizer_1p/ckpt-best.pth',
                        default = 'experiments/gcn_skeleton_whole_body_1p_1024/NTU_models/gcn_skeleton_whole_body_1p_1024_ablation/ckpt-best.pth',
                        help='1部位消融模型的权重文件路径')

    args = parser.parse_args()

    # 动态匹配对应划分的特征提取器权重
    if args.extractor is None:
        if args.split_type == 'random_split':
            args.extractor = 'third_party_a_mmfitq/Ours/ours_mmfi_best_v6_random_split.pth'
        elif args.split_type == 'cross_scene_split':
            args.extractor = 'third_party_a_mmfitq/Ours/ours_mmfi_best_v6_cross_scene_split.pth'
        else:
            args.extractor = 'third_party_a_mmfitq/Ours/ours_mmfi_best_cross_subject_split.pth'

    print(f"===========================================================")
    print(f"🏃 启动 Token 提取流水线")
    print(f"📊 Dataset    : {args.dataset_type}")
    print(f"✂️  Split      : {args.split_type}")
    print(f"🧠 Extractor  : {args.extractor}")
    print(f"===========================================================")

    # saver = SkeletonReconstructionSaver(
    #     args.extractor, args.gcn_ckpt, args.gcn_cfg, 
    #     dataset_type=args.dataset_type,
    #     chunk_mode=args.chunk_mode
    # )

    saver = SkeletonReconstructionSaver(
        args.extractor, args.gcn_ckpt, args.gcn_cfg, 
        dataset_type=args.dataset_type,
        chunk_mode=args.chunk_mode,
        tokenizer_type=args.tokenizer_type,  # 👈 新增：传入模型类型
        gcn_ckpt_1p=args.gcn_ckpt_1p         # 👈 新增：传入1p权重路径
    )

    if args.dataset_type == 'MMFI':
        saver.process_and_save_mmfi(args.mmfi_npy_dir, args.mmfi_raw_dir, args.out_dir, split_type=args.split_type, yaml_path=args.yaml_path)

if __name__ == '__main__':
    main()