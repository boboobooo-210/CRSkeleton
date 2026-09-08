#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成 NTU 训练集的 Token 序列文件
用于 Phase 3 Alignment 训练数据生成
"""

import sys
import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path

# Add project root to path
sys.path.append(os.getcwd())

from utils.config import cfg_from_yaml_file
from utils.registry import Registry
from utils.registry import Registry
from datasets.build import build_dataset_from_cfg
from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update

def main():
    parser = argparse.ArgumentParser(description="Generate NTU Tokens")
    parser.add_argument('--config', type=str, required=True, help="Config file path")
    parser.add_argument('--checkpoint', type=str, required=True, help="Model checkpoint path")
    parser.add_argument('--output_file', type=str, default='data/NTU_train_tokens.npz', help="Output file path")
    parser.add_argument('--batch_size', type=int, default=64, help="Batch Size")
    parser.add_argument('--subset', type=str, default=None, choices=['train', 'val', 'test'], help="Dataset split override")
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Config
    cfg = cfg_from_yaml_file(args.config)
    
    # 2. Build Model
    print("Building Model...")
    model = GCNSkeletonTokenizer_5p_bone_update(cfg.model)
    model.to(device)
    model.eval()
    
    # 3. Load Checkpoint
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Handle state dict keys
    if 'base_model' in checkpoint:
        state_dict = checkpoint['base_model']
    elif 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
        
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=False)
    
    # 4. Build Dataset
    print("Building Dataset...")
    
    # Define a Custom Sequence Dataset Wrapper locally
    from datasets.NTUSkeletonRawDataset import NTU_Skeleton_Raw
    
    class NTUSequenceDataset(NTU_Skeleton_Raw):
        def __init__(self, config):
            # Hack: Inject return_sequence into config before super init if needed, 
            # or just override behavior.
            super().__init__(config)
            
        def _skeleton_to_pointcloud(self, skeleton_frames):
            """Override to return sequence"""
            if not skeleton_frames:
                return None
            
            # Return full sequence (T, 25, 3)
            seq = np.array(skeleton_frames, dtype=np.float32)
            if seq.shape[0] == 0: return None
            
            # Data Cleaning (same as original but per frame? or just raw?)
            # Keeping it simple: Just return raw valid sequence
            return seq

        def pc_norm(self, pc):
            """Override norm for sequence"""
            # pc: (T, 25, 3)
            # Center each frame
            centroid = np.mean(pc, axis=1, keepdims=True) # (T, 1, 3)
            pc = pc - centroid
            # Scale each frame
            m = np.max(np.sqrt(np.sum(pc**2, axis=2)), axis=1, keepdims=True)  # (T, 1)
            m[m == 0] = 1  # Avoid div zero
            pc = pc / m[:, :, None]
            return pc
            
        def _load_data(self):
            # We must override _load_data because the base class stores everything in self.data as a big numpy array.
            # We want a list of variable length arrays.
            # Copy-paste logic from base, but avoid np.array(self.data) at the end.
            
            self.data = []
            self.labels = []
            self.file_names = []
            
            print(f'[NTU_Skeleton_Raw(Seq)] Scanning {self.data_root}...')
            # ... (Reuse base class logic for file finding if possible? No, strictly tied)
            # Let's call super()._load_data() ? No, it will crash on np.array conversion.
            
            # Re-implement minimal load logic
            skeleton_files = [f for f in os.listdir(self.data_root) if f.endswith('.skeleton')]
            
            valid_files = []
            for file in skeleton_files:
                action_id = self._parse_action_id(file)
                if self._is_valid_action(action_id):
                    valid_files.append(file)
            
            if self.max_files and len(valid_files) > self.max_files:
                np.random.seed(42)
                valid_files = np.random.choice(valid_files, self.max_files, replace=False).tolist()
            
            file_splits = self._split_files(valid_files)
            subset_files = file_splits[self.subset]
            
            print(f'[NTU_Skeleton_Raw(Seq)] Loading {len(subset_files)} files for {self.subset}...')
            
            for idx, file in enumerate(subset_files):
                try:
                    skeleton_data = self._read_skeleton_file(os.path.join(self.data_root, file))
                    if skeleton_data is not None and len(skeleton_data) > 0:
                        point_cloud = self._skeleton_to_pointcloud(skeleton_data) # Uses our override
                        if point_cloud is not None:
                            self.data.append(point_cloud)
                            self.labels.append(self._parse_action_id(file))
                            self.file_names.append(file)
                except Exception as e:
                    print(f"Error loading {file}: {e}")
            
            self.labels = np.array(self.labels, dtype=np.int64)
            # Do NOT convert self.data to numpy array
            print(f'[NTU_Skeleton_Raw(Seq)] Loaded {len(self.data)} sequences.')

        def __getitem__(self, idx):
            data = self.data[idx].copy() # (T, 25, 3)
            label = self.labels[idx]
            
            # Normalize
            data = self.pc_norm(data)
            
            # Convert to torch
            data = torch.from_numpy(data).float()
            
            taxonomy_id = 'ntu_skeleton'
            model_id = f'ntu_{self.subset}_{idx:06d}'
            return taxonomy_id, model_id, data

    # Manually construct dataset arguments dictionary from EasyDict
    raw_train_cfg = cfg.dataset.train
    dataset_args = {}
    
    # 1. Expand _base_
    if '_base_' in raw_train_cfg:
        # Check if _base_ is a dict-like object
        base_content = raw_train_cfg['_base_']
        if isinstance(base_content, dict) or hasattr(base_content, 'keys'):
            for k, v in base_content.items():
                dataset_args[k] = v
                
    # 2. Overwrite with explicit args
    for k, v in raw_train_cfg.items():
        if k != '_base_':
            dataset_args[k] = v
            
    # 3. Merge 'others' if explicitly used (legacy support)
    if 'others' in raw_train_cfg:
        others_content = raw_train_cfg['others']
        if isinstance(others_content, dict) or hasattr(others_content, 'keys'):
            for k, v in others_content.items():
                dataset_args[k] = v

    # 4. Critical: Ensure NAME exists (Registry lookups depend on this)
    if 'NAME' not in dataset_args:
        print("⚠️  Config 'NAME' missing, injecting default 'NTU_Skeleton_Raw'")
        dataset_args['NAME'] = 'NTU_Skeleton_Raw'
        
    # FORCE settings
    dataset_args['single_frame'] = False 
    dataset_args['augment'] = False # Disable augmentation for token extraction
    if args.subset:
        dataset_args['subset'] = args.subset
    
    # Convert any remaining EasyDicts to pure dicts to be safe
    def dict_convert(d):
        if hasattr(d, 'items'):
            return {k: dict_convert(v) for k, v in d.items()}
        return d
        
    dataset_args = dict_convert(dataset_args)
    # Convert back to EasyDict because Dataset classes expect obj.ATTR access
    from easydict import EasyDict
    dataset_args = EasyDict(dataset_args)

    print("Instantiating Custom Sequence Dataset...")
    dataset = NTUSequenceDataset(dataset_args)
    
    # FORCE BATCH SIZE = 1 for variable sequence lengths
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1, # Must be 1 for variable sequences
        shuffle=False, # Important: No shuffle to keep order
        num_workers=4,
        drop_last=False
    )
    
    print(f"Dataset Size: {len(dataset)}")
    
    # 5. Inference Loop
    all_tokens = []
    all_labels = []
    
    # Mini-batch size for frame-wise processing to avoid OOM
    FRAME_BATCH_SIZE = 2048 
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Extracting Tokens (Sequence)")):
            # Batch items: [data, label, index] usually
            # data shape: (N, C, T, V, M) or (N, C, T, V)
            
            # 适配不同的 Dataset 返回格式
            if isinstance(batch, (list, tuple)):
                if len(batch) >= 4:
                     # NTUGroupedDataset format: (taxonomy_id, model_id, input_data, extra_dict)
                     # input_data is at index 2
                     data = batch[2]
                     # extra_dict is at index 3, containing 'labels'
                     label = batch[3]['labels']
                elif len(batch) == 3:
                     # NTU_Skeleton_Raw format: (taxonomy_id, model_id, data)
                     model_ids = batch[1]
                     data = batch[2]
                     
                     # 从 model_id 恢复 labels
                     # model_id 格式: ntu_{subset}_{idx:06d}
                     labels_list = []
                     for m_id in model_ids:
                         try:
                             # 提取索引
                             idx_str = m_id.split('_')[-1]
                             idx = int(idx_str)
                             if hasattr(dataset, 'labels'):
                                 labels_list.append(dataset.labels[idx])
                             else:
                                 # 尝试访问 hidden attribute if wrapped
                                 labels_list.append(-1)
                         except Exception as e:
                             print(f"Error parsing label for {m_id}: {e}")
                             labels_list.append(-1)
                     
                     label = torch.tensor(labels_list).to(device)
                else:
                    data = batch[0]
                    label = batch[1]
            else:
                data = batch['data']
                label = batch['label']
                
            data = data.float().to(device)
            # data expected: (1, T, 25, 3) 
            
            # Shape Standardization
            if data.dim() == 4: # (N, T, V, C) -> (1, T, 25, 3)
                N, T, V, C = data.shape
                # Insert fake M dim for compatibility with previous logic components?
                # Or just rewrite logic for simple (N, T, V, C).
                # Previous logic tried to handle M.
                # Let's simplify.
                M = 1
                data = data.unsqueeze(1) # (N, M, T, V, C)
            elif data.dim() == 5:
                N, C, T, V, M = data.shape # The old format? No, let's assume standard
                # If N, M, T, V, C?
                pass
            
            # Now we treat data as (N, M, T, V, C) where N=1, M=1 usually.
            if data.shape[-1] != 3:
                 # Standardize to (N, M, T, V, C=3)
                 if data.shape[1] == 3: # (N, C, T, V, M)
                      data = data.permute(0, 4, 2, 3, 1)
            
            N = data.shape[0]
            M = data.shape[1]
            T = data.shape[2]
            V = data.shape[3]
            C = data.shape[4]
            
            # Flatten to list of frames: (N*M*T, 1, V, C)
            flat_frames = data.view(-1, 1, V, C) 
            
            total_frames = flat_frames.shape[0]
            batch_tokens_list = []
            
            # Process in chunks
            for i in range(0, total_frames, FRAME_BATCH_SIZE):
                chunk = flat_frames[i : i + FRAME_BATCH_SIZE]
                
                # Forward pass
                # Note: Model expects (B, T, V, C). Here T=1.
                # Since T=1, the model's pooling (which pools T) becomes identity for T.
                # The model's internal pooling over joints gives us the token codes.
                
                # We disable reconstruction to save memory/compute
                outputs = model(chunk, return_recon=False)
                
                # Extract indices
                chunk_indices = None
                if isinstance(outputs, dict):
                    if 'token_sequence' in outputs:
                        chunk_indices = outputs['token_sequence'] # (Chunk, Group=5)
                    elif 'indices' in outputs:
                         chunk_indices = outputs['indices']
                
                if chunk_indices is None:
                     # Fallback
                     raise ValueError("Model output missing 'token_sequence' or 'indices'")
                
                if isinstance(chunk_indices, torch.Tensor):
                    chunk_indices = chunk_indices.cpu().numpy()
                    
                batch_tokens_list.append(chunk_indices)
                
            # Reassemble batch
            full_batch_indices = np.concatenate(batch_tokens_list, axis=0) # (N*M*T, 5)
            
            # Reshape back to (N, M, T, 5)
            # 5 is the number of semantic parts (Torso, LA, RA, LL, RL)
            full_batch_indices = full_batch_indices.reshape(N, M, T, -1)
            
            # Handle Multi-Person Strategy for Token Generation:
            # For "LEGO" construction, we likely focus on the primary actor.
            # Usually M=0 is the primary actor in NTU pre-processed info.
            # If we keep M, the structure is complex. 
            # Strategy: Keep only the first person (M=0) for alignment simplicity,
            # unless the configuration explicitly asks for multi-person.
            # Given "Action = Static Token" issue, let's simplify to (N, T, 5).
            
            # TODO: Future enhancement - check if M[1] is non-zero (interaction).
            # For now, select M=0.
            final_tokens = full_batch_indices[:, 0, :, :] # (N, T, 5)
            
            # Optional: Temporal Downsampling could be done here (e.g. taking every 4th frame)
            # But we save full resolution for maximum flexibility ("LEGO").
                
            if isinstance(label, torch.Tensor):
                label = label.cpu().numpy()
            
            all_tokens.append(final_tokens)
            all_labels.append(label)

    # 6. Save
    if not all_tokens:
        print("Error: No tokens extracted. Check model output or dataset.")
        return

    # Check for variable lengths
    lengths = [t.shape[1] for t in all_tokens]
    if len(set(lengths)) > 1:
        print(f"Detected variable sequence lengths (min={min(lengths)}, max={max(lengths)}). Saving as object array.")
        # Flatten batch dimension: List of (1, T, 5) -> List of (T, 5)
        all_tokens_clean = [t[0] for t in all_tokens]
        all_tokens = np.array(all_tokens_clean, dtype=object)
    else:
        all_tokens = np.concatenate(all_tokens, axis=0) # (Total_N, T, 5)

    all_labels = np.concatenate(all_labels, axis=0) # (Total_N,)
    print(f"Total Tokens Extracted: {len(all_tokens)} sequences")
    print(f"Total Labels Extracted: {all_labels.shape}")
    
    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    np.savez_compressed(args.output_file, tokens=all_tokens, labels=all_labels)
    print(f"Saved tokens (Sequence) and labels to {args.output_file}")

if __name__ == "__main__":
    main()
