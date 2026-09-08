#!/usr/bin/env python3
"""
Generate Joint Annotation GIFs (generate_joint_annotation_gifs.py)
==================================================================

Function:
Scans the NTU dataset for Limb Token Combinations (e.g., Left Arm + Left Forearm).
Generates GIFs for ALL unique combinations that appear more than a threshold (e.g., > 5 times).
This ensures coverage of both common and uncommon actions while filtering out noise.

Output Structure:
annotation_materials_joint/
  Left_Upper_Limb/
    Pair_12_34_Count_150/  (TokenA=12, TokenB=34, appeared 150 times)
      sample_0.gif
      sample_1.gif
      ...
  ...
"""

import os
import sys
import argparse
import torch
import numpy as np
from tqdm import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import importlib.util
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from utils.config import cfg_from_yaml_file
from models.GCNSkeletonTokenizer_10p import GCNSkeletonTokenizer_10p
from datasets.build import build_dataset_from_cfg as build_dataset

def parse_args():
    parser = argparse.ArgumentParser(description='Generate Joint Annotation Images')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='annotation_materials_joint')
    parser.add_argument('--samples_per_pair', type=int, default=3, help='Number of images per pair')
    parser.add_argument('--min_frequency', type=int, default=5, help='Minimum occurrences to include')
    parser.add_argument('--max_batches', type=int, default=-1, help='Batches to scan (default -1 for all)')
    return parser.parse_args()

def align_pose(pose):
    """
    Align skeleton pose to a canonical orientation.
    - Center at SpineBase (0)
    - Rotate so Spine (0->20) is aligned with +Y
    - Rotate so Shoulders (4->8) are aligned with +X
    """
    # pose: (25, 3)
    # 0: SpineBase, 20: SpineShoulder, 4: ShoulderLeft, 8: ShoulderRight
    
    # 1. Center at SpineBase
    pose = pose - pose[0:1, :]
    
    # 2. Rotate Spine (0->20) to align with +Y
    spine_vec = pose[20] - pose[0]
    norm_spine = np.linalg.norm(spine_vec)
    if norm_spine < 1e-6:
        return pose # Degenerate pose
        
    spine_vec = spine_vec / norm_spine
    target_up = np.array([0, 1, 0])
    
    # Rotation to align spine_vec to target_up
    axis = np.cross(spine_vec, target_up)
    axis_norm = np.linalg.norm(axis)
    
    if axis_norm < 1e-6:
        if np.dot(spine_vec, target_up) < 0:
            # 180 deg rotation around X
            R1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
            pose = pose @ R1.T
    else:
        axis = axis / axis_norm
        angle = np.arccos(np.clip(np.dot(spine_vec, target_up), -1.0, 1.0))
        
        # Rodrigues formula
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        R1 = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        pose = pose @ R1.T
    
    # 3. Rotate Shoulders to align with X axis (Facing Forward)
    # 4: Left Shoulder, 8: Right Shoulder
    # We want Left(4) -> Right(8) vector to point to -X (Standard T-pose: Left is +X, Right is -X? No, usually Left is +X)
    # Let's align Left(4) - Right(8) to +X (1, 0, 0).
    
    shoulder_vec = pose[4] - pose[8] # Left - Right
    # Project to XZ plane (y=0)
    shoulder_vec[1] = 0
    norm_shoulder = np.linalg.norm(shoulder_vec)
    
    if norm_shoulder > 1e-6:
        shoulder_vec = shoulder_vec / norm_shoulder
        # We want shoulder_vec to be [1, 0, 0]
        # Current basis: X'=shoulder_vec, Y'=[0,1,0], Z'=cross(X', Y')
        current_x = shoulder_vec
        current_y = np.array([0, 1, 0])
        current_z = np.cross(current_x, current_y)
        
        # R2 maps current basis to canonical basis
        R2 = np.stack([current_x, current_y, current_z])
        pose = pose @ R2.T
        
    return pose

def create_rotating_gif(data, save_path, title="Skeleton", highlight_joints=None):
    """
    Create a rotating skeleton GIF using matplotlib.
    data: (T, 25, 3) numpy array - we only use the first frame
    highlight_joints: list of joint indices to highlight
    """
    # NTU Skeleton Connections
    connections = [
        (3, 2), (2, 20), (20, 1), (1, 0), # Spine
        (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22), # Left Arm
        (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24), # Right Arm
        (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
        (0, 16), (16, 17), (17, 18), (18, 19)  # Right Leg
    ]

    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_proj_type('ortho') # Use orthographic projection to avoid perspective distortion
    
    # Use the first frame since it's static or we just want one pose
    current_pose = data[0] if data.ndim == 3 else data
    
    # Align pose to canonical orientation (Upright, Facing Forward)
    vis_pose = align_pose(current_pose.copy())

    # Determine bounds based on transformed coordinates
    mid_vals = np.array([0.0, 0.0, 0.0])
    max_range = 1.0 # 1 meter radius -> 2 meter box

    def update(frame):
        ax.clear()
        ax.set_title(title)
        ax.set_xlim(mid_vals[0] - max_range, mid_vals[0] + max_range)
        ax.set_ylim(mid_vals[2] - max_range, mid_vals[2] + max_range) # Plot Y is Depth (Z)
        ax.set_zlim(mid_vals[1] - max_range, mid_vals[1] + max_range) # Plot Z is Height (Y)
        ax.set_xlabel('X (Right)')
        ax.set_ylabel('Z (Depth)')
        ax.set_zlabel('Y (Height)')
        
        # Force equal aspect ratio
        try:
            ax.set_box_aspect([1, 1, 1])
        except AttributeError:
            pass

        # Rotate view
        ax.view_init(elev=10, azim=frame)
        
        # Plot all joints/connections in faint gray first
        # Map: Data X -> Plot X, Data Z -> Plot Y, Data Y -> Plot Z
        ax.scatter(vis_pose[:, 0], vis_pose[:, 2], vis_pose[:, 1], c='gray', marker='o', s=10, alpha=0.3)
        for i, j in connections:
            ax.plot([vis_pose[i, 0], vis_pose[j, 0]],
                    [vis_pose[i, 2], vis_pose[j, 2]],
                    [vis_pose[i, 1], vis_pose[j, 1]], c='gray', alpha=0.3)
            
        # Plot highlighted parts
        if highlight_joints:
            h_joints = list(highlight_joints)
            ax.scatter(vis_pose[h_joints, 0], vis_pose[h_joints, 2], vis_pose[h_joints, 1], c='red', marker='o', s=30)
            
            for i, j in connections:
                if i in highlight_joints and j in highlight_joints:
                    ax.plot([vis_pose[i, 0], vis_pose[j, 0]],
                            [vis_pose[i, 2], vis_pose[j, 2]],
                            [vis_pose[i, 1], vis_pose[j, 1]], c='red', linewidth=2)

    # Create rotation animation (360 degrees)
    frames = np.linspace(0, 360, 60) # 60 frames for full rotation
    anim = FuncAnimation(fig, update, frames=frames, interval=100)
    
    # Save as GIF
    anim.save(save_path, writer='pillow', fps=15)
    plt.close(fig)

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Load Config & Model
    cfg = cfg_from_yaml_file(args.config)
    model = GCNSkeletonTokenizer_10p(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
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
    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()
    
    # 2. Load Dataset
    dataset_cfg = cfg.dataset.train
    if '_base_' in dataset_cfg:
        base_cfg = dataset_cfg['_base_']
        for k, v in base_cfg.items():
            if k not in dataset_cfg:
                dataset_cfg[k] = v
        if 'others' in dataset_cfg:
            for k, v in dataset_cfg['others'].items():
                dataset_cfg[k] = v
    
    # Force disable augmentation for consistent visualization
    dataset_cfg['augment'] = False
    # Note: We MUST keep normalize=True because the model was trained on normalized data.
    # Disabling it causes the input distribution to shift, breaking the VQ-VAE encoding
    # and resulting in very few unique tokens (mode collapse).
    # dataset_cfg['normalize'] = False 
    print("Forced augmentation to False for visualization.")
    
    dataset = build_dataset(dataset_cfg)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
    
    # 3. Scan Dataset
    print("Scanning dataset for joint combinations...")
    
    # Definitions
    # 0: head_neck, 1: spine
    # 2: left_arm, 3: left_forearm
    # 4: right_arm, 5: right_forearm
    # 6: left_leg, 7: left_foot
    # 8: right_leg, 9: right_foot
    
    joint_groups = {
        'Left_Upper_Limb': (2, 3),
        'Right_Upper_Limb': (4, 5),
        'Left_Lower_Limb': (6, 7),
        'Right_Lower_Limb': (8, 9)
    }
    
    # Storage: group -> pair_tuple -> list of samples
    # Also track counts separately to filter later
    pair_samples = {k: defaultdict(list) for k in joint_groups.keys()}
    pair_counts = {k: defaultdict(int) for k in joint_groups.keys()}
    
    batches_processed = 0
    with torch.no_grad():
        for batch in tqdm(dataloader):
            if args.max_batches > 0 and batches_processed >= args.max_batches:
                break
            
            if isinstance(batch, (list, tuple)):
                if len(batch) >= 3 and isinstance(batch[2], torch.Tensor):
                    data = batch[2]
                elif isinstance(batch[0], torch.Tensor):
                    data = batch[0]
                else:
                    continue
            else:
                continue
                
            data = data.float().to(device)
            tokens = model.encode(data) # (B, 10)
            
            data_cpu = data.cpu().numpy()
            tokens_cpu = tokens.cpu().numpy()
            
            B = data.shape[0]
            for b in range(B):
                sample_data = data_cpu[b]
                sample_tokens = tokens_cpu[b]
                
                for group_name, (idx1, idx2) in joint_groups.items():
                    t1 = sample_tokens[idx1]
                    t2 = sample_tokens[idx2]
                    pair = (t1, t2)
                    
                    pair_counts[group_name][pair] += 1
                    
                    # Store sample if we don't have enough yet
                    if len(pair_samples[group_name][pair]) < args.samples_per_pair:
                        pair_samples[group_name][pair].append(sample_data)
                        
            batches_processed += 1

    # 4. Generate GIFs
    print(f"Generating Images in {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Map group names to joint indices for highlighting
    highlight_map = {
        'Left_Upper_Limb': [4, 5, 6, 7, 21, 22],
        'Right_Upper_Limb': [8, 9, 10, 11, 23, 24],
        'Left_Lower_Limb': [12, 13, 14, 15],
        'Right_Lower_Limb': [16, 17, 18, 19]
    }
    
    total_images = 0
    
    for group_name, counts in pair_counts.items():
        group_dir = os.path.join(args.output_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)
        
        # Sort pairs by frequency
        sorted_pairs = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        
        print(f"Processing {group_name}: Found {len(sorted_pairs)} unique pairs.")
        
        for (t1, t2), count in sorted_pairs:
            if count < args.min_frequency:
                continue
                
            # Create folder for this pair
            # Format: Pair_{t1}_{t2}_Count_{count}
            pair_folder_name = f"Pair_{t1}_{t2}_Count_{count}"
            pair_dir = os.path.join(group_dir, pair_folder_name)
            os.makedirs(pair_dir, exist_ok=True)
            
            samples = pair_samples[group_name][(t1, t2)]
            
            for k, sample_data in enumerate(samples):
                # Handle data shape
                if sample_data.ndim == 2: # (25, 3)
                    # Create rotating GIF
                    filename = f"sample_{k}.gif"
                    save_path = os.path.join(pair_dir, filename)
                    create_rotating_gif(sample_data, save_path, title=f"{group_name} ({t1},{t2})", highlight_joints=highlight_map.get(group_name))
                    total_images += 1
                    
                elif sample_data.ndim == 3: # (T, 25, 3)
                    filename = f"sample_{k}.gif"
                    save_path = os.path.join(pair_dir, filename)
                    create_rotating_gif(sample_data, save_path, title=f"{group_name} ({t1},{t2})", highlight_joints=highlight_map.get(group_name))
                    total_images += 1
                    
    print(f"Done! Generated {total_images} GIFs.")

if __name__ == '__main__':
    main()
