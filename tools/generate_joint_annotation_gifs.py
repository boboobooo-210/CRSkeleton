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
import matplotlib
matplotlib.use('Agg')  # Set backend to Agg to avoid tkinter issues
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import importlib.util
from collections import defaultdict

# Add project root to path
project_root = Path(__file__).resolve().parents[1]
sys.path.append(str(project_root))

from utils.config import cfg_from_yaml_file
from models.GCNSkeletonTokenizer_10p import GCNSkeletonTokenizer_10p
from models.GCNSkeletonTokenizer_10p_final import GCNSkeletonTokenizer_10p_final
from models.GCNSkeletonTokenizer_10p_bone import GCNSkeletonTokenizer_10p_bone
from models.GCNSkeletonTokenizer_10p_bone_update import GCNSkeletonTokenizer_10p_bone_update
from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update
from datasets.build import build_dataset_from_cfg as build_dataset

def parse_args():
    parser = argparse.ArgumentParser(description='Generate Joint Annotation Images')
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='annotation_materials_joint')
    parser.add_argument('--samples_per_pair', type=int, default=3, help='Number of images per pair/token')
    parser.add_argument('--min_frequency', type=int, default=5, help='Minimum occurrences to include')
    parser.add_argument('--max_batches', type=int, default=-1, help='Batches to scan (default -1 for all)')
    parser.add_argument('--vis_mode', type=str, default='recon', choices=['original', 'recon', 'overlay'], 
                       help='Visualization mode: original (GT only), recon (Reconstructed only), overlay (GT+Recon)')
    parser.add_argument('--force_vocab_coverage', action='store_true', help='Force generation for ALL tokens (0-127) using decoder, even if unused')
    return parser.parse_args()

def normalize_skeleton(skeleton):
    """Normalize skeleton - Consistent with 10p visualization"""
    # Center at mean (Centroid)
    centroid = np.mean(skeleton, axis=0)
    centered = skeleton - centroid
    
    # Scale by max distance
    distances = np.sqrt(np.sum(centered**2, axis=1))
    max_distance = np.max(distances)
    
    if max_distance > 0:
        normalized = centered / max_distance
    else:
        normalized = centered
        
    return normalized

def align_skeleton_orientation(skeleton):
    """Align skeleton orientation - Consistent with 10p visualization"""
    # NTU Joint 0: SpineBase, 3: Head
    if len(skeleton) >= 4:
        pelvis = skeleton[0]
        head = skeleton[3]
        
        # Calculate Body Axis
        body_axis = head - pelvis
        body_axis_norm = np.linalg.norm(body_axis)
        
        if body_axis_norm > 1e-6:
            target_axis = np.array([0, 1, 0])
            body_axis_normalized = body_axis / body_axis_norm
            
            cos_angle = np.dot(body_axis_normalized, target_axis)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            
            # Only flip if upside down (> 120 degrees misalignment)
            if cos_angle < -0.5:
                rotation_matrix = np.array([
                    [1, 0, 0],
                    [0, -1, 0],
                    [0, 0, -1]
                ])
                skeleton = np.dot(skeleton, rotation_matrix.T)
    
    return skeleton

def align_pose(pose):
    """
    Align skeleton pose to Ego-Centric Coordinate (View-Invariant).
    This mimics the pre-processing used in ST-GCN/CTR-GCN training.
    
    1. Center at SpineBase (0).
    2. Rotate so Spine (0->20) aligns principally with Y-axis.
    3. Rotate so Shoulders/Hips align with X-axis.
    
    This effectively 'straightens' the body relative to the camera,
    removing camera tilt/rotation issues, but keeps local limb gestures.
    """
    # pose: (25, 3)
    # 0: SpineBase, 1: SpineMid, 20: SpineShoulder
    # 8: ShoulderRight, 4: ShoulderLeft (NTU Indices)
    
    # 1. Center at SpineBase
    pose = pose - pose[0:1, :]
    
    # 2. Calculate Body Principal Axis (SpineBase -> SpineShoulder)
    # We use this to define the 'Up' direction for the person
    v1 = pose[20] - pose[0] # Spine Vector
    
    # x_axis: Left Joint -> Right Joint
    x_vec = pose[8] - pose[4] # Left Shoulder to Right Shoulder
    # y_axis: SpineBase -> SpineShoulder
    y_vec = pose[20] - pose[0]
    
    # Normalize
    x_vec_norm = np.linalg.norm(x_vec)
    y_vec_norm = np.linalg.norm(y_vec)
    
    if x_vec_norm < 1e-6 or y_vec_norm < 1e-6:
        return pose # Cannot align degenerate pose
        
    x_vec = x_vec / x_vec_norm
    y_vec = y_vec / y_vec_norm
    
    # The true Z axis (body facing) is Cross(X, Y)
    z_vec = np.cross(x_vec, y_vec)
    z_vec_norm = np.linalg.norm(z_vec)
    if z_vec_norm < 1e-6:
        z_vec = np.array([0, 0, 1]) # Fallback
    else:
        z_vec = z_vec / z_vec_norm
    
    # Re-calculate true Y (orthogonal to Z and X) to form orthonormal basis
    # This assumes Shoulders define the local 'Horizontal', and facing defines 'Depth'
    # Then 'Up' is derived.
    y_vec_ortho = np.cross(z_vec, x_vec)
    y_vec_ortho = y_vec_ortho / (np.linalg.norm(y_vec_ortho) + 1e-6)
    
    # Construct Rotation Matrix to transform FROM Body Frame TO Canonical Frame
    # Body Frame axes: [x_vec, y_vec_ortho, z_vec]
    # We want these to map to [1,0,0], [0,1,0], [0,0,1]
    # So R * [x_vec] = [1,0,0], etc.
    # R = [x_vec, y_vec_ortho, z_vec]^T
    
    R = np.stack([x_vec, y_vec_ortho, z_vec]) # (3, 3)
    
    # Apply Rotation
    # pose shape (N, 3). we need (R @ pose.T).T = pose @ R.T
    # R is discrete orthogonal basis of the body.
    # Rotating the points by R projects them into this basis.
    pose_aligned = np.dot(pose, R.T)
    
    return pose_aligned

def create_rotating_gif(data, save_path, title="Skeleton", highlight_joints=None, recon_data=None):
    """
    Create a rotating skeleton GIF using matplotlib.
    data: (T, 25, 3) or (25, 3) - Original Skeleton (Ground Truth)
    recon_data: (T, 25, 3) or (25, 3) - Reconstructed Skeleton (Optional)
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
    
    # Use the first frame
    current_pose = data[0] if data.ndim == 3 else data
    vis_pose = align_pose(current_pose.copy())
    
    vis_pose_recon = None
    if recon_data is not None:
        current_pose_recon = recon_data[0] if recon_data.ndim == 3 else recon_data
        vis_pose_recon = align_pose(current_pose_recon.copy())

    # Determine bounds based on transformed coordinates
    mid_vals = np.array([0.0, 0.0, 0.0])
    max_range = 1.0 # Restore to 1.0 to fit the normalized skeleton (radius=1)

    def update(frame):
        ax.clear()
        ax.set_title(title)
        ax.set_xlim(-max_range, max_range) # Range -1.0 to 1.0
        ax.set_ylim(-max_range, max_range) 
        ax.set_zlim(-max_range, max_range)
        ax.set_xlabel('X (Right)')
        ax.set_ylabel('Z (Depth)')
        ax.set_zlabel('Y (Height)')
        
        try:
            ax.set_box_aspect([1, 1, 1])
        except AttributeError:
            pass

        # Rotate view
        ax.view_init(elev=10, azim=frame)
        
        # Helper to plot skeleton
        def plot_one_skeleton(p, color_nodes, color_edges, alpha=0.3, size=10):
            ax.scatter(p[:, 0], p[:, 2], p[:, 1], c=color_nodes, marker='o', s=size, alpha=alpha)
            for i, j in connections:
                ax.plot([p[i, 0], p[j, 0]],
                        [p[i, 2], p[j, 2]],
                        [p[i, 1], p[j, 1]], c=color_edges, alpha=alpha)
            
            # Highlight parts
            if highlight_joints:
                h_joints = list(highlight_joints)
                ax.scatter(p[h_joints, 0], p[h_joints, 2], p[h_joints, 1], c='red', marker='o', s=size*2)
                for i, j in connections:
                    if i in highlight_joints and j in highlight_joints:
                        ax.plot([p[i, 0], p[j, 0]],
                                [p[i, 2], p[j, 2]],
                                [p[i, 1], p[j, 1]], c='red', linewidth=2)

        # Plot logic
        if vis_pose_recon is not None:
            # If overlay, plot GT as Gray shadow, Recon as Blue/Red
            plot_one_skeleton(vis_pose, 'gray', 'gray', alpha=0.2, size=5)
            # Plot Reconstruction with emphasis
            plot_one_skeleton(vis_pose_recon, 'blue', 'blue', alpha=0.6, size=10)
        else:
            # Just Original
            plot_one_skeleton(vis_pose, 'gray', 'gray', alpha=0.3, size=10)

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
    
    # 自动选择模型类
    is_5p_model = '5p' in cfg.model.NAME
    if cfg.model.get('NAME') == 'GCNSkeletonTokenizer_10p_final':
        print("Using GCNSkeletonTokenizer_10p_final")
        model = GCNSkeletonTokenizer_10p_final(cfg.model)
    elif cfg.model.get('NAME') == 'GCNSkeletonTokenizer_10p_bone':
        print("Using GCNSkeletonTokenizer_10p_bone")
        model = GCNSkeletonTokenizer_10p_bone(cfg.model)
    elif cfg.model.get('NAME') == 'GCNSkeletonTokenizer_10p_bone_update':
        print("Using GCNSkeletonTokenizer_10p_bone_update")
        model = GCNSkeletonTokenizer_10p_bone_update(cfg.model)
    elif cfg.model.get('NAME') == 'GCNSkeletonTokenizer_5p_bone_update':
        print("Using GCNSkeletonTokenizer_5p_bone_update")
        model = GCNSkeletonTokenizer_5p_bone_update(cfg.model)
    else:
        print(f"Using Default {cfg.model.NAME}")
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
    
    # Load with strict=False to handle missing buffers (like joint_weights in older checkpoints)
    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    if missing_keys:
        print(f"Warning: Missing keys in state_dict: {missing_keys}")
    if unexpected_keys:
        print(f"Warning: Unexpected keys in state_dict: {unexpected_keys}")
        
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
    print("Forced augmentation to False for visualization.")
    
    dataset = build_dataset(dataset_cfg)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)
    
    # 3. Scan Dataset
    print(f"Scanning dataset (5p Mode: {is_5p_model})...")
    
    # Definitions
    if is_5p_model:
        # 0: Torso, 1: Left Group, 2: Right Group, 3: Left Leg, 4: Right Leg
        joint_groups = {
            'Torso': (0,),
            'Left_Upper_Limb': (1,),
            'Right_Upper_Limb': (2,),
            'Left_Lower_Limb': (3,),
            'Right_Lower_Limb': (4,)
        }
        # Highlight definitions for 5-part
        highlight_map = {
            'Torso': [0, 1, 2, 3, 20],
            'Left_Upper_Limb': [4, 5, 6, 7, 21, 22],
            'Right_Upper_Limb': [8, 9, 10, 11, 23, 24],
            'Left_Lower_Limb': [12, 13, 14, 15],
            'Right_Lower_Limb': [16, 17, 18, 19]
        }
    else:
        # 10-part definitions
        # 0: head, 1: spine
        # 2: left_arm, 3: left_forearm...
        joint_groups = {
            'Head_Spine': (0, 1),
            'Left_Upper_Limb': (2, 3),
            'Right_Upper_Limb': (4, 5),
            'Left_Lower_Limb': (6, 7),
            'Right_Lower_Limb': (8, 9)
        }
        highlight_map = {
            'Head_Spine': [0, 1, 2, 3, 20],
            'Left_Upper_Limb': [4, 5, 6, 7, 21, 22],
            'Right_Upper_Limb': [8, 9, 10, 11, 23, 24],
            'Left_Lower_Limb': [12, 13, 14, 15],
            'Right_Lower_Limb': [16, 17, 18, 19]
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
            tokens = model.encode(data) # (B, NumGroups)
            
            # --- Reconstruction (Optional) ---
            recon_data_batch = None
            if args.vis_mode in ['recon', 'overlay']:
                # Decode to get full reconstruction
                recon_data_batch = model.decode(tokens) # (B, 25, 3)
                recon_data_batch = recon_data_batch.cpu().numpy()
            
            data_cpu = data.cpu().numpy()
            tokens_cpu = tokens.cpu().numpy()
            
            B = data.shape[0]
            for b in range(B):
                sample_data = data_cpu[b]
                sample_tokens = tokens_cpu[b]
                sample_recon = recon_data_batch[b] if recon_data_batch is not None else None
                
                for group_name, indices in joint_groups.items():
                    # Extract tokens for this group
                    token_list = [sample_tokens[idx] for idx in indices]
                    token_tuple = tuple(token_list)
                    
                    pair_counts[group_name][token_tuple] += 1
                    
                    # Store sample if we don't have enough yet
                    if len(pair_samples[group_name][token_tuple]) < args.samples_per_pair:
                        # Store tuple (GT, Recon) or just GT
                        pair_samples[group_name][token_tuple].append((sample_data, sample_recon))
                        
            batches_processed += 1

    # 4. Generate GIFs
    print(f"Generating Images in {args.output_dir}...")
    os.makedirs(args.output_dir, exist_ok=True)
    
    total_images = 0
    
    for group_name, counts in pair_counts.items():
        group_dir = os.path.join(args.output_dir, group_name)
        os.makedirs(group_dir, exist_ok=True)
        
        # Sort pairs by frequency
        sorted_pairs = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        
        print(f"Processing {group_name}: Found {len(sorted_pairs)} unique combinations.")
        
        for token_tuple, count in sorted_pairs:
            if count < args.min_frequency:
                continue
                
            # Create folder for this token combination
            # Format: Tokens_{t1}_{t2}..._Count_{count}
            token_str = "_".join(map(str, token_tuple))
            pair_folder_name = f"Tokens_{token_str}_Count_{count}"
            pair_dir = os.path.join(group_dir, pair_folder_name)
            os.makedirs(pair_dir, exist_ok=True)
            
            samples = pair_samples[group_name][token_tuple]
            
            for k, (sample_data, sample_recon) in enumerate(samples):
                # Handle data shape (C, T, V) -> (T, V, C)
                if sample_data.shape[0] == 3:
                     sample_data = np.transpose(sample_data, (1, 2, 0)) # (T, V, C)
                
                if sample_recon is not None and sample_recon.shape[0] == 3:
                     sample_recon = np.transpose(sample_recon, (1, 2, 0))

                filename = f"sample_{k}.gif"
                save_path = os.path.join(pair_dir, filename)
                
                vis_recon = None
                if args.vis_mode == 'recon':
                    sample_data = sample_recon # Swap GT with Recon
                elif args.vis_mode == 'overlay':
                    vis_recon = sample_recon
                    vis_recon = sample_recon # Pass Recon as overlay
                    
                create_rotating_gif(
                    sample_data, 
                    save_path, 
                    title=f"{group_name} ({token_str})", 
                    highlight_joints=highlight_map.get(group_name),
                    recon_data=vis_recon
                )
                total_images += 1
                    

    # 5. Force Vocab Coverage (5p Mode Only)
    if args.force_vocab_coverage and is_5p_model:
        print("\n" + "=" * 40)
        print("FORCE VOCAB COVERAGE: Generating missing tokens...")
        codebook_size = 128  # Assuming 128 for 5p model. Update if configurable.
        
        # Try to infer codebook size
        try:
            codebook_size = model.semantic_codebooks.tokens_per_group
            print(f"Model reports {codebook_size} tokens per group.")
        except:
            print(f"Could not infer codebook size, defaulting to {codebook_size}")

        for group_idx, (group_name, _) in enumerate(joint_groups.items()):
            group_dir = os.path.join(args.output_dir, group_name)
            os.makedirs(group_dir, exist_ok=True)
            
            # Find missing tokens
            # pair_counts structure: {(token1,): count, (token2,): count, ...}
            used_tokens = set()
            for t_tuple, _ in pair_counts[group_name].items():
                if len(t_tuple) == 1:
                    used_tokens.add(t_tuple[0])
            
            missing_tokens = set(range(codebook_size)) - used_tokens
            print(f"Group {group_name}: Used {len(used_tokens)}, Missing {len(missing_tokens)} tokens.")
            
            if not missing_tokens:
                continue

            for t_idx in missing_tokens:
                # 1. Prepare Inputs
                # Shape: (B, NumGroups)
                # We need to construct a batch where the target group has the specific token ID
                # and other groups have dominant/default tokens or zeros.
                # Since the decoder works independently for groups (in 5p mode usually),
                # zeros for other groups should be fine, or might generate flat skeletons for those parts.
                
                # Careful: joint_groups keys order might matter if iterating.
                # joint_groups = {'Torso': (0,), 'Left_Upper_Limb': (1,), ...}
                
                target_group_idx = -1
                if 'Torso' in group_name: target_group_idx = 0
                elif 'Left_Upper_Limb' in group_name: target_group_idx = 1
                elif 'Right_Upper_Limb' in group_name: target_group_idx = 2
                elif 'Left_Lower_Limb' in group_name: target_group_idx = 3
                elif 'Right_Lower_Limb' in group_name: target_group_idx = 4
                
                if target_group_idx == -1: continue

                # Create synthetic input (1 sample)
                # Shape: (1, 5) assuming 5 groups
                # Initialize with 0
                synth_input = torch.zeros((1, 5), dtype=torch.long).to(device)
                synth_input[0, target_group_idx] = t_idx
                
                # To make visualization better, let's set other parts to a "Standard Pose" (e.g. T-pose tokens if known)
                # But 0 is usually fine if codebook 0 corresponds to a valid pose.
                
                # Decode
                with torch.no_grad():
                    # model.decode usually takes (B, Groups) and returns (B, 25, 3)
                    synth_recon = model.decode(synth_input) # (1, 25, 3)
                    synth_recon = synth_recon.cpu().numpy()[0]
                
                # Generate GIF
                token_str = str(t_idx)
                # Folder Naming Convention: Tokens_{id}_Count_0
                pair_folder_name = f"Tokens_{token_str}_Count_0_Synthesized"
                pair_dir = os.path.join(group_dir, pair_folder_name)
                os.makedirs(pair_dir, exist_ok=True)
                
                filename = "sample_synth.gif"
                save_path = os.path.join(pair_dir, filename)
                
                # Visualize
                # Highlight only the active part
                create_rotating_gif(
                    synth_recon, 
                    save_path, 
                    title=f"{group_name} ({token_str}) - Synthesized", 
                    highlight_joints=highlight_map.get(group_name)
                )
                total_images += 1

    print(f"Done! Generated {total_images} GIFs.")

if __name__ == '__main__':
    main()
