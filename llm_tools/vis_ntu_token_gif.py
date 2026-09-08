
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter

# Add project root
sys.path.append(os.getcwd())

# Import Model
from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update

# --- Constants & Configs from run_multi_group_pipeline.py ---

FINGER_JOINTS = [] # NTU 25 joints, usually we keep all 25 or filter some hands?
# In run_multi_group_pipeline.py, they filter fingers. 
# NTU 25 joints:
# 21, 22 are Left Hand Tips/Thumb
# 23, 24 are Right Hand Tips/Thumb
# Let's match the reference style.
FINGER_JOINTS_FILTER = [21, 22, 23, 24] 

SKELETON_EDGES = [
    (3, 2), (2, 20), (20, 1), (1, 0),  # Head & Spine
    (20, 4), (4, 5), (5, 6),           # Left Arm
    (6, 22), (6, 7), (7, 21),          # Left Hand
    (20, 8), (8, 9), (9, 10),          # Right Arm
    (10, 24), (10, 11), (11, 23),      # Right Hand
    (0, 12), (12, 13), (13, 14), (14, 15),  # Left Leg
    (0, 16), (16, 17), (17, 18), (18, 19)   # Right Leg
]

def load_model(ckpt_path):
    print(f"Loading model from {ckpt_path}")
    
    # Config from cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml
    config = {
        'num_joints': 25,
        'num_tokens': 2176,
        'token_dim': 256,
        'temporal_length': 1,
        'tokens_per_group': 512,
        'group_token_dim': 128,
        'tokens_config': {
            'torso': 128,
            'left_limb': 512,
            'right_limb': 512,
            'left_leg': 512,
            'right_leg': 512
        }
    }
    
    model = GCNSkeletonTokenizer_5p_bone_update(config=config)
    
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state_dict = ckpt['base_model'] if 'base_model' in ckpt else (ckpt['model'] if 'model' in ckpt else ckpt)
    
    new_state = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state[k[7:]] = v
        else:
            new_state[k] = v
            
    # Load weights
    try:
        model.load_state_dict(new_state, strict=False)
        print("Model loaded (strict=False)")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
        
    model.eval()
    return model

def decode_tokens(model, token_seq):
    # token_seq: (T, 5)
    device = next(model.parameters()).device
    tokens = torch.tensor(token_seq, dtype=torch.long, device=device)
    
    group_names = ['torso', 'left_limb', 'right_limb', 'left_leg', 'right_leg']
    
    # Calculate offsets based on model config
    tokens_config = model.semantic_codebooks.tokens_config
    offsets = {}
    current_offset = 0
    for name in group_names:
        offsets[name] = current_offset
        current_offset += tokens_config.get(name, 256)
        
    quantized_list = []
    codebooks = model.semantic_codebooks.group_codebooks
    
    with torch.no_grad():
        for i, group in enumerate(group_names):
            idx = tokens[:, i] # (T,)
            idx_local = idx - offsets[group]
            
            vq = codebooks[group]
            num_emb = vq.embedding.size(0)
            idx_local = torch.clamp(idx_local, 0, num_emb - 1)
                
            vecs = F.embedding(idx_local, vq.embedding) # (T, D)
            quantized_list.append(vecs)
        
        combined = torch.cat(quantized_list, dim=1) 
        global_features = model.global_fusion(combined)
        recon_flat = model.reconstruction_head(global_features)
        recon = recon_flat.reshape(-1, 25, 3)
        
    return recon.cpu().numpy()


def plot_skeleton_3d_style(ax, skeleton, title, color='red'):
    """Style borrowed from run_multi_group_pipeline.py"""
    
    skeleton = skeleton.copy()
    
    # FIX: NTU Coordinates are Y-up (Body is along Y-axis). 
    # Matplotlib 3D is Z-up (Vertical is Z-axis).
    # To fix "lying on the ground", we must swap Y and Z.
    # We also flip the new Y (old Z) to align depth correctly if needed, usually just swapping is enough for upright.
    
    # Mapping:
    # Plot X = Data X
    # Plot Y = Data Z
    # Plot Z = Data Y
    
    # USE COPY to avoid view modification issues!
    x = skeleton[:, 0].copy()
    y = skeleton[:, 1].copy()
    z = skeleton[:, 2].copy()
    
    skeleton[:, 0] = x
    skeleton[:, 1] = z
    skeleton[:, 2] = y  # Body height now on Z
    
    # Use the pipeline definition of edges (filtered)
    # Filter fingers
    edges = [e for e in SKELETON_EDGES if e[0] not in FINGER_JOINTS_FILTER and e[1] not in FINGER_JOINTS_FILTER]
    
    # Plot Bones
    for start_idx, end_idx in edges:
        start, end = skeleton[start_idx], skeleton[end_idx]
        ax.plot3D([start[0], end[0]], [start[1], end[1]], [start[2], end[2]],
                 color=color, alpha=0.8, linewidth=2.0)
    
    # Plot Joints (exclude fingers)
    for i in range(len(skeleton)):
        if i in FINGER_JOINTS_FILTER: continue
        joint = skeleton[i]
        ax.scatter(joint[0], joint[1], joint[2],
                  c=color, s=25, alpha=0.9, edgecolors='white', linewidth=0.5)
        
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    
    # Set Aspect Ratio & Limits
    center = np.mean(skeleton, axis=0) # Simple center
    # Fixed range for stability
    # NTU data is usually normalized [-1, 1] or similar
    max_range = 0.8
    
    ax.set_xlim([center[0] - max_range, center[0] + max_range])
    ax.set_ylim([center[1] - max_range, center[1] + max_range])
    ax.set_zlim([center[2] - max_range, center[2] + max_range])
    ax.set_box_aspect([1, 1, 1])
    
    ax.view_init(elev=15, azim=45)

def main():
    token_file = 'data/NTU_val_tokens.npz'
    ckpt_path = 'experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth'
    idx = 11
    
    print(f"Loading tokens from {token_file}")
    data = np.load(token_file, allow_pickle=True)
    tokens_object = data['tokens']
    
    if idx >= len(tokens_object):
        print("Index out of bounds")
        return
        
    seq_tokens = tokens_object[idx]
    print(f"Sequence {idx} shape: {seq_tokens.shape}")
    
    model = load_model(ckpt_path)
    if model is None: return
    
    print("Decoding...")
    coords = decode_tokens(model, seq_tokens) # (T, 25, 3)
    
    # Create GIF
    out_file = f"llm_tools/action_vis/ntu_vis_{idx}_animation.gif"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    
    fig = plt.figure(figsize=(10, 10))
    
    def animate(frame_idx):
        fig.clear()
        ax = fig.add_subplot(111, projection='3d')
        skeleton = coords[frame_idx]
        title = f"Index {idx} | Frame {frame_idx}/{len(coords)}"
        plot_skeleton_3d_style(ax, skeleton, title, color='crimson')
        plt.tight_layout()
        
    print(f"Generating GIF ({len(coords)} frames)...")
    anim = FuncAnimation(fig, animate, frames=len(coords), interval=100) # 10fps
    anim.save(out_file, writer=PillowWriter(fps=10), dpi=100)
    plt.close(fig)
    print(f"Saved GIF to {out_file}")

if __name__ == '__main__':
    main()
