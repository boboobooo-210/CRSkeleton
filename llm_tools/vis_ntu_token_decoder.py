
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Add project root
sys.path.append(os.getcwd())

# Import Model
from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update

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
        current_offset += tokens_config.get(name, 256) # Default 256 if not specified
        
    print(f"Decoding with offsets: {offsets}")
        
    quantized_list = []
    codebooks = model.semantic_codebooks.group_codebooks
    
    with torch.no_grad():
        for i, group in enumerate(group_names):
            idx = tokens[:, i] # (T,)
            
            # Subtract offset
            idx_local = idx - offsets[group]
            
            # Check bounds
            vq = codebooks[group]
            num_emb = vq.embedding.size(0)
            if (idx_local < 0).any() or (idx_local >= num_emb).any():
                print(f"Warning: Index out of bounds for group {group}. Min: {idx_local.min()}, Max: {idx_local.max()}, Limit: {num_emb}")
                idx_local = torch.clamp(idx_local, 0, num_emb - 1)
                
            vecs = F.embedding(idx_local, vq.embedding) # (T, D)
            quantized_list.append(vecs)
        
        combined = torch.cat(quantized_list, dim=1) # (T, TotalD)

        
        # Pass through fusion
        global_features = model.global_fusion(combined)
        
        # Pass through reconstruction head
        recon_flat = model.reconstruction_head(global_features) # (T, 75)
        recon = recon_flat.reshape(-1, 25, 3)
        
    return recon.cpu().numpy()

def plot_skeleton(ax, xs, ys, zs, title=""):
    # NTU Skeleton connections
    connections = [
        (0, 1), (1, 20), (20, 2), (2, 3), # Spine
        (20, 4), (4, 5), (5, 6), (6, 7), (7, 21), (6, 22), # Left Arm
        (20, 8), (8, 9), (9, 10), (10, 11), (11, 23), (10, 24), # Right Arm
        (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
        (0, 16), (16, 17), (17, 18), (18, 19)  # Right Leg
    ]
    
    # 5-Part Colors
    # Torso: 0,1,2,3,20
    # Left Arm: 4,5,6,7,21,22
    # Right Arm: 8,9,10,11,23,24
    # Left Leg: 12,13,14,15
    # Right Leg: 16,17,18,19
    
    colors = {}
    for i in [0,1,2,3,20]: colors[i] = 'black'
    for i in [4,5,6,7,21,22]: colors[i] = 'red'
    for i in [8,9,10,11,23,24]: colors[i] = 'green'
    for i in [12,13,14,15]: colors[i] = 'blue'
    for i in [16,17,18,19]: colors[i] = 'orange'
    
    ax.cla()
    ax.set_title(title)
#     ax.set_xlim(-1, 1)
#     ax.set_ylim(-1, 1)
#     ax.set_zlim(-1, 1)
    
    for start, end in connections:
        x_pair = [xs[start], xs[end]]
        y_pair = [ys[start], ys[end]]
        z_pair = [zs[start], zs[end]]
        c = colors[start]
        ax.plot(x_pair, y_pair, z_pair, color=c, linewidth=2)
        
    ax.scatter(xs, ys, zs, c='gray', s=10)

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
        
    seq_tokens = tokens_object[idx] # (T, 5)
    print(f"Sequence {idx} shape: {seq_tokens.shape}")
    
    model = load_model(ckpt_path)
    if model is None: return
    
    print("Decoding...")
    coords = decode_tokens(model, seq_tokens) # (T, 25, 3)
    print(f"Decoded coordinates ranges: X[{coords[:,:,0].min():.2f}, {coords[:,:,0].max():.2f}]")
    
    # Plot frames
    # Take 8 frames
    num_frames = coords.shape[0]
    frame_indices = np.linspace(0, num_frames-1, 8, dtype=int)
    
    fig = plt.figure(figsize=(24, 6))
    fig.suptitle(f"NTU Val Index {idx} (Decoded from Tokens)", fontsize=16)
    
    for i, fidx in enumerate(frame_indices):
        ax = fig.add_subplot(1, 8, i+1, projection='3d')
        skeleton = coords[fidx] # (25, 3)
        # Skeletons are usually (X, Y, Z). 
        # Sometimes (C, V) -> (3, 25). 
        # My decode returns (T, 25, 3).
        
        # Note: NTU is usually Y-up or Z-up depending on processing.
        # Let's plot raw first.
        plot_skeleton(ax, skeleton[:, 0], skeleton[:, 1], skeleton[:, 2], title=f"T={fidx}")
        
    out_file = f"/home/uo/myProject/CRSkeleton/llm_tools/action_vis/ntu_vis_{idx}_decoded.png"
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    plt.savefig(out_file)
    print(f"Saved visualization to {out_file}")

if __name__ == '__main__':
    main()
