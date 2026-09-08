import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import os
import argparse

# MARS 19-joint structure (0-based)
mars_connections = [
    (2, 3), (2, 18), (18, 4), (4, 5), (5, 6), 
    (18, 7), (7, 8), (8, 9), (18, 1), (1, 0), 
    (0, 10), (10, 11), (11, 12), (12, 13), 
    (0, 14), (14, 15), (15, 16), (16, 17)
]

# NTU 25-joint structure (0-based)
ntu_connections = [
    (3, 2), (2, 20), (20, 1), (1, 0),
    (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21),
    (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23),
    (0, 12), (12, 13), (13, 14), (14, 15),
    (0, 16), (16, 17), (17, 18), (18, 19)
]

def load_all_data(recon_file, labels_file, gt_file, extracted_file):
    # 1. Reconstructed points (25 joints)
    recon_data = np.load(recon_file)
    recon = recon_data['reconstructed']  # (7984, 25, 3)
    
    # 1.5 Tokens
    tokens = recon_data['token_sequences'] if 'token_sequences' in recon_data else None
    
    # 2. GT points (19 joints)
    gt_raw = np.load(gt_file, allow_pickle=True) # (7984, 57)
    gt = gt_raw.reshape(-1, 3, 19).transpose(0, 2, 1) # (7984, 19, 3)
    
    # 3. Extracted points (19 joints)
    ext_raw = np.load(extracted_file, allow_pickle=True) # (7984, 57)
    ext = ext_raw.reshape(-1, 3, 19).transpose(0, 2, 1) # (7984, 19, 3)
    
    # Segments configuration
    with open(labels_file, 'r') as f:
        labels_map = json.load(f)
    test_segments = labels_map.get('test', labels_map.get('validate', []))
    
    return gt, ext, recon, tokens, test_segments

def apply_orient_and_center(frames, is_recon=False):
    frames = frames.copy()
    if is_recon:
        # Reconstructed skeleton has inverted Z axis
        frames[:, :, 2] *= -1
    
    # GT and Extracted are centered around Y=1.9, Recon around Y=0.
    # To fix offset mismatch, we center all sequences independently 
    # to the origin based on their first frame's root joint (SpineBase = index 0)
    root_pos = frames[0, 0:1, :].copy()
    frames -= root_pos
    return frames

def visualize_triple_sample(gt_frames, ext_frames, recon_frames, tokens_clip, title, save_path):
    fig = plt.figure(figsize=(18, 6))
    
    # Titles
    axes = [
        fig.add_subplot(131, projection='3d'),
        fig.add_subplot(132, projection='3d'),
        fig.add_subplot(133, projection='3d')
    ]
    sub_titles = ["Ground Truth (19 joints)", "Radar Extracted (19 joints)", "Reconstructed (25 joints)"]
    
    # Calculate limits for all data to have consistent views
    all_data = np.concatenate([
        gt_frames.reshape(-1, 3), 
        ext_frames.reshape(-1, 3), 
        recon_frames.reshape(-1, 3)
    ], axis=0)
    
    # Calculate unified axis limits to preserve 3D proportion scale (1:1:1)
    mid_x = (all_data[:, 0].max() + all_data[:, 0].min()) * 0.5
    mid_y = (all_data[:, 1].max() + all_data[:, 1].min()) * 0.5
    mid_z = (all_data[:, 2].max() + all_data[:, 2].min()) * 0.5
    
    max_range = np.array([
        all_data[:, 0].max() - all_data[:, 0].min(),
        all_data[:, 1].max() - all_data[:, 1].min(),
        all_data[:, 2].max() - all_data[:, 2].min()
    ]).max() * 0.5
    
    pad = 0.1
    max_range += pad
    
    min_x, max_x = mid_x - max_range, mid_x + max_range
    min_y, max_y = mid_y - max_range, mid_y + max_range
    min_z, max_z = mid_z - max_range, mid_z + max_range
    
    token_text = fig.text(0.5, 0.05, "", ha='center', fontsize=14, fontweight='bold', 
                          bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray', boxstyle='round,pad=0.5'))

    def update(num):
        for idx, ax in enumerate(axes):
            ax.clear()
            ax.set_xlim(min_x, max_x)
            ax.set_ylim(min_y, max_y)
            ax.set_zlim(min_z, max_z)
            ax.set_title(f"{sub_titles[idx]}\nFrame {num}")
            
            # Select data based on subplot
            if idx == 0:
                current_frame = gt_frames[num]
                conns = mars_connections
                c_dot, c_line = 'g', 'g'
            elif idx == 1:
                current_frame = ext_frames[num]
                conns = mars_connections
                c_dot, c_line = 'orange', 'orange'
            else:
                current_frame = recon_frames[num]
                conns = ntu_connections
                c_dot, c_line = 'r', 'b'
                
            ax.scatter(current_frame[:, 0], current_frame[:, 1], current_frame[:, 2], c=c_dot, marker='o')
            for start, end in conns:
                if start < len(current_frame) and end < len(current_frame):
                    x = [current_frame[start, 0], current_frame[end, 0]]
                    y = [current_frame[start, 1], current_frame[end, 1]]
                    z = [current_frame[start, 2], current_frame[end, 2]]
                    ax.plot(x, y, z, c=c_line)
                    
        if tokens_clip is not None:
            t = tokens_clip[num]
            token_str = f"Tokens: [ Torso: {t[0]:>3} | Left Arm: {t[1]:>3} | Right Arm: {t[2]:>3} | Left Leg: {t[3]:>3} | Right Leg: {t[4]:>3} ]"
            token_text.set_text(token_str)
                    
        fig.suptitle(title, y=0.98, fontsize=14)
            
    ani = animation.FuncAnimation(fig, update, frames=len(gt_frames), interval=100)
    print(f"Saving {save_path}...")
    ani.save(save_path, writer='pillow')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Verify 3 Skeleton Types")
    parser.add_argument('--recon_file', type=str, default='data/MARS_recon_tokens_5p_260309/test_recon.npz')
    parser.add_argument('--labels_file', type=str, default='data/mars_estimated_labels_all.json')
    parser.add_argument('--gt_file', type=str, default='/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_test.npy')
    parser.add_argument('--extracted_file', type=str, default='/home/uo/myProject/HumanPoint-BERT/predictions_mars_transformer_torch.npy')
    
    parser.add_argument('--indices', type=str, nargs='+', default=['0_0', '1_0', '2_0'], help='List of indices e.g. 0_0 0_1')
    parser.add_argument('--all', action='store_true', help='Process all available valid indices')
    parser.add_argument('--window_size', type=int, default=120)
    parser.add_argument('--stride', type=int, default=60)
    parser.add_argument('--out_dir', type=str, default='verification_3_types')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    gt_all, ext_all, recon_all, tokens_all, test_segments = load_all_data(
        args.recon_file, args.labels_file, args.gt_file, args.extracted_file
    )
    
    # If --all is provided, generate list of all test segment indices
    if args.all:
        args.indices = []
        for i, segment in enumerate(test_segments):
            seg_start = segment['start_index']
            seg_end = segment['end_index']
            j = 0
            while seg_start + j * args.stride < seg_end:
                args.indices.append(f"{i}_{j}")
                j += 1

    for idx_str in args.indices:
        try:
            parts = idx_str.split('_')
            seg_idx = int(parts[0])
            sub_idx = int(parts[1])
        except:
            print(f"Skipping malformed index: {idx_str}")
            continue
            
        if seg_idx >= len(test_segments):
            print(f"Segment {seg_idx} out of bounds.")
            continue
            
        segment = test_segments[seg_idx]
        seg_start = segment['start_index']
        seg_end = segment['end_index']
        
        window_start = seg_start + (sub_idx * args.stride)
        window_end = min(window_start + args.window_size, seg_end)
        
        if window_start >= seg_end:
            print(f"Window {window_start} >= {seg_end}")
            continue
            
        gt_clip = apply_orient_and_center(gt_all[window_start:window_end], is_recon=False)
        ext_clip = apply_orient_and_center(ext_all[window_start:window_end], is_recon=False)
        recon_clip = apply_orient_and_center(recon_all[window_start:window_end], is_recon=True)
        tokens_clip = tokens_all[window_start:window_end] if tokens_all is not None else None
        
        filename = f"{args.out_dir}/Triple_ID_{idx_str}.gif"
        title = f"ID: {idx_str} | GT vs Extracted vs Recon"
        
        visualize_triple_sample(gt_clip, ext_clip, recon_clip, tokens_clip, title, filename)

if __name__ == "__main__":
    main()
