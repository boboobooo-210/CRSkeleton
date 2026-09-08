import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.animation as animation
import os
import re
import argparse

# Define skeleton connections (0-based, NTU-25)
frames_connections = [
    (3, 2), (2, 20), (20, 1), (1, 0),  # Spine
    (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21), # Left Arm
    (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23), # Right Arm
    (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
    (0, 16), (16, 17), (17, 18), (18, 19)  # Right Leg
]

def load_data(data_file, labels_file, jsonl_file):
    print(f"Loading test data from {data_file}...")
    data = np.load(data_file)
    reconstructed = data['reconstructed'] 
    
    with open(labels_file, 'r') as f:
        labels_map = json.load(f)
        
    captions = []
    print(f"Reading {jsonl_file}...")
    if os.path.exists(jsonl_file):
        with open(jsonl_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.strip():
                    try:
                        captions.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    else:
        print(f"File {jsonl_file} not found!")
    
    return reconstructed, labels_map.get('test', labels_map.get('validate', labels_map.get('train', []))), captions

def parse_llm_response(response_str):
    """Extract Predicted Action Name from LLM JSON response string."""
    try:
        match = re.search(r'```json(.*?)```', response_str, re.DOTALL)
        if match:
            json_str = match.group(1)
        else:
            json_str = response_str
            
        data = json.loads(json_str)
        # Try finding label/action name or just return the technical description snippet
        if 'Predicted_Action_Name' in data:
            return data['Predicted_Action_Name']
        elif 'Technical_Description' in data:
            return "Narrative_Output"
        return "Unknown"
    except:
        return "Parse_Error"

def visualize_sample(frames, title, save_path):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    all_x = frames[:, :, 0].flatten()
    all_y = frames[:, :, 1].flatten()
    all_z = frames[:, :, 2].flatten()
    
    pad = 0.1
    min_x, max_x = all_x.min()-pad, all_x.max()+pad
    min_y, max_y = all_y.min()-pad, all_y.max()+pad
    min_z, max_z = all_z.min()-pad, all_z.max()+pad
    
    def update(num):
        ax.clear()
        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_y, max_y)
        ax.set_zlim(min_z, max_z)
        
        display_title = title.replace(" | ", "\n")
        ax.set_title(f"{display_title}\nFrame {num}")
        
        current_frame = frames[num]
        
        ax.scatter(current_frame[:, 0], current_frame[:, 1], current_frame[:, 2], c='r', marker='o')
        for start, end in frames_connections:
            x = [current_frame[start, 0], current_frame[end, 0]]
            y = [current_frame[start, 1], current_frame[end, 1]]
            z = [current_frame[start, 2], current_frame[end, 2]]
            ax.plot(x, y, z, c='b')
            
    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=100)
    print(f"Saving {save_path}...")
    ani.save(save_path, writer='pillow')
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Verify Inference Samples")
    parser.add_argument('--data_file', type=str, default='data/MARS_recon_tokens/test_recon.npz', help='Path to reconstructed npz data')
    parser.add_argument('--labels_file', type=str, default='data/mars_estimated_labels_all.json', help='Path to labels json')
    parser.add_argument('--jsonl_file', type=str, default='results/mars_test_objective_descriptions.jsonl', help='Path to output captions jsonl')
    parser.add_argument('--indices', type=str, nargs='+', default=[], help='List of indices to visualize (e.g. 0_0 0_1 1_2)')
    parser.add_argument('--all', action='store_true', help='Visualize all indices found in the jsonl file')
    parser.add_argument('--window_size', type=int, default=120, help='Window size for visualization')
    parser.add_argument('--stride', type=int, default=60, help='Stride used in generation')
    parser.add_argument('--out_dir', type=str, default='verification_vis', help='Output directory for GIFs')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    coords, test_segments, captions = load_data(args.data_file, args.labels_file, args.jsonl_file)
    
    if not args.indices and not args.all:
        print("No indices provided via --indices. Please provide some, e.g. --indices 0_0 0_1, or use --all to visualize everything.")
        return
        
    print(f"Loaded {len(captions)} captions. Selected {'ALL' if args.all else len(args.indices)} targets for visualization.")
    
    for count, cap in enumerate(captions):
        idx_str = cap.get('index', '')
        
        if not args.all and idx_str not in args.indices:
            continue
            
        label_name = cap.get('label_name', 'NoLabel') 
        response = cap.get('response', '')
        pred_name = parse_llm_response(response)
        
        try:
            parts = idx_str.split('_')
            seg_idx = int(parts[0])
            sub_idx = int(parts[1])
        except:
            print(f"Skipping malformed index: {idx_str}")
            continue
            
        if seg_idx >= len(test_segments):
            print(f"Segment index {seg_idx} out of range.")
            continue
            
        segment = test_segments[seg_idx]
        seg_start = segment['start_index']
        seg_end = segment['end_index']
        
        window_start = seg_start + (sub_idx * args.stride)
        window_end = min(window_start + args.window_size, seg_end)
        
        if window_start >= seg_end:
            print(f"Window start {window_start} >= Segment End {seg_end}")
            continue
            
        clip_frames = coords[window_start:window_end].copy()
        
        # Orient correctly (invert Z if originally inverted based on your data shape)
        clip_frames[:, :, 2] *= -1
        
        safe_pred = pred_name.replace(' ', '_').replace('/', '-')
        
        filename = f"{args.out_dir}/ID_{idx_str}_{safe_pred}.gif"
        title = f"ID: {idx_str} | Generated Objectively"
        
        print(f"Generating for {idx_str}...")
        visualize_sample(clip_frames, title, filename)

if __name__ == "__main__":
    main()
