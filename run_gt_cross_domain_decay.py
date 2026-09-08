import torch
import numpy as np
import os
import glob
from tqdm import tqdm
from utils.config import cfg_from_yaml_file


from models.build import build_model_from_cfg

from run_cross_domain_decay import map_mmfi_to_ntu, load_mmfi_arrays

def evaluate_gt_decay():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Let's find all ground_truth.npy in the MMFI dataset directory
    mmfi_gt_dir = "/home/uo/myProject/HumanPoint-BERT/data/MMFI"
    gt_files = glob.glob(os.path.join(mmfi_gt_dir, "*/*/*/ground_truth.npy"))
    
    print(f"Found {len(gt_files)} Ground Truth Sequence Files.")
    
    all_ntu_tensors = []
    print("Mapping Ground Truth Visual Skeletons to NTU-25 topology...")
    
    for gt_f in tqdm(gt_files):
        gt_data = np.load(gt_f) # (T, 17, 3)
        # Reshape to (1, T, 17, 3) to mimic Batch Size = 1
        gt_data = gt_data[np.newaxis, ...]
        
        # Apply the fix mapping (Y-flip + Centering + Interpolation + Normalization)
        # Wait, the patched map_mmfi_to_ntu from run_cross_domain_decay already encapsulates this!
        mapped_data = map_mmfi_to_ntu(gt_data) # returns torch Tensor (1, T, 25, 3)
        # Store as (T, 25, 3) to append
        all_ntu_tensors.append(mapped_data.squeeze(0).cpu().numpy())
        
    print("Done! Compiling batched execution...")
    
    model_configs = {
        "1-Part (Whole Body, 512)": {
            "cfg": "cfgs/NTU_models/gcn_skeleton_whole_body_1p_512.yaml",
            "ckpt": "experiments/gcn_skeleton_whole_body_1p_512/NTU_models/gcn_skeleton_whole_body_1p_512_ablation/ckpt-best.pth",
            "groups": ["whole_body"],
            "sizes": [512]
        }
        # "1-Part (Whole Body, 1024)": {
        #     "cfg": "cfgs/NTU_models/gcn_skeleton_whole_body_1p_1024.yaml",
        #     "ckpt": "experiments/gcn_skeleton_whole_body_1p_1024/NTU_models/gcn_skeleton_whole_body_1p_1024_ablation/ckpt-best.pth",
        #     "groups": ["whole_body"],
        #     "sizes": [1024]
        # },
        # "1-Part (Whole Body, 2176)": {
        #     "cfg": "cfgs/NTU_models/gcn_skeleton_whole_body_1p.yaml",
        #     "ckpt": "experiments/gcn_skeleton_whole_body_1p/NTU_models/gcn_skeleton_whole_body_1p_ablation/ckpt-best.pth",
        #     "groups": ["whole_body"],
        #     "sizes": [2176]
        # },
        # "5-Part (Ours)": {
        #     "cfg": "cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml",
        #     "ckpt": "experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth",
        #     "groups": ["torso", "left_limb", "right_limb", "left_leg", "right_leg"],
        #     "sizes": [128, 512, 512, 512, 512]
        # },
    
        # "1-Part (Whole Body, 2176)": {
        #     "cfg": "cfgs/NTU_models/gcn_skeleton_whole_body_1p.yaml",
        #     "ckpt": "experiments/gcn_skeleton_whole_body_1p/NTU_models/gcn_skeleton_whole_body_1p_ablation/ckpt-best.pth",
        #     "groups": ["whole_body"],
        #     "sizes": [2176]
        # },
        # "5-Part (Ours)": {
        #     "cfg": "cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml",
        #     "ckpt": "experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth",
        #     "groups": ["torso", "left_limb", "right_limb", "left_leg", "right_leg"],
        #     "sizes": [128, 512, 512, 512, 512]
        # }
    }
    
    # Evaluate
    for name, info in model_configs.items():
        print(f"\nEvaluating Visual Ground Truth Codebook Decay for {name} ...")
        args = type('Args', (), {'config': info['cfg']})()
        cfg = cfg_from_yaml_file(args.config)
        model = build_model_from_cfg(cfg.model).to(device)
        state = torch.load(info['ckpt'], map_location=device)['base_model']; state = {k.replace('module.', ''): v for k, v in state.items()}; model.load_state_dict(state)
        model.eval()
        
        all_tokens = []
        batch_size = 100
        
        # We'll treat every sequence as one batch element, or just batch all frames 
        # To avoid Memory errors, let's chunk all frames into batches of N frames => treated as (B, 1, 25, 3)
        flat_frames = np.concatenate(all_ntu_tensors, axis=0) # (Total_Frames, 25, 3)
        total_f = len(flat_frames)
        
        with torch.no_grad():
            for i in tqdm(range(0, total_f, batch_size)):
                batch_frames = flat_frames[i:i+batch_size]
                # model expects (B, 1, 25, 3) or similar skeleton_data
                b_sz = len(batch_frames)
                b_tensor = torch.from_numpy(batch_frames).view(b_sz, 1, 25, 3).to(device)
                tokens = model.encode(b_tensor) # (B, num_groups)
                if tokens.dim() == 3: tokens = tokens.reshape(-1, tokens.shape[-1])
                all_tokens.append(tokens.cpu().numpy())
                
        tokens_array = np.concatenate(all_tokens, axis=0)
        
        sum_unique = 0
        total_caps = sum(info['sizes'])
        
        for g_idx, group in enumerate(info['groups']):
            used = len(np.unique(tokens_array[:, g_idx]))
            counts = np.bincount(tokens_array[:, g_idx])
            probs = counts / counts.sum()
            probs = probs[probs > 0]
            entropy = -np.sum(probs * np.log2(probs))
            ppx = 2 ** entropy
            print(f"  - {group}: {used}/{info['sizes'][g_idx]} used, PPX={ppx:.1f}")
            sum_unique += used
            
        print(f"  => Total Unique: {sum_unique}/{total_caps} ({sum_unique/total_caps*100:.1f}%)")

if __name__ == "__main__":
    evaluate_gt_decay()
