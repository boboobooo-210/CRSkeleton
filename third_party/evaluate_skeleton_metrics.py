import os
import sys
import json
import numpy as np
import scipy.linalg
import torch

# Ensure proper path for module loading
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# hupr_path = os.path.join(current_dir, 'third_party/HuPR')
# if hupr_path not in sys.path:
#     sys.path.insert(0, hupr_path)

from models.skeleton_extractor_final_260309 import TemporalLightweightExtactor
from HuPR.baseline_hupr_adapter import HuPRBaselineAdapter
from mmMesh.baseline_mmmesh_adapter import MmMeshBaselineAdapter
from RAPTR.baseline_raptr_adapter import RaptrBaselineAdapter
from RT_POSE.baseline_rtpose_adapter import RTPoseBaselineAdapter
from MARS.baseline_mars_adapter import MarsBaselineAdapter
from mmDiff.baseline_mmdiff_adapter import mmDiffBaselineAdapter

def load_data(gt_file, pred_file, labels_file):
    gt = np.load(gt_file, allow_pickle=True)
    gt = gt.reshape(-1, 3, 19).transpose(0, 2, 1) # (N, 19, 3)
    
    pred = np.load(pred_file, allow_pickle=True)
    pred = pred.reshape(-1, 3, 19).transpose(0, 2, 1) # (N, 19, 3)
    
    with open(labels_file, 'r') as f:
        labels_map = json.load(f)
    test_segments = labels_map.get('test', labels_map.get('validate', []))
    
    return gt, pred, test_segments

def root_relative(frames, root_index=0):
    # frames: (N, J, 3)
    root_pos = frames[:, root_index:root_index+1, :] # (N, 1, 3)
    return frames - root_pos

def calc_mpjpe(pred, gt):
    errors = np.linalg.norm(pred - gt, axis=2) # (N, 19)
    return np.mean(errors)

def calc_pampjpe(pred, gt):
    out = np.zeros_like(pred)
    for i in range(len(pred)):
        p = pred[i].copy()
        t = gt[i].copy()
        
        # Center them
        mu_p = p.mean(axis=0)
        mu_t = t.mean(axis=0)
        p_c = p - mu_p
        t_c = t - mu_t
        
        # Scale
        norm_p = np.linalg.norm(p_c)
        norm_t = np.linalg.norm(t_c)
        if norm_p > 0:
            p_c = p_c * (norm_t / norm_p)
            
        # Rotation
        R, _ = scipy.linalg.orthogonal_procrustes(p_c, t_c)
        out[i] = p_c @ R + mu_t
        
    errors = np.linalg.norm(out - gt, axis=2)
    return np.mean(errors)

def calc_pck(pred, gt, threshold=0.05):
    errors = np.linalg.norm(pred - gt, axis=2) # (N, 19)
    return np.mean(errors < threshold) * 100

def calc_temporal_smoothness(frames, segments):
    accel_list = []
    for seg in segments:
        s = seg['start_index']
        e = seg['end_index']
        clip = frames[s:e]
        if len(clip) > 2:
            accel = clip[2:] - 2*clip[1:-1] + clip[:-2]
            accel_list.append(accel)
    
    if not accel_list:
        return 0.0
    all_accel = np.concatenate(accel_list, axis=0)
    return np.mean(np.linalg.norm(all_accel, axis=-1))

def calc_bone_length_error(frames, segments, connections):
    std_list = []
    for seg in segments:
        s = seg['start_index']
        e = seg['end_index']
        clip = frames[s:e]
        if len(clip) < 5:
            continue
        
        bones = []
        for (u, v) in connections:
            bone_vec = clip[:, u, :] - clip[:, v, :]
            bone_len = np.linalg.norm(bone_vec, axis=-1) # (T,)
            bones.append(bone_len)
        bones = np.array(bones) # (num_bones, T)
        std_per_bone = np.std(bones, axis=1) # (num_bones,)
        std_list.append(np.mean(std_per_bone))
    
    if not std_list:
        return 0.0
    return np.mean(std_list)

def main():
    gt_file = '/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_test.npy'
    labels_file = 'data/mars_estimated_labels_all.json'
    
    # Load GT first for independent metrics
    print("Loading GT data...")
    gt = np.load(gt_file, allow_pickle=True)
    gt = gt.reshape(-1, 3, 19).transpose(0, 2, 1)
    
    with open(labels_file, 'r') as f:
        labels_map = json.load(f)
    test_segments = labels_map.get('test', labels_map.get('validate', []))
    
    gt_rel = root_relative(gt)
    
    # Define Models to Evaluate
    models_to_eval = [
        {
            "name": "MARS Baseline (Official)",
            "file": "third_party/MARS/predictions_mars_baseline.npy",
            "model_class": MarsBaselineAdapter
        },
        {
            "name": "mmMesh Baseline (Dual-Branch)",
            "file": "third_party/mmMesh/predictions_mmmesh_baseline.npy",
            "model_class": MmMeshBaselineAdapter
        },
        {
            "name": "HuPR Baseline (GCN)",
            "file": "third_party/HuPR/predictions_hupr_baseline.npy",
            "model_class": HuPRBaselineAdapter
        },
        {
            "name": "mmDiff Baseline (Diffusion)",
            "file": "third_party/mmDiff/predictions_mmdiff_baseline.npy",
            "model_class": mmDiffBaselineAdapter
        },
        {
            "name": "RT-POSE Baseline (3D-HRNet)",
            "file": "third_party/RT_POSE/predictions_rtpose_baseline.npy",
            "model_class": RTPoseBaselineAdapter
        },
        
        {
            "name": "RAPTR Baseline (Transformer)",
            "file": "third_party/RAPTR/predictions_raptr_baseline.npy",
            "model_class": RaptrBaselineAdapter
        },
        {
            "name": "**Ours (TemporalLightweight)**",
            "file": "predictions_mars_optimized_final_260309.npy",
            "model_class": TemporalLightweightExtactor
        }
    ]
    
    mars_connections = [
        (2, 3), (2, 18), (18, 4), (4, 5), (5, 6), 
        (18, 7), (7, 8), (8, 9), (18, 1), (1, 0), 
        (0, 10), (10, 11), (11, 12), (12, 13), 
        (0, 14), (14, 15), (15, 16), (16, 17)
    ]
    
    # GT Metrics
    j_gt = calc_temporal_smoothness(gt, test_segments) * 1000
    bl_std_gt = calc_bone_length_error(gt, test_segments, mars_connections) * 1000
    
    print("\n" + "="*80)
    print("   QUANTITATIVE EVALUATION RESULTS (MARS DATASET)")
    print("="*80)
    
    # Store table rows to write them to file as well
    table_lines = []
    
    header1 = "| Model (Method)                 | Parameters (M) | MPJPE (mm) ↓ | PA-MPJPE (mm) ↓ | PCK@5cm ↑ | Jitter (mm/f²) ↓ | Bone Length Std (mm) ↓ |"
    header2 = "|--------------------------------|----------------|--------------|-----------------|-----------|------------------|------------------------|"
    gt_row  = f"| {'Ground Truth':<30} | {'-':>14} | {'0.00':>12} | {'0.00':>15} | {'100.00%':>9} | {j_gt:>16.2f} | {bl_std_gt:>22.2f} |"
    
    table_lines.extend([header1, header2, gt_row])
    
    print("\nMarkdown Table for your paper:")
    print(header1)
    print(header2)
    print(gt_row)
    
    for m in models_to_eval:
        if not os.path.exists(m['file']):
            row_str = f"| {m['name']:<30} | {'TBD':>14} | {'File Not Found':>12} | {'...':>15} | {'...':>9} | {'...':>16} | {'...':>22} |"
            print(row_str)
            table_lines.append(row_str)
            continue
            
        # Load Preds
        pred = np.load(m['file'], allow_pickle=True)
        if pred.ndim == 2:
             pred = pred.reshape(-1, 3, 19).transpose(0, 2, 1)
        elif pred.ndim == 3 and pred.shape[1] == 3 and pred.shape[2] == 19:
             pred = pred.transpose(0, 2, 1)
        
        # Calc Params
        try:
            if m['model_class'] == HuPRBaselineAdapter:
                 model_inst = m['model_class'](dataset_type="MARS", in_channels=5, out_joints=19)
            elif m['model_class'] == MmMeshBaselineAdapter:
                 model_inst = m['model_class'](in_channels=5, spatial_size=8, hidden_dim=64)
            elif m['model_class'] == RaptrBaselineAdapter:
                 model_inst = m['model_class'](in_channels=5, hidden_dim=256, nheads=8, num_layers=4, out_joints=19)
            elif m['model_class'] == RTPoseBaselineAdapter:
                 model_inst = m['model_class'](in_channels=5, hidden_dim=64, out_joints=19)
            elif m['model_class'] == MarsBaselineAdapter:
                 model_inst = m['model_class'](in_channels=5, hidden_dim=64, out_joints=19)
            elif m['model_class'] == mmDiffBaselineAdapter:
                 model_inst = m['model_class'](in_channels=5, hidden_dim=128, out_joints=19)
            else:
                 model_inst = m['model_class'](input_channels=5, output_dim=57)
            params = sum(p.numel() for p in model_inst.parameters()) / 1e6
        except:
            params = 0.0
            
        # Calc Metrics
        pred_rel = root_relative(pred)
        mpjpe = calc_mpjpe(pred_rel, gt_rel) * 1000
        pa_mpjpe = calc_pampjpe(pred_rel, gt_rel) * 1000
        pck_50 = calc_pck(pred_rel, gt_rel, threshold=0.05)
        
        j_pred = calc_temporal_smoothness(pred, test_segments) * 1000
        bl_std_pred = calc_bone_length_error(pred, test_segments, mars_connections) * 1000
        
        row_str = f"| {m['name']:<30} | **{params:>6.2f}M**    | **{mpjpe:>6.2f}**    | **{pa_mpjpe:>7.2f}**   | **{pck_50:>5.2f}%** | **{j_pred:>10.2f}**   | **{bl_std_pred:>16.2f}**   |"
        print(row_str)
        table_lines.append(row_str)
    
    print("="*80)
    
    # Save the table to a markdown file
    output_md_path = os.path.join(current_dir, "evaluation_results_table.md")
    with open(output_md_path, "w", encoding="utf-8") as f:
        f.write("# Skeleton Extraction Evaluation Results\n\n")
        for line in table_lines:
            f.write(line + "\n")
            
    print(f"\n✅ Clean table saved to: {output_md_path}")

if __name__ == '__main__':
    main()
