import torch
import numpy as np
import sys
import os

# 把模型文件所在目录加入路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.skeleton_extractor_final_260309 import TemporalLightweightExtactor, SEQ_LEN, TemporalRadarSkeletonDataset

def generate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TemporalLightweightExtactor(input_channels=5, output_dim=57).to(device)
    model.load_state_dict(torch.load('mars_optimized_final_260309_best.pth', map_location=device))
    model.eval()

    test_data = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_test.npy')
    # test_data shape is (7984, 8, 8, 5) -> transpose to (7984, 5, 8, 8)
    test_data = test_data.transpose(0, 3, 1, 2)

    # Use the sliding window dataset
    dummy_labels = np.zeros((len(test_data), 57))
    dataset = TemporalRadarSkeletonDataset(test_data, dummy_labels, seq_len=SEQ_LEN)
    
    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    all_preds = []
    with torch.no_grad():
        for batch_x, _ in loader:
            x = batch_x.to(device) # (B, SEQ_LEN, 5, 8, 8)
            preds = model(x)       # (B, SEQ_LEN, 57)
            
            # Since model predicts sequence (B, SEQ_LEN, 57), we need the center frame
            cen_idx = SEQ_LEN // 2
            pred_cen = preds[:, cen_idx, :].cpu().numpy()
            all_preds.append(pred_cen)

    out_arr = np.concatenate(all_preds, axis=0)
    np.save('predictions_mars_optimized_final_260309.npy', out_arr)
    print(f"✅ Generated predictions_mars_optimized_final_260309.npy with shape {out_arr.shape}")

if __name__ == '__main__':
    generate()
