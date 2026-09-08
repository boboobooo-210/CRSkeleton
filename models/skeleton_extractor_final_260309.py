#!/usr/bin/env python3
"""
MARS骨架提取 - 连贯轻量版 (skeleton_extractor_final_260309.py)
==========================================================

核心优化：
1. 【轻量化】替换原本笨重的标准3D/2D卷积为 Depthwise Separable Convolutions (深度可分离卷积)。
2. 【时序连贯网络】加入 Lightweight Temporal Convolution (TCN)，强化上下文感受野，解决帧与帧之间的剧烈跳变。
3. 【运动学约束】添加基于滑动窗口的 Velocity Loss (速度/平滑损失) 和 Bone Length Loss (骨骼定长约束)。
"""

import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

plt.switch_backend('Agg')

# ============================================================================
# 全局配置
# ============================================================================
NUM_JOINTS = 19
OUTPUT_DIM = NUM_JOINTS * 3
BONE_CONNECTIONS = [
    (2, 3), (2, 18), (18, 4), (4, 5), (5, 6),
    (18, 7), (7, 8), (8, 9), (18, 1), (1, 0),
    (0, 10), (10, 11), (11, 12), (12, 13), (0, 14),
    (14, 15), (15, 16), (16, 17)
]
HAND_JOINT_INDICES = [12, 13, 16, 17]
LEG_JOINT_INDICES = [10, 11, 12, 13, 14, 15, 16, 17]  # 双侧下肢关节索引 (含脚踝/脚趾)
LEG_JOINT_WEIGHT = 2.5   # 腿部关节损失权重系数（相对于其他关节）
SEQ_LEN = 11  # 时序感受野大小（扩大以覆盖更长程运动趋势）

# ============================================================================
# GPU配置
# ============================================================================
def configure_gpu():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


# ============================================================================
# 轻量级算子
# ============================================================================
class DepthwiseSeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, 
                                   groups=in_channels, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x


# ============================================================================
# 时序连贯骨架网络 (Temporal-Spatial Extractor)
# ============================================================================
class TemporalLightweightExtactor(nn.Module):
    def __init__(self, input_channels=5, output_dim=57):
        super().__init__()
        
        # 1. 极轻量级空间主干 (8x8 -> 4x4 -> 1D特征)
        self.spatial_backbone = nn.Sequential(
            DepthwiseSeparableConv2d(input_channels, 32),
            DepthwiseSeparableConv2d(32, 64, stride=2), # -> 4x4
            DepthwiseSeparableConv2d(64, 128),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 64, kernel_size=1), # Compress parameters to avoid bulkiness
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.spatial_dim = 4 * 4 * 64 # 1024
        
        # 2. 时序平滑网络 (TCN): 扩展感受野 + 空洞卷积，解决瞬时闪动和长程运动丢失
        self.temporal_tcn = nn.Sequential(
            # Layer 1: 空洞率=2，感受野覆盖 ±2 帧
            nn.Conv1d(self.spatial_dim, 256, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            # Layer 2: 空洞率=4，感受野覆盖 ±4 帧
            nn.Conv1d(256, 128, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            # Layer 3: 普通卷积收敛特征
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True)
        )
        
        # 3. 回归头
        self.regressor = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        """
        支持多种输入模式从而兼容老版本的单帧测试与新版本的时序测试:
        - 序列训练输入: (B, T, 5, 8, 8)
        - 单帧测试输入: (B, 5, 8, 8) 将退化为 T=1
        """
        is_sequence = (x.dim() == 5)
        if is_sequence:
            B, T, C, H, W = x.shape
            x = x.view(B*T, C, H, W)
        else:
            B = x.size(0)
            T = 1
            
        # 空间特征提取
        feat = self.spatial_backbone(x)      # (B*T, 64, 4, 4)
        feat = feat.reshape(B * T, -1)       # (B*T, 1024)
        
        # 时序处理
        feat = feat.view(B, T, -1).transpose(1, 2) # (B, 1024, T)
        t_feat = self.temporal_tcn(feat)           # (B, 128, T)
        t_feat = t_feat.transpose(1, 2).contiguous() # (B, T, 128)
        
        # 逐帧回归
        t_feat = t_feat.view(B*T, -1)
        out = self.regressor(t_feat)         # (B*T, 57)
        
        if is_sequence:
            return out.view(B, T, -1)
        return out


# ============================================================================
# 数据集 (加入滑动窗口)
# ============================================================================
class TemporalRadarSkeletonDataset(Dataset):
    """加入滑窗机制，强制提供帧间上下文"""
    def __init__(self, features, labels, seq_len=SEQ_LEN):
        self.features = torch.FloatTensor(features) # (N, 5, 8, 8)
        self.labels = torch.FloatTensor(labels)     # (N, 57)
        self.seq_len = seq_len
        self.half = seq_len // 2
        self.N = len(self.features)

    def __len__(self):
        return self.N

    def __getitem__(self, idx):
        indices = np.clip(np.arange(idx - self.half, idx + self.half + 1), 0, self.N - 1)
        feat_seq = self.features[indices] # (seq_len, 5, 8, 8)
        label_seq = self.labels[indices]  # (seq_len, 57)
        return feat_seq, label_seq

def load_and_preprocess_data():
    print("🔄 加载MARS数据...")
    featuremap_train = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_train.npy').transpose(0, 3, 1, 2)
    featuremap_validate = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_validate.npy').transpose(0, 3, 1, 2)
    featuremap_test = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_test.npy').transpose(0, 3, 1, 2)
    
    labels_train = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_train.npy')
    labels_validate = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_validate.npy')
    labels_test = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_test.npy')
    
    return featuremap_train, featuremap_validate, featuremap_test, labels_train, labels_validate, labels_test

def create_data_loaders(train_f, train_l, val_f, val_l, test_f, test_l, batch_size=32):
    train_dataset = TemporalRadarSkeletonDataset(train_f, train_l)
    val_dataset = TemporalRadarSkeletonDataset(val_f, val_l)
    test_dataset = TemporalRadarSkeletonDataset(test_f, test_l)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_loader, val_loader, test_loader

# ============================================================================
# 损失函数 (运动学强化)
# ============================================================================
def reshape_to_joints(data: torch.Tensor) -> torch.Tensor:
    return data.view(-1, NUM_JOINTS, 3)

def compute_weighted_joint_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """对腿部关节（10~17）施加更大的重建惩罚，防止模型敷衍预测大幅腿部运动"""
    preds_j = reshape_to_joints(preds)    # (N, 19, 3)
    targets_j = reshape_to_joints(targets)
    weights = torch.ones(NUM_JOINTS, device=preds.device)
    weights[LEG_JOINT_INDICES] = LEG_JOINT_WEIGHT
    sq_err = (preds_j - targets_j) ** 2   # (N, 19, 3)
    weighted_sq = sq_err * weights.view(1, NUM_JOINTS, 1)  # broadcast
    return weighted_sq.mean()


def compute_accel_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """二阶加速度损失：专门抑制高频来回震荡型抖动（velocity loss 无法覆盖的部分）"""
    if preds.size(1) < 3:
        return torch.tensor(0.0, device=preds.device)
    pred_acc  = preds[:, 2:, :]  - 2 * preds[:, 1:-1, :]  + preds[:, :-2, :]
    target_acc = targets[:, 2:, :] - 2 * targets[:, 1:-1, :] + targets[:, :-2, :]
    return F.mse_loss(pred_acc, target_acc)


def compute_bone_length_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds_j = reshape_to_joints(preds)
    targets_j = reshape_to_joints(targets)
    losses = []
    for i, j in BONE_CONNECTIONS:
        pred_len = torch.norm(preds_j[:, i] - preds_j[:, j], dim=1)
        target_len = torch.norm(targets_j[:, i] - targets_j[:, j], dim=1)
        losses.append(torch.abs(pred_len - target_len))
    return torch.stack(losses, dim=1).mean()

def compute_total_loss(preds: torch.Tensor, targets: torch.Tensor) -> dict:
    """复合运动学损失：腿部加权重建 + 一阶速度 + 二阶加速度 + 骨骼定长约束"""
    # 腿部关节加权重建损失（替代纯 MSE，更关注下肢大幅运动）
    weighted_loss = compute_weighted_joint_loss(preds.reshape(-1, 57), targets.reshape(-1, 57))
    
    # 一阶速度损失（惩罚帧间突跳）
    if preds.size(1) > 1:
        pred_vel   = preds[:, 1:, :]   - preds[:, :-1, :]
        target_vel = targets[:, 1:, :] - targets[:, :-1, :]
        vel_loss = F.mse_loss(pred_vel, target_vel)
    else:
        vel_loss = torch.tensor(0.0, device=preds.device)
    
    # 二阶加速度损失（专门压制高频来回震荡）
    accel_loss = compute_accel_loss(preds, targets)
    
    # 骨骼骨段定长约束
    bone_loss = compute_bone_length_loss(preds.reshape(-1, 57), targets.reshape(-1, 57))
    
    # 权重分配：腿部加权重建 + 严格平滑 + 骨骼约束
    total_loss = 0.35 * weighted_loss + 0.25 * vel_loss + 0.25 * accel_loss + 0.15 * bone_loss
    
    return {
        'total':   total_loss,
        'weighted': weighted_loss,
        'vel':     vel_loss,
        'accel':   accel_loss,
        'bone':    bone_loss
    }

# ============================================================================
# 训练主循环
# ============================================================================
def train_model(model, train_loader, val_loader, device, num_epochs=100):
    print("🚀 启动时序连贯提取器训练...")
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=5, factor=0.5, min_lr=1e-6
    )
    
    best_val_loss = float('inf')
    
    # 提前准备模型保存路径
    save_path = 'mars_optimized_final_260309_best.pth'
    
    for epoch in range(num_epochs):
        model.train()
        train_loss_total = 0.0
        
        for batch_i, (feats, labels) in enumerate(train_loader):
            feats, labels = feats.to(device), labels.to(device)
            optimizer.zero_grad()
            
            preds = model(feats) # (B, T, 57)
            
            loss_dict = compute_total_loss(preds, labels)
            loss = loss_dict['total']
            
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # 缩小梯度裁剪阈值，进一步稳定训练
            optimizer.step()
            train_loss_total += loss.item()
            
        train_avg_loss = train_loss_total / len(train_loader)
        
        # 验证
        model.eval()
        val_loss_total = 0.0
        mae_center = 0.0
        with torch.no_grad():
            for feats, labels in val_loader:
                feats, labels = feats.to(device), labels.to(device)
                preds = model(feats)
                loss_dict = compute_total_loss(preds, labels)
                val_loss_total += loss_dict['total'].item()
                
                # Metric计算只需核心帧 (中心帧)
                cen = SEQ_LEN // 2
                pred_c = preds[:, cen, :].cpu().numpy()
                lbl_c = labels[:, cen, :].cpu().numpy()
                mae_center += mean_absolute_error(lbl_c, pred_c)
                
        val_avg_loss = val_loss_total / len(val_loader)
        mae_avg = mae_center / len(val_loader)
        
        scheduler.step(val_avg_loss)
        
        print(f"E{epoch+1:03d} | Train: {train_avg_loss:.5f} | Val: {val_avg_loss:.5f} | MAE: {mae_avg:.5f}")
        
        if val_avg_loss < best_val_loss:
            best_val_loss = val_avg_loss
            # 改名存带有260309标志的权重文件
            torch.save(model.state_dict(), save_path)
            print(f"   [✨ 新的最佳模型! 保存至: {save_path}]")
            
    print("✅ 训练完成!")

def main():
    device = configure_gpu()
    # 替换原本重的 OptimizedMARSModel 为轻量级时序模型
    model = TemporalLightweightExtactor().to(device)
    
    tr_f, v_f, ts_f, tr_l, v_l, ts_l = load_and_preprocess_data()
    train_loader, val_loader, test_loader = create_data_loaders(tr_f, tr_l, v_f, v_l, ts_f, ts_l, batch_size=32)
    
    train_model(model, train_loader, val_loader, device, num_epochs=100)

if __name__ == "__main__":
    main()
