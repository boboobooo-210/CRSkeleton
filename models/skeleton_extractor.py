#!/usr/bin/env python3
"""
MARS + 轻量级Transformer骨架提取模型 (PyTorch版本)
结合原始MARS CNN架构和Transformer注意力机制
保持原始数据格式(n,8,8,5)不变，并在评估阶段输出轴向误差（米/厘米）
"""

import math
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

plt.switch_backend('Agg')

NUM_JOINTS = 19
OUTPUT_DIM = NUM_JOINTS * 3
BONE_LOSS_WEIGHT = 0.15
BONE_CONNECTIONS = [
    (2, 3), (2, 18), (18, 4), (4, 5), (5, 6),
    (18, 7), (7, 8), (8, 9), (18, 1), (1, 0),
    (0, 10), (10, 11), (11, 12), (12, 13), (0, 14),
    (14, 15), (15, 16), (16, 17)
]
# 手部关节索引: 左手 12,13, 右手 16,17
HAND_JOINT_INDICES = [12, 13, 16, 17]
# 肩部关节索引: 左肩 7, 右肩 14
SHOULDER_JOINT_INDICES = [7, 14]
BASE_LR = 5e-4
L1_LOSS_WEIGHT = 0.25
GRAD_CLIP_NORM = 1.0


# ---------------------------------------------------------------------------
# GPU配置
# ---------------------------------------------------------------------------
def configure_gpu():
    """配置GPU使用"""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"✓ GPU可用: {torch.cuda.get_device_name(0)}")
        print(f"  GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        return device
    print("❌ 未检测到GPU，将使用CPU")
    return torch.device('cpu')


# ---------------------------------------------------------------------------
# 注意力与主干模块
# ---------------------------------------------------------------------------
class SEBlock(nn.Module):
    """Squeeze-and-Excitation注意力块"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = F.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y))
        y = y.view(b, c, 1, 1)
        return x * y


class ResidualSEBlock(nn.Module):
    """残差块结合SE注意力"""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se_block = SEBlock(out_channels)
        self.relu = nn.ReLU(inplace=True)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se_block(out)
        out += identity
        out = self.relu(out)
        return out


class SpatialAttention(nn.Module):
    """空间注意力模块"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attention = torch.cat([avg_out, max_out], dim=1)
        attention = self.sigmoid(self.conv(attention))
        return x * attention


class PositionalEncoding(nn.Module):
    """位置编码模块"""

    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.pe[:seq_len, :].transpose(0, 1)


class LightweightTransformerBlock(nn.Module):
    """轻量级Transformer注意力块"""

    def __init__(self, d_model, num_heads=4, dff=256, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dff, d_model)
        )
        self.layernorm1 = nn.LayerNorm(d_model)
        self.layernorm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.mha(x, x, x)
        attn_output = self.dropout1(attn_output)
        out1 = self.layernorm1(x + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output)
        out2 = self.layernorm2(out1 + ffn_output)
        return out2


class EnhancedMARSBackbone(nn.Module):
    """增强的MARS主干网络 - 支持多尺度特征融合"""

    def __init__(self, input_channels=5, multi_scale=True):
        super().__init__()
        self.multi_scale = multi_scale
        self.initial_conv1 = nn.Conv2d(input_channels, 32, 3, padding=1)
        self.initial_bn1 = nn.BatchNorm2d(32)
        self.initial_conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.initial_bn2 = nn.BatchNorm2d(32)
        self.res_se_1 = ResidualSEBlock(32, 64)
        self.maxpool1 = nn.MaxPool2d(2, 2)
        self.res_se_2 = ResidualSEBlock(64, 128)
        self.spatial_att_1 = SpatialAttention()
        self.res_se_3 = ResidualSEBlock(128, 256)
        self.spatial_att_2 = SpatialAttention()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU(inplace=True)
        self.output_dim = 448 if multi_scale else 256

    def forward(self, x):
        x = self.relu(self.initial_bn1(self.initial_conv1(x)))
        x = self.relu(self.initial_bn2(self.initial_conv2(x)))
        feat1 = self.res_se_1(x)
        x = self.maxpool1(feat1)
        feat2 = self.res_se_2(x)
        feat2 = self.spatial_att_1(feat2)
        feat3 = self.res_se_3(feat2)
        feat3 = self.spatial_att_2(feat3)
        if self.multi_scale:
            feat1_pool = self.global_avg_pool(feat1).flatten(1)
            feat2_pool = self.global_avg_pool(feat2).flatten(1)
            feat3_pool = self.global_avg_pool(feat3).flatten(1)
            output = torch.cat([feat1_pool, feat2_pool, feat3_pool], dim=1)
        else:
            output = self.global_avg_pool(feat3).flatten(1)
        return output




class TransformerRegressionHead(nn.Module):
    """Transformer增强的回归头 - 渐进式降维"""

    def __init__(self, input_dim=256, output_dim=OUTPUT_DIM):
        super().__init__()
        self.feature_projection = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.seq_len = 8
        self.d_model = 64
        self.pos_encoding = PositionalEncoding(self.d_model, max_len=self.seq_len)
        self.transformer_1 = LightweightTransformerBlock(self.d_model, num_heads=4, dff=128)
        self.transformer_2 = LightweightTransformerBlock(self.d_model, num_heads=4, dff=128)
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
        self.regression_head = nn.Sequential(
            nn.Linear(self.d_model, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.feature_projection(x)
        batch_size = x.size(0)
        x = x.view(batch_size, self.seq_len, self.d_model)
        x = self.pos_encoding(x)
        x = self.transformer_1(x)
        x = self.transformer_2(x)
        x = x.transpose(1, 2)
        x = self.global_avg_pool(x).squeeze(-1)
        return self.regression_head(x)


class MARSTransformerModel(nn.Module):
    """完整的MARS+Transformer骨架提取模型"""

    def __init__(self, input_channels=5, output_dim=OUTPUT_DIM, multi_scale=True):
        super().__init__()
        self.backbone = EnhancedMARSBackbone(input_channels, multi_scale=multi_scale)
        input_dim = self.backbone.output_dim
        self.regression_head = TransformerRegressionHead(input_dim, output_dim)
        print(f"✓ 模型初始化完成 - 多尺度融合: {multi_scale}, 输入维度: {input_dim}")

    def forward(self, x):
        features = self.backbone(x)
        return self.regression_head(features)


# ---------------------------------------------------------------------------
# 数据与加载器
# ---------------------------------------------------------------------------
class RadarSkeletonDataset(Dataset):
    """雷达骨架数据集"""

    def __init__(self, features, labels, augment=False, noise_std=0.02):
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels)
        self.augment = augment
        self.noise_std = noise_std

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feats = self.features[idx]
        labels = self.labels[idx]
        if self.augment:
            noise = torch.randn_like(feats) * self.noise_std
            feats = feats + noise
            if torch.rand(1).item() > 0.5:
                scale = 1.0 + 0.02 * torch.randn(1).item()
                feats = feats * scale
        return feats, labels


def load_and_preprocess_data():
    """加载并预处理数据"""
    print("🔄 加载数据...")
    featuremap_train = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_train.npy')
    featuremap_validate = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_validate.npy')
    featuremap_test = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/featuremap_test.npy')
    print(f"训练数据: {featuremap_train.shape}")
    print(f"验证数据: {featuremap_validate.shape}")
    print(f"测试数据: {featuremap_test.shape}")
    labels_train = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_train.npy')
    labels_validate = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_validate.npy')
    labels_test = np.load('/home/uo/myProject/HumanPoint-BERT/data/MARS/labels_test.npy')
    print(f"标签数据: {labels_train.shape}")
    featuremap_train = np.transpose(featuremap_train, (0, 3, 1, 2))
    featuremap_validate = np.transpose(featuremap_validate, (0, 3, 1, 2))
    featuremap_test = np.transpose(featuremap_test, (0, 3, 1, 2))
    return (featuremap_train, featuremap_validate, featuremap_test,
            labels_train, labels_validate, labels_test)


def create_data_loaders(train_features, train_labels,
                        val_features, val_labels,
                        test_features, test_labels,
                        batch_size=32):
    train_dataset = RadarSkeletonDataset(train_features, train_labels, augment=True)
    val_dataset = RadarSkeletonDataset(val_features, val_labels)
    test_dataset = RadarSkeletonDataset(test_features, test_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    return train_loader, val_loader, test_loader


def reshape_to_joints_tensor(data: torch.Tensor) -> torch.Tensor:
    return data.view(-1, NUM_JOINTS, 3)


def compute_bone_length_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    preds_j = reshape_to_joints_tensor(preds)
    targets_j = reshape_to_joints_tensor(targets)
    losses = []
    for i, j in BONE_CONNECTIONS:
        pred_len = torch.norm(preds_j[:, i] - preds_j[:, j], dim=1)
        target_len = torch.norm(targets_j[:, i] - targets_j[:, j], dim=1)
        losses.append(torch.abs(pred_len - target_len))
    return torch.stack(losses, dim=1).mean()


def compute_weighted_joint_loss(preds: torch.Tensor, targets: torch.Tensor, hand_weight: float = 3.0) -> torch.Tensor:
    """
    计算关节自适应加权损失
    对手部关节施加更高权重以提升手势精度
    
    Args:
        preds: 预测值 (batch_size, 57)
        targets: 真实值 (batch_size, 57)
        hand_weight: 手部关节权重系数,默认3.0
    
    Returns:
        加权后的L1损失
    """
    preds_j = reshape_to_joints_tensor(preds)  # (B, 19, 3)
    targets_j = reshape_to_joints_tensor(targets)
    
    # 初始化权重张量,所有关节默认权重为1.0
    weights = torch.ones(NUM_JOINTS, device=preds.device)
    
    # 对手部关节施加高权重
    for idx in HAND_JOINT_INDICES:
        weights[idx] = hand_weight
    
    # 计算每个关节的L1误差: (B, 19, 3)
    joint_errors = torch.abs(preds_j - targets_j)
    
    # 对xyz三个维度求平均: (B, 19)
    joint_errors_mean = joint_errors.mean(dim=2)
    
    # 应用权重并计算加权平均
    weighted_errors = joint_errors_mean * weights.unsqueeze(0)  # (B, 19)
    
    return weighted_errors.mean()
    
    # 计算每个关节每个轴的L1误差: (B, 19, 3)
    joint_errors = torch.abs(preds_j - targets_j)
    
    # 应用分轴权重
    weighted_errors = joint_errors * weights.unsqueeze(0)  # (B, 19, 3)
    
    return weighted_errors.mean()


def compute_motion_amplitude_loss(preds: torch.Tensor, targets: torch.Tensor, margin: float = 0.05) -> torch.Tensor:
    """
    计算运动幅度损失
    惩罚预测的手部运动幅度小于真实幅度的情况
    
    Args:
        preds: 预测值 (batch_size, 57)
        targets: 真实值 (batch_size, 57)
        margin: 幅度容差阈值(米),默认5cm
    
    Returns:
        运动幅度损失
    """
    preds_j = reshape_to_joints_tensor(preds)  # (B, 19, 3)
    targets_j = reshape_to_joints_tensor(targets)
    
    amplitude_losses = []
    
    # 遍历每只手的关节
    for hand_idx in HAND_JOINT_INDICES:
        for shoulder_idx in SHOULDER_JOINT_INDICES:
            # 计算真实的手-肩距离
            gt_distance = torch.norm(targets_j[:, hand_idx] - targets_j[:, shoulder_idx], dim=1)  # (B,)
            
            # 计算预测的手-肩距离
            pred_distance = torch.norm(preds_j[:, hand_idx] - preds_j[:, shoulder_idx], dim=1)  # (B,)
            
            # 幅度差异
            amplitude_diff = gt_distance - pred_distance
            
            # 只惩罚预测幅度明显小于真实幅度的情况(即手势幅度不足)
            penalty = F.relu(amplitude_diff - margin)
            
            amplitude_losses.append(penalty)
    
    # 返回所有手-肩对的平均惩罚
    if amplitude_losses:
        return torch.stack(amplitude_losses).mean()
    return torch.tensor(0.0, device=preds.device)


def compute_adaptive_hand_weight(epoch: int, total_epochs: int = 150) -> float:
    """
    计算自适应手部权重：渐进式衰减策略
    
    训练策略:
    - Epoch 0-30 (0-20%):     weight = 3.0  (高权重快速学习手部)
    - Epoch 30-75 (20-50%):   weight = 3.0 → 2.0 (线性衰减释放约束)
    - Epoch 75-150 (50-100%): weight = 2.0  (稳定权重精细优化)
    
    Args:
        epoch: 当前训练轮次 (0-based)
        total_epochs: 总训练轮次
    
    Returns:
        当前epoch的手部权重系数
    """
    warmup_epochs = int(total_epochs * 0.2)  # 前20% (30 epochs)
    decay_end_epoch = 75  # 衰减结束于第75轮
    
    if epoch < warmup_epochs:
        # 阶段1: 高权重快速学习
        return 3.0
    elif epoch < decay_end_epoch:
        # 阶段2: 线性衰减 3.0 → 2.0
        progress = (epoch - warmup_epochs) / (decay_end_epoch - warmup_epochs)
        return 3.0 - 1.0 * progress
    else:
        # 阶段3: 稳定权重
        return 2.0


def summarize_axis_metrics(predictions: np.ndarray,
                           ground_truth: np.ndarray,
                           axis_names=("x", "y", "z")):
    metrics_per_axis = {}
    for idx, axis in enumerate(axis_names):
        start = idx * NUM_JOINTS
        end = start + NUM_JOINTS
        pred_axis = predictions[:, start:end]
        gt_axis = ground_truth[:, start:end]
        mae_m = mean_absolute_error(gt_axis, pred_axis)
        rmse_m = np.sqrt(mean_squared_error(gt_axis, pred_axis))
        metrics_per_axis[axis] = {
            "mae_m": mae_m,
            "mae_cm": mae_m * 100.0,
            "rmse_m": rmse_m,
            "rmse_cm": rmse_m * 100.0
        }
    return metrics_per_axis


# ---------------------------------------------------------------------------
# 训练与评估
# ---------------------------------------------------------------------------
def train_model(model, train_loader, val_loader, device, num_epochs=150):
    """训练模型"""
    print("🚀 开始训练MARS+Transformer模型...")
    print("📊 手部权重策略: 渐进式衰减")
    print("   - Epoch 0-30:   权重 3.0 (快速学习)")
    print("   - Epoch 30-75:  权重 3.0→2.0 (线性衰减)")
    print("   - Epoch 75-150: 权重 2.0 (稳定优化)")
    optimizer = optim.AdamW(model.parameters(), lr=BASE_LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10,
                                                    factor=0.5, min_lr=1e-6)
    criterion = nn.MSELoss()
    l1_fn = nn.L1Loss()
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 20
    train_losses = []
    val_losses = []

    for epoch in range(num_epochs):
        # 计算当前epoch的自适应手部权重
        current_hand_weight = compute_adaptive_hand_weight(epoch, num_epochs)
        
        model.train()
        train_loss = 0.0
        train_mse = 0.0
        train_mae = 0.0
        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad()
            outputs = model(batch_features)
            mse_loss = criterion(outputs, batch_labels)
            l1_loss = l1_fn(outputs, batch_labels)
            bone_loss = compute_bone_length_loss(outputs, batch_labels)
            weighted_loss = compute_weighted_joint_loss(outputs, batch_labels, hand_weight=current_hand_weight)
            amplitude_loss = compute_motion_amplitude_loss(outputs, batch_labels, margin=0.05)
            
            # 总损失 = MSE + 加权L1 + 骨长 + 幅度损失(0.2系数)
            loss = mse_loss + L1_LOSS_WEIGHT * weighted_loss + BONE_LOSS_WEIGHT * bone_loss + 0.2 * amplitude_loss
            
            loss.backward()
            clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            train_loss += loss.item()
            train_mse += mse_loss.item()
            train_mae += l1_loss.item()

        model.eval()
        val_loss = 0.0
        val_mse = 0.0
        val_mae = 0.0
        with torch.no_grad():
            for batch_features, batch_labels in val_loader:
                batch_features = batch_features.to(device)
                batch_labels = batch_labels.to(device)
                outputs = model(batch_features)
                mse_loss = criterion(outputs, batch_labels)
                l1_loss = l1_fn(outputs, batch_labels)
                bone_loss = compute_bone_length_loss(outputs, batch_labels)
                weighted_loss = compute_weighted_joint_loss(outputs, batch_labels, hand_weight=current_hand_weight)
                amplitude_loss = compute_motion_amplitude_loss(outputs, batch_labels, margin=0.05)
                
                loss = mse_loss + L1_LOSS_WEIGHT * weighted_loss + BONE_LOSS_WEIGHT * bone_loss + 0.2 * amplitude_loss
                
                val_loss += loss.item()
                val_mse += mse_loss.item()
                val_mae += l1_loss.item()

        train_loss /= len(train_loader)
        train_mse /= len(train_loader)
        train_mae /= len(train_loader)
        val_loss /= len(val_loader)
        val_mse /= len(val_loader)
        val_mae /= len(val_loader)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"Epoch {epoch+1:3d}/{num_epochs} - "
              f"Train Loss: {train_loss:.6f} (MSE {train_mse:.6f}, MAE {train_mae:.6f}) - "
              f"Val Loss: {val_loss:.6f} (MSE {val_mse:.6f}, MAE {val_mae:.6f}) - "
              f"Hand Weight: {current_hand_weight:.2f}")

        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            try:
                torch.save(model.state_dict(), 'mars_transformer_best_tmp.pth')
                if os.path.exists('mars_transformer_best.pth'):
                    os.remove('mars_transformer_best.pth')
                os.rename('mars_transformer_best_tmp.pth', 'mars_transformer_best.pth')
                print(f"✓ 保存最佳模型 (Val Loss: {val_loss:.6f})")
            except Exception as exc:
                print(f"⚠️ 模型保存失败: {exc}")
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    torch.save(model.state_dict(), 'mars_transformer_final.pth')
    print("✓ 保存最终模型")
    return train_losses, val_losses


def evaluate_model(model, test_loader, device):
    """评估模型并输出轴向误差指标"""
    print("📊 评估模型性能...")
    model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for batch_features, batch_labels in test_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)
            outputs = model(batch_features)
            all_predictions.append(outputs.cpu().numpy())
            all_labels.append(batch_labels.cpu().numpy())

    predictions = np.concatenate(all_predictions, axis=0)
    ground_truth = np.concatenate(all_labels, axis=0)
    mae = mean_absolute_error(ground_truth, predictions)
    mse = mean_squared_error(ground_truth, predictions)
    rmse = np.sqrt(mse)

    print("测试集性能:")
    print(f"MAE:  {mae:.6f}")
    print(f"MSE:  {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")

    axis_metrics = summarize_axis_metrics(predictions, ground_truth)
    for axis, values in axis_metrics.items():
        print(f"{axis.upper()}-axis MAE:  {values['mae_m']:.6f} m ({values['mae_cm']:.2f} cm)")
        print(f"{axis.upper()}-axis RMSE: {values['rmse_m']:.6f} m ({values['rmse_cm']:.2f} cm)")

    np.save('predictions_mars_transformer_torch.npy', predictions)
    print("✓ 预测结果已保存: predictions_mars_transformer_torch.npy")
    return predictions, ground_truth, mae, mse, rmse


# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
def main():
    """主函数"""
    print("MARS+Transformer骨架提取模型 (PyTorch版本)")
    print("=" * 60)
    device = configure_gpu()
    (train_features, val_features, test_features,
     train_labels, val_labels, test_labels) = load_and_preprocess_data()
    train_loader, val_loader, test_loader = create_data_loaders(
        train_features, train_labels,
        val_features, val_labels,
        test_features, test_labels,
        batch_size=32
    )
    print("\n🔧 模型配置:")
    print("  - 多尺度特征融合: 启用 (64 + 128 + 256 = 448维)")
    print("  - Transformer层数: 2层")
    print("  - 回归头: 渐进式降维设计")
    model = MARSTransformerModel(input_channels=5, output_dim=OUTPUT_DIM, multi_scale=True).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")

    train_model(model, train_loader, val_loader, device, num_epochs=150)

    try:
        model.load_state_dict(torch.load('mars_transformer_best.pth', map_location=device))
        print("✓ 成功加载最佳模型")
    except Exception as exc:
        print(f"⚠️ 加载最佳模型失败: {exc}")
        print("使用当前训练后的模型进行评估")

    evaluate_model(model, test_loader, device)
    print("\n🎉 MARS+Transformer训练完成 (PyTorch版本)!")
    print("✓ 最佳模型: mars_transformer_best.pth")
    print("✓ 最终模型: mars_transformer_final.pth")
    print("✓ 预测结果: predictions_mars_transformer_torch.npy")


if __name__ == "__main__":
    main()
