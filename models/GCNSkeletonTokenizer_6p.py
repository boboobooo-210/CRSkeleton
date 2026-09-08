"""
时空图卷积骨架Tokenizer - 6部分组版本 (Head, Spine, Left/Right Upper, Left/Right Lower)
基于用户反馈优化：将Arm/Forearm合并，Leg/Foot合并，以提升语义连贯性和码本利用率。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

# 导入模型注册器
try:
    from .build import MODELS
except ImportError:
    class SimpleRegistry:
        def register_module(self):
            def decorator(cls):
                return cls
            return decorator
    MODELS = SimpleRegistry()

class SkeletonGraph6P:
    """NTU RGB+D 25关节点的骨架图结构定义 - 6分组版本"""
    
    def __init__(self):
        # NTU RGB+D 25关节点连接关系
        self.skeleton_edges = [
            (3, 2), (2, 20), (20, 1), (1, 0),  # 躯干
            (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21), # 左臂
            (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23), # 右臂
            (0, 12), (12, 13), (13, 14), (14, 15), # 左腿
            (0, 16), (16, 17), (17, 18), (18, 19), # 右腿
        ]
        
        self.edges = [(i-1, j-1) for i, j in self.skeleton_edges]
        
        # 粗粒度语义分组：6个主要身体区域
        # 相比10p版本，合并了上下肢，旨在捕捉更完整的肢体运动语义
        self.semantic_groups = {
            'head_neck': [2, 3, 20],                      # 头部+颈部
            'spine': [0, 1, 2, 20],                       # 脊柱
            
            # 左上肢 (合并 Arm + Forearm)
            # 包含: 肩(20), 上臂(4,5), 前臂/手(6,7,21,22)
            # 注意：为了保持连通性，包含父节点
            'left_upper_limb': [4, 5, 6, 7, 21, 22],      
            
            # 右上肢 (合并 Arm + Forearm)
            'right_upper_limb': [8, 9, 10, 11, 23, 24],   
            
            # 左下肢 (合并 Leg + Foot)
            # 包含: 髋(0), 大腿(12,13), 小腿/脚(14,15)
            'left_lower_limb': [0, 12, 13, 14, 15],       
            
            # 右下肢 (合并 Leg + Foot)
            'right_lower_limb': [0, 16, 17, 18, 19]       
        }
        
        self.num_joints = 25
        self.adjacency_matrix = self._build_adjacency_matrix()
        
    def _build_adjacency_matrix(self):
        adj = torch.zeros(self.num_joints, self.num_joints)
        for i, j in self.edges:
            if 0 <= i < self.num_joints and 0 <= j < self.num_joints:
                adj[i, j] = 1
                adj[j, i] = 1
        adj += torch.eye(self.num_joints)
        degree = adj.sum(dim=1, keepdim=True)
        degree[degree == 0] = 1
        adj = adj / degree
        return adj

class STGCNBlock(nn.Module):
    """时空图卷积块"""
    def __init__(self, in_channels, out_channels, kernel_size=9, stride=1, dropout=0.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        
        # 空间图卷积
        self.gcn = nn.Conv2d(in_channels, out_channels * 3, kernel_size=1)
        
        # 时间卷积 (TCN)
        padding = (kernel_size - 1) // 2
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (kernel_size, 1), (stride, 1), (padding, 0)),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True)
        )
        
        # 残差连接
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.residual = nn.Identity()
            
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x, adj):
        res = self.residual(x)
        
        # GCN
        N, C, T, V = x.size()
        x = self.gcn(x)
        x = x.view(N, 3, -1, T, V).mean(dim=1) # 简化版GCN实现
        x = torch.einsum('nctv,vw->nctw', x, adj.to(x.device))
        
        # TCN
        x = self.tcn(x)
        
        return self.relu(x + res)

class GroupEncoder(nn.Module):
    """针对特定语义组的编码器"""
    def __init__(self, group_name, group_joints, in_channels=64, hidden_dim=128, output_dim=64):
        super().__init__()
        self.group_name = group_name
        self.group_joints = group_joints
        
        # 构建子图邻接矩阵
        self.register_buffer('sub_adj', self._build_sub_graph())
        
        # ST-GCN 层
        self.st_gcn_layers = nn.Sequential(
            STGCNBlock(in_channels, hidden_dim),
            STGCNBlock(hidden_dim, hidden_dim),
            STGCNBlock(hidden_dim, output_dim)
        )
        
        # 全局池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
    def _build_sub_graph(self):
        skeleton_graph = SkeletonGraph6P()
        full_adj = skeleton_graph.adjacency_matrix
        sub_adj = full_adj[self.group_joints][:, self.group_joints].clone()
        
        # 确保连通性
        num_joints = len(self.group_joints)
        if num_joints > 1:
            sub_adj += torch.eye(num_joints)
            # 简单修复孤立点：连接到第一个节点
            degree = sub_adj.sum(dim=1)
            isolated = (degree == 1).nonzero(as_tuple=True)[0]
            for node in isolated:
                if node != 0:
                    sub_adj[0, node] = 1
                    sub_adj[node, 0] = 1
                    
        degree = sub_adj.sum(dim=1, keepdim=True)
        degree[degree == 0] = 1
        sub_adj = sub_adj / degree
        return sub_adj
        
    def forward(self, x):
        for layer in self.st_gcn_layers:
            x = layer(x, self.sub_adj)
        features = self.global_pool(x)
        return features.squeeze(-1).squeeze(-1)

class VectorQuantizer(nn.Module):
    """向量量化模块"""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.9):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        
        # 初始化尺度调整
        # 6p版本中，四肢的码本较大(128)，需要较小的初始化方差
        if num_embeddings >= 100:
            init_scale = 0.05
        else:
            init_scale = 0.02
        self.embedding.weight.data.uniform_(-init_scale, init_scale)
        
    def forward(self, inputs):
        distances = (torch.sum(inputs**2, dim=1, keepdim=True) 
                    + torch.sum(self.embedding.weight**2, dim=1)
                    - 2 * torch.matmul(inputs, self.embedding.weight.t()))
        
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        quantized = torch.matmul(encodings, self.embedding.weight)

        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        q_latent_loss = F.mse_loss(quantized, inputs.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        quantized = inputs + (quantized - inputs).detach()
        indices = encoding_indices.squeeze(1)
        
        return quantized, loss, indices

class IndependentSemanticCodebooks6P(nn.Module):
    """6组独立语义码本"""
    def __init__(self, group_configs):
        super().__init__()
        self.group_codebooks = nn.ModuleDict()
        self.tokens_per_group = 0 # 仅用于记录，实际每个组可能不同
        
        for name, config in group_configs.items():
            self.group_codebooks[name] = VectorQuantizer(
                num_embeddings=config['num_embeddings'],
                embedding_dim=config['embedding_dim']
            )
            
    def forward(self, group_features):
        results = {}
        total_vq_loss = 0
        
        for name, features in group_features.items():
            if name in self.group_codebooks:
                quantized, loss, indices = self.group_codebooks[name](features)
                results[name] = {
                    'quantized': quantized,
                    'loss': loss,
                    'indices': indices
                }
                total_vq_loss += loss
                
        return results, total_vq_loss

@MODELS.register_module()
class GCNSkeletonTokenizer_6p(nn.Module):
    """
    6部分组 GCN 骨架 Tokenizer
    结构：Input -> ST-GCN Group Encoders -> 6 Codebooks -> Fusion -> Reconstruction
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.skeleton_graph = SkeletonGraph6P()
        
        # 1. 输入嵌入
        self.input_embedding = nn.Linear(3, 64)
        
        # 2. 分组编码器
        self.group_processors = nn.ModuleDict()
        for group_name, joints in self.skeleton_graph.semantic_groups.items():
            self.group_processors[group_name] = GroupEncoder(
                group_name, joints, in_channels=64, hidden_dim=128, output_dim=64
            )
            
        # 3. 语义码本配置 (6组)
        # Head/Spine: 32 tokens
        # Limbs: 128 tokens (合并了Arm+Forearm, Leg+Foot，容量翻倍)
        # Total: 32*2 + 128*4 = 64 + 512 = 576 tokens (与10p版本一致)
        self.codebook_configs = {
            'head_neck': {'num_embeddings': 32, 'embedding_dim': 64},
            'spine': {'num_embeddings': 32, 'embedding_dim': 64},
            'left_upper_limb': {'num_embeddings': 128, 'embedding_dim': 64},
            'right_upper_limb': {'num_embeddings': 128, 'embedding_dim': 64},
            'left_lower_limb': {'num_embeddings': 128, 'embedding_dim': 64},
            'right_lower_limb': {'num_embeddings': 128, 'embedding_dim': 64}
        }
        self.semantic_codebooks = IndependentSemanticCodebooks6P(self.codebook_configs)
        
        # 4. 全局融合与重构
        total_group_dim = 6 * 64
        self.global_fusion = nn.Sequential(
            nn.Linear(total_group_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU()
        )
        
        self.token_dim = 512
        
        # 5. 重构头
        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.token_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 25 * 3)
        )
        
        self.residual_gate = nn.Parameter(torch.tensor(-5.0))
        self.residual_reg_weight = config.get('residual_reg_weight', 0.1)
        
    def forward(self, inp=None, return_recon=True, skeleton_data=None, **kwargs):
        if inp is not None:
            skeleton_data = inp
            
        if skeleton_data.dim() == 3:
            skeleton_data = skeleton_data.unsqueeze(1)
            
        batch_size, temporal_length, num_joints, coord_dim = skeleton_data.shape
        
        # Embedding
        x = skeleton_data.reshape(batch_size * temporal_length, num_joints, coord_dim)
        x = self.input_embedding(x)
        x = x.reshape(batch_size, temporal_length, num_joints, -1)
        x = x.permute(0, 3, 1, 2) # (B, C, T, V)
        
        # Group Encoding
        group_features_dict = {}
        for group_name, joints in self.skeleton_graph.semantic_groups.items():
            group_x = x[:, :, :, joints]
            group_feat = self.group_processors[group_name](group_x)
            group_features_dict[group_name] = group_feat
            
        # Quantization
        group_results, total_vq_loss = self.semantic_codebooks(group_features_dict)
        
        # Fusion
        group_quantized_features = []
        # 确保按照固定顺序拼接
        group_order = ['head_neck', 'spine', 'left_upper_limb', 'right_upper_limb', 'left_lower_limb', 'right_lower_limb']
        
        token_indices_list = []
        
        for group_name in group_order:
            if group_name in group_results:
                group_quantized_features.append(group_results[group_name]['quantized'])
                token_indices_list.append(group_results[group_name]['indices'].unsqueeze(1))
                
        combined_features = torch.cat(group_quantized_features, dim=1)
        global_features = self.global_fusion(combined_features)
        
        # Collect tokens
        token_sequence = torch.cat(token_indices_list, dim=1) # (B, 6)
        
        if return_recon:
            base_recon_flat = self.reconstruction_head(global_features)
            if temporal_length > 1:
                base_recon_flat = base_recon_flat.unsqueeze(1).repeat(1, temporal_length, 1)
            else:
                base_recon_flat = base_recon_flat.unsqueeze(1)
                
            residual_scale = torch.sigmoid(self.residual_gate)
            reconstructed = base_recon_flat.reshape(batch_size, temporal_length, 25, 3)
            
            # Residual connection (optional, usually small)
            reconstructed = reconstructed * (1 - residual_scale) + skeleton_data * residual_scale
            
            return {
                'reconstructed': reconstructed,
                'original': skeleton_data,
                'vq_loss': total_vq_loss,
                'token_sequence': token_sequence,
                'residual_scale': residual_scale
            }
        else:
            return {'token_sequence': token_sequence, 'vq_loss': total_vq_loss}

    def get_loss(self, ret, gt, compute_metrics=False):
        forward_output = ret
        vq_loss = forward_output['vq_loss']
        
        if 'reconstructed' in forward_output:
            reconstructed = forward_output['reconstructed']
            original = forward_output['original']
            
            # 6p版本权重策略：
            # 腿部(Lower Limb)包含更多关节和大幅度动作，给予较高权重
            # 手臂(Upper Limb)包含手部细节，也给予较高权重
            joint_weights = torch.ones(25, device=reconstructed.device)
            
            # Lower Limbs (12-19) -> 3.0
            leg_joints = [12, 13, 14, 15, 16, 17, 18, 19]
            joint_weights[leg_joints] = 3.0
            
            # Upper Limbs (4-11, 21-24) -> 2.5
            arm_joints = [4, 5, 6, 7, 21, 22, 8, 9, 10, 11, 23, 24]
            joint_weights[arm_joints] = 2.5
            
            diff_squared = (reconstructed - original) ** 2
            if diff_squared.dim() == 4:
                weighted_diff = diff_squared * joint_weights.view(1, 1, 25, 1)
            else:
                weighted_diff = diff_squared * joint_weights.view(1, 25, 1)
            recon_loss = weighted_diff.mean()
            
            residual_scale = forward_output.get('residual_scale')
            residual_reg = torch.tensor(0.0, device=reconstructed.device)
            if residual_scale is not None:
                residual_reg = self.residual_reg_weight * (residual_scale ** 2)

            total_loss = recon_loss + residual_reg
            return total_loss, vq_loss
        return torch.tensor(0.0, device=vq_loss.device), vq_loss

    def encode(self, skeleton_data):
        with torch.no_grad():
            output = self.forward(skeleton_data, return_recon=False)
            return output['token_sequence']

    def decode(self, token_sequence):
        # 简单的解码逻辑，用于可视化
        with torch.no_grad():
            batch_size = token_sequence.size(0)
            group_order = ['head_neck', 'spine', 'left_upper_limb', 'right_upper_limb', 'left_lower_limb', 'right_lower_limb']
            
            group_features = []
            # 注意：这里假设token_sequence已经是 (B, 6) 且对应顺序
            # 且没有全局offset (每个组独立索引)
            
            for i, group_name in enumerate(group_order):
                if i < token_sequence.size(1):
                    indices = token_sequence[:, i]
                    if group_name in self.semantic_codebooks.group_codebooks:
                        quantized = self.semantic_codebooks.group_codebooks[group_name].embedding(indices)
                        group_features.append(quantized)
                        
            if group_features:
                combined = torch.cat(group_features, dim=1)
                global_feat = self.global_fusion(combined)
                base = self.reconstruction_head(global_feat)
                return base.reshape(batch_size, 25, 3)
            return torch.zeros(batch_size, 25, 3)
