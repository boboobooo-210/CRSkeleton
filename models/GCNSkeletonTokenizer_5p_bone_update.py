"""
时空图卷积骨架Tokenizer - 5-Part Joint Quantization Version
基于 GCNSkeletonTokenizer_10p_bone_update 修改
主要改进：将上臂/前臂，大腿/小腿合并为整体进行联合量化，解决关节断裂和不自然角度问题
输入特征维度：20 (Bone=3 + Angle=1 + Gravity=1 + BodyAnchors=12 + AnatomicalPlanes=3)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# 导入模型注册器
try:
    from .build import MODELS
except ImportError:
    # 如果作为独立脚本运行，创建一个简单的注册器
    class SimpleRegistry:
        def register_module(self):
            def decorator(cls):
                return cls
            return decorator
    MODELS = SimpleRegistry()

class SkeletonGraph:
    """NTU RGB+D 25关节点的骨架图结构定义 (5部位版)"""
    
    def __init__(self):
        # NTU RGB+D 25关节点连接关系
        self.skeleton_edges = [
            (3, 2), (2, 20), (20, 1), (1, 0),  # Head/Spine
            (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21), # Left Arm
            (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23), # Right Arm
            (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
            (0, 16), (16, 17), (17, 18), (18, 19)  # Right Leg
        ]
        
        # 转换为0-based索引
        self.edges = [(i-1, j-1) for i, j in self.skeleton_edges]
        
        # 定义父节点列表 (用于计算骨骼向量)
        self.parents = [
            0,  # 0: SpineBase (Root)
            0,  # 1: SpineMid -> 0
            20, # 2: Neck -> 20
            2,  # 3: Head -> 2
            20, # 4: ShoulderLeft -> 20
            4,  # 5: ElbowLeft -> 4
            5,  # 6: WristLeft -> 5
            6,  # 7: HandLeft -> 6
            20, # 8: ShoulderRight -> 20
            8,  # 9: ElbowRight -> 8
            9,  # 10: WristRight -> 9
            10, # 11: HandRight -> 10
            0,  # 12: HipLeft -> 0
            12, # 13: KneeLeft -> 12
            13, # 14: AnkleLeft -> 13
            14, # 15: FootLeft -> 14
            0,  # 16: HipRight -> 0
            16, # 17: KneeRight -> 16
            17, # 18: AnkleRight -> 17
            18, # 19: FootRight -> 18
            1,  # 20: SpineShoulder -> 1
            7,  # 21: HandTipLeft -> 7
            6,  # 22: ThumbLeft -> 6
            11, # 23: HandTipRight -> 11
            10  # 24: ThumbRight -> 10
        ]
        
        # 5-Part 粗粒度语义分组 (Joint Quantization)
        # 将原有的小分组进行合并，保留关节点作为上下文锚点
        self.semantic_groups = {
            'torso': [0, 1, 2, 3, 20],               # SpineBase~Head
            'left_limb': [20, 4, 5, 6, 7, 21, 22],   # Left Shoulder -> HandTips
            'right_limb': [20, 8, 9, 10, 11, 23, 24], # Right Shoulder -> HandTips
            'left_leg': [0, 1, 12, 13, 14, 15],      # Hip -> Foot (Include SpineBase/Mid for context)
            'right_leg': [0, 1, 16, 17, 18, 19]      # Hip -> Foot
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

class ST_GCN_Layer(nn.Module):
    """时空图卷积层"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.1):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.spatial_gcn = nn.Conv2d(in_channels, out_channels * kernel_size, 1)
        padding = (kernel_size - 1) // 2
        self.temporal_conv = nn.Conv2d(out_channels, out_channels, (kernel_size, 1), (stride, 1), (padding, 0))
        if in_channels != out_channels or stride != 1:
            self.residual = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, (stride, 1)), nn.BatchNorm2d(out_channels))
        else:
            self.residual = nn.Identity()
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj_matrix):
        residual = self.residual(x)
        B, C, T, V = x.size()
        x_reshaped = x.permute(0, 2, 3, 1).contiguous().view(B*T, V, C)
        x_gcn = torch.matmul(adj_matrix.to(x.device), x_reshaped)
        x_gcn = x_gcn.view(B, T, V, C).permute(0, 3, 1, 2)
        x = self.spatial_gcn(x_gcn)
        out_channels = x.size(1) // self.kernel_size
        x = x.view(B, self.kernel_size, out_channels, T, V).sum(dim=1)
        x = self.temporal_conv(x)
        x = self.bn(x + residual)
        x = self.relu(x)
        x = self.dropout(x)
        return x

class SemanticGroupProcessor(nn.Module):
    """语义分组处理器 - Enhanced with Max+Avg Pooling"""
    def __init__(self, group_joints, in_channels, out_channels):
        super().__init__()
        self.group_joints = group_joints
        self.num_joints = len(group_joints)
        self.register_buffer('sub_adj', self._build_sub_adjacency())
        self.st_gcn_layers = nn.ModuleList([
            ST_GCN_Layer(in_channels, 64), 
            ST_GCN_Layer(64, 128), 
            ST_GCN_Layer(128, out_channels) # out_channels e.g. 128
        ])
        # 移除单一的 AvgPool，改为融合层
        # Avg(128) + Max(128) -> 256 -> Linear -> out_channels(128)
        self.feature_fusion = nn.Sequential(
            nn.Linear(out_channels * 2, out_channels),
            nn.LayerNorm(out_channels),
            nn.ReLU(inplace=True)
        )
        
    def _build_sub_adjacency(self):
        skeleton_graph = SkeletonGraph()
        full_adj = skeleton_graph.adjacency_matrix
        sub_adj = full_adj[self.group_joints][:, self.group_joints].clone()
        num_joints = len(self.group_joints)
        # 为子图添加更强的连通性保证
        if num_joints > 1:
            sub_adj += torch.eye(num_joints)
            degree = sub_adj.sum(dim=1)
            isolated_nodes = (degree == 1).nonzero(as_tuple=True)[0]
            for node in isolated_nodes:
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
        
        # Dual Pooling Strategy
        # x: (B, C, T, V)
        # Global Average Pooling: Capture separate semantic info
        x_avg = F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1) # (B, C)
        # Global Max Pooling: Capture salient features (e.g. sharp joint angles)
        x_max = F.adaptive_max_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1) # (B, C)
        
        # Concat and Fuse
        features = torch.cat([x_avg, x_max], dim=1) # (B, 2C)
        features = self.feature_fusion(features)    # (B, C)
        
        return features

class VectorQuantizer(nn.Module):
    """EMA Vector Quantizer"""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25, decay=0.99, epsilon=1e-5):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        self.register_buffer('embedding', torch.zeros(num_embeddings, embedding_dim))
        self.register_buffer('ema_cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('ema_w', torch.zeros(num_embeddings, embedding_dim))
        
        # 5-Part模型涵盖空间更大，增加初始化范围
        init_scale = 0.05 
        self.embedding.data.uniform_(-init_scale, init_scale)
        self.ema_w.data.copy_(self.embedding)
        self.ema_cluster_size.data.fill_(1.0)

    def forward(self, inputs):
        inputs = F.normalize(inputs, p=2, dim=1)
        norm_embedding = F.normalize(self.embedding, p=2, dim=1)
        input_shape = inputs.shape
        flat_input = inputs.view(-1, self.embedding_dim)
        distances = (torch.sum(flat_input**2, dim=1, keepdim=True) + 
                    torch.sum(norm_embedding**2, dim=1) - 
                    2 * torch.matmul(flat_input, norm_embedding.t()))
        
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=inputs.device)
        encodings.scatter_(1, encoding_indices, 1)

        if self.training:
            with torch.no_grad():
                current_cluster_size = torch.sum(encodings, dim=0)
                current_w = torch.matmul(encodings.t(), flat_input)
                self.ema_cluster_size.mul_(self.decay).add_(current_cluster_size, alpha=1 - self.decay)
                self.ema_w.mul_(self.decay).add_(current_w, alpha=1 - self.decay)
                n = torch.sum(self.ema_cluster_size)
                self.ema_cluster_size = ((self.ema_cluster_size + self.epsilon) / (n + self.num_embeddings * self.epsilon) * n)
                self.embedding.copy_(self.ema_w / self.ema_cluster_size.unsqueeze(1))

        norm_embedding_final = F.normalize(self.embedding, p=2, dim=1)
        quantized = torch.matmul(encodings, norm_embedding_final).view(input_shape)
        e_latent_loss = F.mse_loss(quantized.detach(), inputs)
        loss = self.commitment_cost * e_latent_loss
        quantized = inputs + (quantized - inputs).detach()
        indices = encoding_indices.squeeze(1)
        if indices.dim() == 0: indices = indices.unsqueeze(0)
        return quantized, loss, indices

    def restart_dead_codes(self, inputs, threshold=0.1):
        if not self.training: return
        with torch.no_grad():
            dead_codes = torch.nonzero(self.ema_cluster_size < threshold).squeeze(1)
            if dead_codes.numel() > 0:
                norm_inputs = F.normalize(inputs, p=2, dim=1)
                rand_indices = torch.randperm(norm_inputs.size(0), device=inputs.device)[:dead_codes.numel()]
                if rand_indices.size(0) < dead_codes.numel():
                    rand_indices = rand_indices.repeat(int(dead_codes.numel() / rand_indices.size(0)) + 1)[:dead_codes.numel()]
                sampled_inputs = norm_inputs[rand_indices]
                self.embedding[dead_codes] = sampled_inputs
                self.ema_cluster_size[dead_codes] = 1.0 
                self.ema_w[dead_codes] = sampled_inputs * self.ema_cluster_size[dead_codes].unsqueeze(1)

class IndependentSemanticCodebooks(nn.Module):
    def __init__(self, semantic_groups, tokens_per_group=256, token_dim=64, tokens_config=None):
        super().__init__()
        self.semantic_groups = semantic_groups
        self.token_dim = token_dim
        if tokens_config is None:
            self.tokens_config = {
                'torso': 256, 
                'left_limb': 512, 'right_limb': 512, 
                'left_leg': 512, 'right_leg': 512
            }
        else:
            self.tokens_config = tokens_config
        self.tokens_per_group = tokens_per_group
        self.base_commitment_costs = {k: 0.1 for k in semantic_groups.keys()}
        self.current_epoch = 0
        self.group_codebooks = nn.ModuleDict()
        for group_name in semantic_groups.keys():
            num_tokens = self.tokens_config.get(group_name, tokens_per_group)
            self.group_codebooks[group_name] = VectorQuantizer(num_tokens, token_dim, decay=0.99)

    def forward(self, group_features_dict):
        results = {}
        total_loss = 0.0
        for group_name, features in group_features_dict.items():
            if group_name in self.group_codebooks:
                if self.training and self.current_epoch < 50:
                    self.group_codebooks[group_name].restart_dead_codes(features, threshold=0.1)
                quantized, loss, indices = self.group_codebooks[group_name](features)
                results[group_name] = {'quantized': quantized, 'loss': loss, 'indices': indices}
                total_loss += loss
        return results, total_loss

    def update_epoch(self, epoch):
        self.current_epoch = epoch
        scale = 0.5 if epoch < 20 else (0.7 if epoch < 50 else (1.0 if epoch < 80 else 1.2))
        for group_name, codebook in self.group_codebooks.items():
            base_cost = self.base_commitment_costs.get(group_name, 0.7)
            codebook.commitment_cost = base_cost * scale
    
    def get_token_sequence(self, group_results):
        batch_size = None
        token_sequence = []
        device = None
        # 5-Part 顺序
        group_order = ['torso', 'left_limb', 'right_limb', 'left_leg', 'right_leg']
        
        for group_name in group_order:
            if group_name in group_results:
                indices = group_results[group_name]['indices']
                if not isinstance(indices, torch.Tensor): indices = torch.tensor(indices)
                if indices.dim() == 0: indices = indices.unsqueeze(0)
                if batch_size is None:
                    batch_size = indices.size(0)
                    device = indices.device
                break
        if batch_size is None: return torch.empty(0, len(group_order))
        for group_name in group_order:
            if group_name in group_results:
                indices = group_results[group_name]['indices']
                if not isinstance(indices, torch.Tensor): indices = torch.tensor(indices, device=device)
                if indices.dim() == 0: indices = indices.unsqueeze(0)
                if indices.size(0) != batch_size:
                    indices = indices.expand(batch_size) if indices.size(0)==1 else torch.full((batch_size,), indices[0].item(), device=device)
                group_offset = 0
                for prev_group in group_order[:group_order.index(group_name)]:
                    group_offset += self.tokens_config.get(prev_group, self.tokens_per_group)
                token_sequence.append(indices + group_offset)
            else:
                token_sequence.append(torch.full((batch_size,), -1, device=device))
        return torch.stack(token_sequence, dim=1)

class SkeletonFeatureExtractor(nn.Module):
    """
    骨架特征提取器 (增强版)
    """
    def __init__(self, parents=None):
        super().__init__()
        self.angle_triplets = [
            (4, 5, 6), (8, 9, 10), (12, 13, 14), (16, 17, 18), (0, 1, 20),
            (20, 4, 5), (20, 8, 9), (0, 12, 13), (0, 16, 17)
        ]
        self.gravity_pairs = [
            (0, 1), (1, 20), (12, 13), (13, 14), (16, 17), (17, 18),
            (4, 5), (5, 6), (8, 9), (9, 10)
        ]
        if parents is None:
             self.register_buffer('parents', torch.tensor([
                0, 0, 20, 2, 20, 4, 5, 6, 20, 8, 9, 10, 0, 12, 13, 14, 0, 16, 17, 18, 1, 7, 6, 11, 10
            ], dtype=torch.long))
        else:
             self.register_buffer('parents', torch.tensor(parents, dtype=torch.long))

    def compute_bone_vectors(self, x):
        parents_indices = self.parents.to(x.device)
        x_parents = x.index_select(dim=-2, index=parents_indices)
        bone_vectors = x - x_parents
        root_mask = torch.zeros_like(bone_vectors)
        root_mask[..., 0, :] = 1.0
        bone_vectors = bone_vectors + x * root_mask
        return bone_vectors

    def compute_internal_angles(self, x):
        angles = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        for a, b, c in self.angle_triplets:
            vec_ba = x[..., a, :] - x[..., b, :]
            vec_bc = x[..., c, :] - x[..., b, :]
            norm_ba = torch.norm(vec_ba, dim=-1, keepdim=True) + 1e-6
            norm_bc = torch.norm(vec_bc, dim=-1, keepdim=True) + 1e-6
            cosine = torch.sum(vec_ba * vec_bc, dim=-1, keepdim=True) / (norm_ba * norm_bc)
            angles[..., b, 0] = cosine.squeeze(-1)
        return angles

    def compute_gravity_alignment(self, x):
        alignment = torch.zeros(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)
        for start, end in self.gravity_pairs:
            vec_bone = x[..., end, :] - x[..., start, :]
            norm_bone = torch.norm(vec_bone, dim=-1, keepdim=True) + 1e-6
            cosine_gravity = vec_bone[..., 1:2] / norm_bone
            alignment[..., start, 0] = cosine_gravity.squeeze(-1)
            if end in [14, 18, 6, 10]:
                alignment[..., end, 0] = cosine_gravity.squeeze(-1)
        return alignment

    def compute_body_centric_context(self, x):
        # 1. 提取锚点坐标
        pos_root = x[..., 0:1, :]      # (..., 1, 3)
        pos_neck = x[..., 20:21, :]    # (..., 1, 3)
        pos_hip_l = x[..., 12:13, :]   # (..., 1, 3)
        pos_hip_r = x[..., 16:17, :]   # (..., 1, 3)

        # 2. 构建人体局部参考系 (Body Frame)
        vec_y = pos_neck - pos_root
        vec_y = F.normalize(vec_y, dim=-1) # (..., 1, 3)
        vec_x_raw = pos_hip_r - pos_hip_l
        vec_z = torch.cross(vec_x_raw, vec_y, dim=-1)
        vec_z = F.normalize(vec_z, dim=-1)
        vec_x = torch.cross(vec_y, vec_z, dim=-1)
        vec_x = F.normalize(vec_x, dim=-1)
        
        # 3. 计算相对于锚点的投影坐标
        anchors = [pos_root, pos_neck, pos_hip_l, pos_hip_r] 
        features = []
        
        torso_len = torch.norm(pos_neck - pos_root, dim=-1, keepdim=True)
        torso_len = torch.clamp(torso_len, min=0.1) 
        
        for anchor in anchors:
            rel_vec = x - anchor 
            proj_x = torch.sum(rel_vec * vec_x, dim=-1, keepdim=True)
            proj_y = torch.sum(rel_vec * vec_y, dim=-1, keepdim=True)
            proj_z = torch.sum(rel_vec * vec_z, dim=-1, keepdim=True)
            context_vec = torch.cat([proj_x, proj_y, proj_z], dim=-1)
            features.append(context_vec / torso_len)
            
        return torch.cat(features, dim=-1) # (..., 25, 12)

    def compute_anatomical_plane_features(self, x):
        # 1. 提取锚点坐标
        pos_root = x[..., 0:1, :]      # (..., 1, 3)
        pos_neck = x[..., 20:21, :]    # (..., 1, 3)
        pos_hip_l = x[..., 12:13, :]   # (..., 1, 3)
        pos_hip_r = x[..., 16:17, :]   # (..., 1, 3)

        # 2. 构建人体局部参考系 (Body Frame)
        vec_y = pos_neck - pos_root
        vec_y = F.normalize(vec_y, dim=-1) 
        vec_x_raw = pos_hip_r - pos_hip_l 
        vec_z = torch.cross(vec_x_raw, vec_y, dim=-1) 
        vec_z = F.normalize(vec_z, dim=-1)
        vec_x = torch.cross(vec_y, vec_z, dim=-1) 
        vec_x = F.normalize(vec_x, dim=-1)

        parents_indices = self.parents.to(x.device)
        x_parents = x.index_select(dim=-2, index=parents_indices)
        bone_vectors = x - x_parents
        bone_dirs = F.normalize(bone_vectors, dim=-1) 
        
        cos_sagittal = torch.sum(bone_dirs * vec_x, dim=-1, keepdim=True)
        cos_transverse = torch.sum(bone_dirs * vec_y, dim=-1, keepdim=True)
        cos_coronal = torch.sum(bone_dirs * vec_z, dim=-1, keepdim=True)
        
        return torch.cat([cos_sagittal, cos_transverse, cos_coronal], dim=-1)

    def forward(self, x):
        bones = self.compute_bone_vectors(x)         
        internal = self.compute_internal_angles(x)   
        gravity = self.compute_gravity_alignment(x)  
        context = self.compute_body_centric_context(x) 
        planes = self.compute_anatomical_plane_features(x)
        return torch.cat([bones, internal, gravity, context, planes], dim=-1)

class SkeletonLossCalculator(nn.Module):
    """Loss Calculator"""
    def __init__(self, feature_extractor=None):
        super().__init__()
        self.feature_extractor = feature_extractor if feature_extractor else SkeletonFeatureExtractor()
        self.bone_pairs = [
            (0, 1), (1, 20), (20, 2), (2, 3), (20, 4), (4, 5), (5, 6), (6, 7),
            (20, 8), (8, 9), (9, 10), (10, 11), (0, 12), (12, 13), (13, 14), (14, 15),
            (0, 16), (16, 17), (17, 18), (18, 19)
        ]
        self.register_buffer('joint_weights', self._build_joint_weights())

    def _build_joint_weights(self):
        weights = torch.ones(25)
        weights[[12, 13, 14, 15, 16, 17, 18, 19]] = 3.0
        weights[[4, 5, 6, 7, 21, 22, 8, 9, 10, 11, 23, 24]] = 2.0
        return weights

    def compute_reconstruction_loss(self, pred, gt):
        diff_squared = (pred - gt) ** 2
        weights = self.joint_weights.view(1, 1, 25, 1) if diff_squared.dim() == 4 else self.joint_weights.view(1, 25, 1)
        return (diff_squared * weights).mean()

    def compute_angle_loss(self, pred, gt):
        pred_angles = self.feature_extractor.compute_internal_angles(pred)
        gt_angles = self.feature_extractor.compute_internal_angles(gt)
        if pred_angles.dim() != gt_angles.dim():
             if pred_angles.dim() == 4 and gt_angles.dim() == 3: 
                 gt_angles = gt_angles.unsqueeze(1).expand_as(pred_angles)
        return F.mse_loss(pred_angles, gt_angles)
        
    def compute_context_loss(self, pred, gt):
        pred_ctx = self.feature_extractor.compute_body_centric_context(pred)
        gt_ctx = self.feature_extractor.compute_body_centric_context(gt)
        if pred_ctx.dim() != gt_ctx.dim():
             if pred_ctx.dim() == 4 and gt_ctx.dim() == 3: 
                 gt_ctx = gt_ctx.unsqueeze(1).expand_as(pred_ctx)
        return F.mse_loss(pred_ctx, gt_ctx)

    def compute_plane_loss(self, pred, gt):
        pred_planes = self.feature_extractor.compute_anatomical_plane_features(pred)
        gt_planes = self.feature_extractor.compute_anatomical_plane_features(gt)
        if pred_planes.dim() != gt_planes.dim():
             if pred_planes.dim() == 4 and gt_planes.dim() == 3: 
                 gt_planes = gt_planes.unsqueeze(1).expand_as(pred_planes)
        return F.mse_loss(pred_planes, gt_planes)

    def compute_direction_loss(self, pred, gt):
        loss = 0.0
        for start, end in self.bone_pairs:
            pred_vec = pred[..., end, :] - pred[..., start, :]
            gt_vec = gt[..., end, :] - gt[..., start, :]
            cosine = torch.sum(F.normalize(pred_vec, p=2) * F.normalize(gt_vec, p=2), dim=-1)
            loss += (1.0 - cosine).mean()
        return loss / len(self.bone_pairs)

    def compute_bone_length_loss(self, pred, gt):
        """
        Compute Bone Length Consistency Loss.
        Constraint: The length of each bone in Prediction should match the length of the SAME bone in Ground Truth.
        (Dynamic per-sample constraint, NOT a static dataset-average constraint)
        """
        loss = 0.0
        for start, end in self.bone_pairs:
            # 1. Calc Vectors
            pred_vec = pred[..., end, :] - pred[..., start, :]
            gt_vec = gt[..., end, :] - gt[..., start, :]
            
            # 2. Calc Lengths (Norm)
            pred_len = torch.norm(pred_vec, p=2, dim=-1) # (B, T)
            gt_len = torch.norm(gt_vec, p=2, dim=-1)     # (B, T)
            
            # 3. MSE Loss on length scalar
            # This forces pred bone to be exactly as long as gt bone
            loss += F.mse_loss(pred_len, gt_len)
            
        return loss / len(self.bone_pairs) # Average over all bones

@MODELS.register_module()
class GCNSkeletonTokenizer_5p_bone_update(nn.Module):
    """
    5-Part Version of GCNSkeletonTokenizer (Joint Quantization)
    """
    
    def __init__(self, config=None, **kwargs):
        super().__init__()
        
        if config:
            config_dict = config.__dict__ if hasattr(config, '__dict__') else config
        else:
            config_dict = {}
        params = {**config_dict, **kwargs}
        
        self.num_tokens = params.get('num_tokens', 1024)
        self.token_dim = params.get('token_dim', 128)
        self.temporal_length = params.get('temporal_length', 1)
        tokens_per_group = params.get('tokens_per_group', 256)
        group_token_dim = params.get('group_token_dim', 128)
        tokens_config = params.get('tokens_config', None)
        self.skeleton_graph = SkeletonGraph()
        
        self.feature_extractor = SkeletonFeatureExtractor(parents=self.skeleton_graph.parents)
        
        # 输入维度: 20 
        self.input_embedding = nn.Linear(20, 64)
        
        self.group_processors = nn.ModuleDict()
        for group_name, joints in self.skeleton_graph.semantic_groups.items():
            self.group_processors[group_name] = SemanticGroupProcessor(joints, 64, group_token_dim)

        self.semantic_codebooks = IndependentSemanticCodebooks(
            semantic_groups=self.skeleton_graph.semantic_groups,
            tokens_per_group=tokens_per_group,
            token_dim=group_token_dim,
            tokens_config=tokens_config
        )

        total_group_dim = len(self.skeleton_graph.semantic_groups) * group_token_dim
        self.global_fusion = nn.Sequential(
            nn.Linear(total_group_dim, self.token_dim),
            nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(self.token_dim, self.token_dim)
        )
        
        self.reconstruction_head = nn.Sequential(
            nn.Linear(self.token_dim, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(256, 25 * 3)
        )
        
        self.residual_gate = nn.Parameter(torch.tensor(-5.0))
        self.residual_reg_weight = params.get('residual_reg_weight', 0.1)
        self.loss_calculator = SkeletonLossCalculator(feature_extractor=self.feature_extractor)
        
    def forward(self, inp=None, temperature=1.0, hard=False, return_recon=True, skeleton_data=None, eval=False, **kwargs):
        if inp is not None: skeleton_data = inp
        elif skeleton_data is None: raise ValueError("Input needed")

        if skeleton_data.dim() == 3: skeleton_data = skeleton_data.unsqueeze(1)
        batch_size, temporal_length, num_joints, _ = skeleton_data.shape

        # 1. Feature Extraction
        x_flat = skeleton_data.reshape(batch_size * temporal_length, num_joints, 3)
        features = self.feature_extractor(x_flat) # (B*T, 25, 20)
        
        # 2. Input Embedding
        x = self.input_embedding(features) # (B*T, 25, 64)
        x = x.reshape(batch_size, temporal_length, num_joints, -1)
        x = x.permute(0, 3, 1, 2)  # (B, 64, T, 25)
        
        # 3. Encoding
        group_features_dict = {}
        for group_name, joints in self.skeleton_graph.semantic_groups.items():
            group_x = x[:, :, :, joints]
            group_features_dict[group_name] = self.group_processors[group_name](group_x)

        group_results, total_vq_loss = self.semantic_codebooks(group_features_dict)
        
        group_quantized_features = []
        for group_name in self.skeleton_graph.semantic_groups.keys():
            if group_name in group_results:
                group_quantized_features.append(group_results[group_name]['quantized'])

        combined_features = torch.cat(group_quantized_features, dim=1)
        global_features = self.global_fusion(combined_features)

        # 4. Decoding
        if return_recon:
            input_flat = skeleton_data.reshape(batch_size, temporal_length, -1)
            base_recon_flat = self.reconstruction_head(global_features)
            if temporal_length > 1:
                base_recon_flat = base_recon_flat.unsqueeze(1).repeat(1, temporal_length, 1)
            else:
                base_recon_flat = base_recon_flat.unsqueeze(1)

            residual_scale = torch.sigmoid(self.residual_gate)
            final_flat = base_recon_flat + residual_scale * (input_flat - base_recon_flat)
            
            final_reconstructed = final_flat.reshape(batch_size, temporal_length, 25, 3)
            base_reconstructed = base_recon_flat.reshape(batch_size, temporal_length, 25, 3)

            if temporal_length == 1:
                final_reconstructed = final_reconstructed.squeeze(1)
                base_reconstructed = base_reconstructed.squeeze(1)
                original = skeleton_data.squeeze(1)
            else:
                original = skeleton_data

            if eval or hard:
                return (final_reconstructed, final_reconstructed, None, None, None, None)

            token_sequence = self.semantic_codebooks.get_token_sequence(group_results)
            return {
                'quantized': global_features,
                'reconstructed': final_reconstructed,
                'vq_loss': total_vq_loss,
                'token_sequence': token_sequence,
                'group_results': group_results,
                'original': original,
                'base_reconstructed': base_reconstructed,
                'residual_scale': residual_scale
            }
        else:
            if eval or hard: return (skeleton_data, skeleton_data, None, None, None, None)
            token_sequence = self.semantic_codebooks.get_token_sequence(group_results)
            return {'quantized': global_features, 'vq_loss': total_vq_loss, 'token_sequence': token_sequence, 'group_results': group_results}
    
    def get_loss(self, forward_output, original_input, compute_metrics=False):
        reconstructed = forward_output['reconstructed']
        if original_input.dim() == 4 and reconstructed.dim() == 3:
             original = original_input.squeeze(1)
        else:
             original = original_input
             
        vq_loss = forward_output['vq_loss']
        recon_loss = self.loss_calculator.compute_reconstruction_loss(reconstructed, original)
        angle_loss = self.loss_calculator.compute_angle_loss(reconstructed, original)
        context_loss = self.loss_calculator.compute_context_loss(reconstructed, original)
        plane_loss = self.loss_calculator.compute_plane_loss(reconstructed, original)
        
        # New Losses: Direction & Bone Length
        direction_loss = self.loss_calculator.compute_direction_loss(reconstructed, original)
        bone_len_loss = self.loss_calculator.compute_bone_length_loss(reconstructed, original)
        
        residual_scale = forward_output.get('residual_scale')
        residual_reg = torch.tensor(0.0, device=reconstructed.device)
        if residual_scale is not None:
             # Use the attribute if it exists, otherwise default (e.g. 0.01)
             reg_weight = getattr(self, 'residual_reg_weight', 0.01)
             residual_reg = reg_weight * (residual_scale ** 2)

        # Total Loss with strong Bone Length constraint
        total_loss = (
            recon_loss * 1.0 + 
            angle_loss * 1.0 + 
            0.5 * context_loss + 
            0.5 * plane_loss + 
            residual_reg + 
            vq_loss + 
            direction_loss * 0.5 + 
            bone_len_loss * 2.0  # High weight to fix limb shrinkage
        )
        
        if compute_metrics:
            with torch.no_grad():
                skeleton_metrics = self.compute_skeleton_metrics(reconstructed, original)
                skeleton_metrics['loss_recon'] = recon_loss.item()
                skeleton_metrics['loss_angle'] = angle_loss.item()
                skeleton_metrics['loss_bone_len'] = bone_len_loss.item()
                skeleton_metrics['loss_dir'] = direction_loss.item()
            return total_loss, vq_loss, skeleton_metrics
        return total_loss, vq_loss

    def encode(self, skeleton_data):
        with torch.no_grad():
            output = self.forward(skeleton_data, return_recon=False)
            return output['token_sequence']

    def decode(self, token_sequence):
        with torch.no_grad():
            batch_size = token_sequence.size(0)
            group_order = ['torso', 'left_limb', 'right_limb', 'left_leg', 'right_leg']
            group_features = []
            for i, group_name in enumerate(group_order):
                if i < token_sequence.size(1):
                    group_offset = 0
                    for prev_group in group_order[:i]:
                        group_offset += self.semantic_codebooks.tokens_config.get(prev_group, self.semantic_codebooks.tokens_per_group)
                    original_indices = token_sequence[:, i] - group_offset
                    if group_name in self.semantic_codebooks.group_codebooks:
                        valid_mask = original_indices >= 0
                        codebook = self.semantic_codebooks.group_codebooks[group_name]
                        # Ensure we use normalized embeddings consistent with forward pass
                        vocab = F.normalize(codebook.embedding, p=2, dim=1)
                        
                        if valid_mask.all():
                            quantized_features = F.embedding(original_indices, vocab)
                        else:
                            quantized_features = torch.zeros(batch_size, self.semantic_codebooks.token_dim, device=token_sequence.device)
                            if valid_mask.any():
                                valid_indices = original_indices[valid_mask]
                                quantized_features[valid_mask] = F.embedding(valid_indices, vocab)
                        group_features.append(quantized_features)
            
            if group_features:
                combined_features = torch.cat(group_features, dim=1)
                global_features = self.global_fusion(combined_features)
                base = self.reconstruction_head(global_features)
                return base.reshape(batch_size, 25, 3)
            return torch.zeros(batch_size, 25, 3)

    def analyze_codebook_usage(self, skeleton_data, topk=10, device='cpu'):
        was_training = self.training
        self.eval()
        if isinstance(skeleton_data, np.ndarray): skeleton_data = torch.tensor(skeleton_data, dtype=torch.float32)
        if skeleton_data.dim() == 3: skeleton_data = skeleton_data.unsqueeze(1)
        skeleton_data = skeleton_data.to(device)
        with torch.no_grad():
            out = self.forward(skeleton_data, return_recon=True)
        group_results = out.get('group_results', {})
        usage = {}
        for gname, gres in group_results.items():
            indices = gres['indices'].cpu().numpy().ravel() if isinstance(gres['indices'], torch.Tensor) else np.array(gres['indices']).ravel()
            vals, counts = np.unique(indices, return_counts=True)
            order = np.argsort(-counts)
            usage[gname] = {'unique_tokens': int(len(vals)), 'topk_tokens': vals[order][:topk].tolist(), 'topk_counts': counts[order][:topk].tolist(), 'total': int(indices.size)}
        vq_loss_val = float(out.get('vq_loss').cpu().mean()) if isinstance(out.get('vq_loss'), torch.Tensor) else out.get('vq_loss')
        
        residual_norms = None
        base_recon = out.get('base_reconstructed')
        final_recon = out.get('reconstructed')
        if base_recon is not None and final_recon is not None:
            res = final_recon.detach().cpu().numpy() - base_recon.detach().cpu().numpy()
            norms = np.linalg.norm(res.reshape(res.shape[0], -1), axis=1)
            residual_norms = {'mean': float(np.mean(norms)), 'std': float(np.std(norms)), 'min': float(np.min(norms)), 'max': float(np.max(norms))}
            
        if was_training: self.train()
        return {'usage': usage, 'vq_loss_mean': vq_loss_val, 'residual_norms': residual_norms, 'residual_scale': float(out.get('residual_scale').cpu().item()) if isinstance(out.get('residual_scale'), torch.Tensor) else None}

    def compute_skeleton_metrics(self, pred, gt):
        metrics = {}
        mpjpe = torch.sqrt(((pred - gt) ** 2).sum(dim=-1)).mean()
        metrics['mpjpe'] = mpjpe.item() * 1000
        pred_aligned = self._procrustes_align(pred, gt)
        pa_mpjpe = torch.sqrt(((pred_aligned - gt) ** 2).sum(dim=-1)).mean()
        metrics['pa_mpjpe'] = pa_mpjpe.item() * 1000
        metrics['pck_01'] = self._compute_pck(pred, gt, threshold=0.1) * 100
        metrics.update(self._compute_mpjpe_by_part(pred, gt))
        return metrics

    @staticmethod
    def _procrustes_align(pred, gt):
        pred_centered = pred - pred.mean(dim=1, keepdim=True)
        gt_centered = gt - gt.mean(dim=1, keepdim=True)
        H = torch.bmm(pred_centered.transpose(1, 2), gt_centered)
        U, S, V = torch.svd(H)
        R = torch.bmm(V, U.transpose(1, 2))
        det = torch.det(R)
        sign = torch.sign(det).unsqueeze(-1).unsqueeze(-1)
        V_corrected = V.clone()
        V_corrected[:, :, -1] = V_corrected[:, :, -1] * sign.squeeze(-1)
        R = torch.bmm(V_corrected, U.transpose(1, 2))
        scale = (gt_centered ** 2).sum() / ((pred_centered ** 2).sum() + 1e-9)
        return scale * torch.bmm(pred_centered, R) + gt.mean(dim=1, keepdim=True)

    @staticmethod
    def _compute_pck(pred, gt, threshold=0.1):
        torso_length = torch.norm(gt[:, 3] - gt[:, 0], dim=-1, keepdim=True)
        joint_errors = torch.norm(pred - gt, dim=-1)
        normalized_errors = joint_errors / (torso_length + 1e-6)
        return (normalized_errors < threshold).float().mean().item()

    def _compute_mpjpe_by_part(self, pred, gt):
        parts = {
            'torso': [0, 1, 2, 20],
            'left_limb': [4, 5, 6, 7, 21, 22], 'right_limb': [8, 9, 10, 11, 23, 24],
            'left_leg': [12, 13, 14, 15], 'right_leg': [16, 17, 18, 19]
        }
        part_mpjpes = {}
        for part_name, indices in parts.items():
            mpjpe = torch.sqrt(((pred[:, indices] - gt[:, indices]) ** 2).sum(dim=-1)).mean()
            part_mpjpes[f'mpjpe_{part_name}'] = mpjpe.item() * 1000
        return part_mpjpes

    @staticmethod
    def format_skeleton_metrics(metrics):
        if not metrics: return "No metrics"
        lines = ["="*60, "Skeleton Reconstruction Metrics", "="*60]
        if 'mpjpe' in metrics: lines.append(f"  MPJPE:          {metrics['mpjpe']:>8.2f} mm")
        if 'pa_mpjpe' in metrics: lines.append(f"  PA-MPJPE:       {metrics['pa_mpjpe']:>8.2f} mm")
        if 'pck_01' in metrics: lines.append(f"  PCK@0.1:        {metrics['pck_01']:>8.2f} %")
        lines.append("-"*60)
        lines.append("Body Part Breakdown:")
        for part in ['torso', 'left_limb', 'right_limb', 'left_leg', 'right_leg']:
            val = metrics.get(f'mpjpe_{part}')
            if val: lines.append(f"  {part:>10}:        {val:>8.2f} mm")
        lines.append("="*60)
        return "\n".join(lines)

def create_gcn_skeleton_tokenizer(config=None, **kwargs):
    default_config = {'num_tokens': 1024, 'token_dim': 128, 'temporal_length': 1}
    if config: default_config.update(config.__dict__ if hasattr(config, '__dict__') else config)
    default_config.update(kwargs)
    return GCNSkeletonTokenizer_5p_bone_update(config=default_config)

if __name__ == "__main__":
    print("Testing 5-Part Bone Vector Update Model...")
    model = create_gcn_skeleton_tokenizer()
    inp = torch.randn(4, 25, 3)
    out = model(inp)
    print(f"Output shape: {out['reconstructed'].shape}")
    loss, _, metrics = model.get_loss(out, inp, compute_metrics=True)
    print(model.format_skeleton_metrics(metrics))
