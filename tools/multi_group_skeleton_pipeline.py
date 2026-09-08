#!/usr/bin/env python3
"""
多分组骨架提取重构流水线
支持不同分组配置的GCN重构模型，具有良好的扩展性
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 分组配置类
class GroupingConfig:
    """分组配置基类"""
    def __init__(self, name: str, num_groups: int, tokens_per_group: int, 
                 token_dim: int, model_class: str, model_path: str, 
                 config_path: str, output_dir: str, adaptive_codebook: bool = False):
        self.name = name
        self.num_groups = num_groups
        self.tokens_per_group = tokens_per_group
        self.token_dim = token_dim
        self.adaptive_codebook = adaptive_codebook
        
        # 对于自适应码本,total_tokens需要特殊计算
        if adaptive_codebook:
            # V3 10p自适应: 32*2(头+脊柱) + 64*4(手臂) + 64*4(腿) = 576 tokens
            self.total_tokens = 576  # V3配置：手臂保持64
        else:
            self.total_tokens = num_groups * tokens_per_group
        
        self.model_class = model_class
        self.model_path = model_path
        self.config_path = config_path
        self.output_dir = output_dir
        
    def __repr__(self):
        if self.adaptive_codebook:
            return (f"GroupingConfig(name='{self.name}', "
                    f"groups={self.num_groups}, "
                    f"tokens={self.total_tokens} (adaptive), "
                    f"dim={self.token_dim})")
        else:
            return (f"GroupingConfig(name='{self.name}', "
                    f"groups={self.num_groups}, "
                    f"tokens={self.total_tokens}, "
                    f"dim={self.token_dim})")


# 预定义的分组配置
GROUPING_CONFIGS = {
    '5p': GroupingConfig(
        name='5-Part Semantic Grouping',
        num_groups=5,
        tokens_per_group=128,
        token_dim=256,
        model_class='GCNSkeletonTokenizer',
        model_path='experiments/gcn_skeleton_memory_optimized/NTU_models/default/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_memory_optimized.yaml',
        output_dir='visualizations/sker_5p'
    ),
    '8p': GroupingConfig(
        name='8-Part Semantic Grouping',
        num_groups=8,
        tokens_per_group=64,
        token_dim=128,
        model_class='GCNSkeletonTokenizer_8p',
        model_path='experiments/gcn_skeleton_memory_optimized_8p/NTU_models/default/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_memory_optimized_8p.yaml',
        output_dir='visualizations/sker_8p'
    ),
    '10p': GroupingConfig(
        name='10-Part Fine-Grained Semantic Grouping (Context-Aware)',
        num_groups=10,
        tokens_per_group=64,  # 默认值（实际使用自适应配置）
        token_dim=128,
        model_class='GCNSkeletonTokenizer_10p',
        model_path='experiments/gcn_skeleton_context_aware_10p/NTU_models/gcn_skeleton_context_aware_10p_gravity/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_context_aware_10p.yaml',
        output_dir='visualizations/sker_10p_context_aware',
        adaptive_codebook=True  # 启用自适应码本标志
    ),
    '10p_ema': GroupingConfig(
        name='10-Part EMA Version',
        num_groups=10,
        tokens_per_group=128,
        token_dim=128,
        model_class='GCNSkeletonTokenizer_10p_final',
        model_path='experiments/gcn_skeleton_context_aware_10p/NTU_models/gcn_skeleton_context_aware_10p_best_ema/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_context_aware_10p.yaml',
        output_dir='visualizations/sker_10p_ema',
        adaptive_codebook=True
    ),
    '10p_bone': GroupingConfig(
        name='10-Part Bone Vector Version',
        num_groups=10,
        tokens_per_group=128,
        token_dim=128,
        model_class='GCNSkeletonTokenizer_10p_bone',
        model_path='experiments/gcn_skeleton_context_aware_10p/NTU_models/gcn_skeleton_context_aware_10p_best_bone/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_context_aware_10p.yaml',
        output_dir='visualizations/sker_10p_bone',
        adaptive_codebook=True
    ),
    '10p_bone_update': GroupingConfig(
        name='10-Part Bone Vector Update Version',
        num_groups=10,
        tokens_per_group=128,
        token_dim=128,
        model_class='GCNSkeletonTokenizer_10p_bone_update',
        model_path='experiments/gcn_skeleton_context_aware_10p/NTU_models/gcn_skeleton_context_aware_10p_best_bone_update/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_context_aware_10p.yaml',
        output_dir='visualizations/sker_10p_bone_update',
        adaptive_codebook=True
    ),
    '5p_bone_update': GroupingConfig(
        name='5-Part Bone Member Joint Quantization Version',
        num_groups=5,
        tokens_per_group=512, # 默认值，实际配置不一
        token_dim=256,
        model_class='GCNSkeletonTokenizer_5p_bone_update',
        model_path='experiments/gcn_skeleton_context_aware_5p/NTU_models/gcn_skeleton_context_aware_5p_best_bone_update_final/ckpt-best.pth',
        config_path='cfgs/NTU_models/gcn_skeleton_context_aware_5p.yaml',
        output_dir='visualizations/sker_5p_context_aware',
        adaptive_codebook=True
    ),
}


class MultiGroupSkeletonPipeline:
    """多分组骨架提取重构流水线 - 支持不同的分组配置"""
    
    def __init__(self, extractor_model_path: str, grouping_type: str = '5p', 
                 use_enhanced_mapping: bool = True, model_checkpoint: str = None):
        """
        初始化流水线
        
        Args:
            extractor_model_path: 骨架提取器模型路径（共用）
            grouping_type: 分组类型 ('5p', '8p', etc.)
            use_enhanced_mapping: 是否使用增强关节映射
        """
        print("=" * 80)
        print(f"初始化多分组骨架提取重构流水线 - {grouping_type.upper()} 模式")
        print("=" * 80)
        
        # 验证分组类型
        if grouping_type not in GROUPING_CONFIGS:
            raise ValueError(f"不支持的分组类型: {grouping_type}. "
                           f"支持的类型: {list(GROUPING_CONFIGS.keys())}")
        
        self.grouping_config = GROUPING_CONFIGS[grouping_type]
        self.grouping_type = grouping_type
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"🔧 分组配置: {self.grouping_config}")
        print(f"🖥️  设备: {self.device}")
        
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 如果外部提供了替代的模型checkpoint，覆盖分组配置中的默认路径
        if model_checkpoint:
            print(f"🔁 覆盖模型 checkpoint: {model_checkpoint}")
            self.grouping_config.model_path = model_checkpoint
        
        # 导入必要的模块
        self._import_modules()
        
        # 初始化各个组件
        self._init_joint_mapper(use_enhanced_mapping)
        self._init_skeleton_extractor(extractor_model_path)
        self._init_gcn_reconstructor()
        self._init_text_mapper()
        
        # NTU RGB+D 25关节点连接关系
        self.skeleton_edges = [
            (3, 2), (2, 20), (20, 1), (1, 0),  # 头部和脊柱
            (20, 4), (4, 5), (5, 6), (6, 22), (6, 7), (7, 21),  # 左臂
            (20, 8), (8, 9), (9, 10), (10, 24), (10, 11), (11, 23),  # 右臂
            (0, 12), (12, 13), (13, 14), (14, 15),  # 左腿
            (0, 16), (16, 17), (17, 18), (18, 19)   # 右腿
        ]
        
        print("\n" + "=" * 80)
        print("✅ 流水线初始化完成!")
        print("=" * 80)
    
    def _import_modules(self):
        """动态导入模块"""
        print("\n" + "-" * 80)
        print("步骤 0/4: 导入模块")
        print("-" * 80)
        
        # 导入通用模块
        from models.skeleton_joint_mapper import SkeletonJointMapper, EnhancedSkeletonMapper
        from models.skeleton_extractor_final import OptimizedMARSModel
        from utils.config import cfg_from_yaml_file
        
        self.SkeletonJointMapper = SkeletonJointMapper
        self.EnhancedSkeletonMapper = EnhancedSkeletonMapper
        self.OptimizedMARSModel = OptimizedMARSModel
        self.cfg_from_yaml_file = cfg_from_yaml_file
        
        # 动态导入对应的GCN模型类
        model_class_name = self.grouping_config.model_class
        
        if model_class_name == 'GCNSkeletonTokenizer':
            from models.GCNSkeletonTokenizer import GCNSkeletonTokenizer
            self.GCNModel = GCNSkeletonTokenizer
            print(f"✅ 导入模型: GCNSkeletonTokenizer (5-Part)")
        elif model_class_name == 'GCNSkeletonTokenizer_8p':
            from models.GCNSkeletonTokenizer_8p import GCNSkeletonTokenizer_8p
            self.GCNModel = GCNSkeletonTokenizer_8p
            print(f"✅ 导入模型: GCNSkeletonTokenizer_8p (8-Part)")
        elif model_class_name == 'GCNSkeletonTokenizer_10p':
            from models.GCNSkeletonTokenizer_10p import GCNSkeletonTokenizer_10p
            print(f"✅ 导入模型: GCNSkeletonTokenizer_10p (Standard)")
            
            self.GCNModel = GCNSkeletonTokenizer_10p
        elif model_class_name == 'GCNSkeletonTokenizer_10p_final':
            from models.GCNSkeletonTokenizer_10p_final import GCNSkeletonTokenizer_10p_final
            print(f"✅ 导入模型: GCNSkeletonTokenizer_10p_final (EMA)")
            self.GCNModel = GCNSkeletonTokenizer_10p_final
        elif model_class_name == 'GCNSkeletonTokenizer_10p_bone':
            from models.GCNSkeletonTokenizer_10p_bone import GCNSkeletonTokenizer_10p_bone
            print(f"✅ 导入模型: GCNSkeletonTokenizer_10p_bone (Bone Vector)")
            self.GCNModel = GCNSkeletonTokenizer_10p_bone
        elif model_class_name == 'GCNSkeletonTokenizer_10p_bone_update':
            from models.GCNSkeletonTokenizer_10p_bone_update import GCNSkeletonTokenizer_10p_bone_update
            print(f"✅ 导入模型: GCNSkeletonTokenizer_10p_bone_update (Bone Vector Update)")
            self.GCNModel = GCNSkeletonTokenizer_10p_bone_update
        elif model_class_name == 'GCNSkeletonTokenizer_5p_bone_update':
            from models.GCNSkeletonTokenizer_5p_bone_update import GCNSkeletonTokenizer_5p_bone_update
            print(f"✅ 导入模型: GCNSkeletonTokenizer_5p_bone_update (Bone Member Joint Quantization)")
            self.GCNModel = GCNSkeletonTokenizer_5p_bone_update
        else:
            raise ValueError(f"未知的模型类: {model_class_name}")
        
        # 尝试导入文本映射模块
        try:
            from tools.codebook_text_mapper import CodebookTextMapper
            self.CodebookTextMapper = CodebookTextMapper
            self.text_mapping_available = True
            print("✅ 文本映射模块可用")
        except ImportError:
            self.CodebookTextMapper = None
            self.text_mapping_available = False
            print("⚠️  文本映射模块不可用")
    
    def _init_joint_mapper(self, use_enhanced_mapping: bool):
        """初始化关节点映射器"""
        print("\n" + "-" * 80)
        print("步骤 1/4: 初始化关节点映射器")
        print("-" * 80)
        
        if use_enhanced_mapping:
            self.joint_mapper = self.EnhancedSkeletonMapper().to(self.device)
            print("🎯 使用增强关节点映射器 (MARS 19关节 -> NTU 25关节)")
        else:
            self.joint_mapper = self.SkeletonJointMapper().to(self.device)
            print("🎯 使用基础关节点映射器 (MARS 19关节 -> NTU 25关节)")
    
    def _init_skeleton_extractor(self, model_path: str):
        """初始化骨架提取器 - 极简优化版"""
        print("\n" + "-" * 80)
        print("步骤 2/4: 加载骨架提取器 (极简优化版)")
        print("-" * 80)
        
        print(f"📂 模型路径: {model_path}")
        
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            print(f"❌ 模型文件不存在: {model_path}")
            print("🔍 尝试使用默认模型: mars_optimized_best.pth")
            model_path = 'mars_optimized_best.pth'
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"找不到骨架提取器模型文件")
        
        # 加载模型状态字典
        state_dict = torch.load(model_path, map_location=self.device)
        
        # 检测模型类型
        print("🔍 检测模型类型...")
        is_optimized = False
        
        # 检查是否是极简优化版 (SpatialPreservingBackbone)
        if 'backbone.spatial_compress.0.weight' in state_dict:
            is_optimized = True
            spatial_compress_dim = state_dict['backbone.spatial_compress.0.weight'].shape[0]
            print(f"✅ 检测到极简优化版模型 (SpatialPreservingBackbone)")
            print(f"   空间压缩维度: {spatial_compress_dim}")
        else:
            print("⚠️  检测到旧版模型 (EnhancedMARSBackbone)")
            print("   建议使用 mars_optimized_best.pth 以获得更好性能")
        
        # 创建模型
        print("🔧 创建 OptimizedMARSModel...")
        model = self.OptimizedMARSModel(
            input_channels=5,
            output_dim=57
        )
        
        # 加载权重
        try:
            model.load_state_dict(state_dict)
            print("✅ 权重加载成功")
        except Exception as e:
            print(f"⚠️  权重加载警告: {e}")
            print("   尝试strict=False模式...")
            model.load_state_dict(state_dict, strict=False)
        
        model.to(self.device)
        model.eval()
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"📊 模型统计:")
        print(f"   总参数: {total_params:,}")
        print(f"   可训练: {trainable_params:,}")
        
        if is_optimized:
            print(f"   架构: SpatialPreservingBackbone (4×4空间保留) + SimplifiedRegressionHead")
            print(f"   特点: 极简损失 MSE(0.7) + L1(0.3), 无数据增强")
        else:
            print(f"   架构: EnhancedMARSBackbone + TransformerRegressionHead")
        
        print("✅ 骨架提取器加载成功!")
        
        self.skeleton_extractor = model
    
    def _init_gcn_reconstructor(self):
        """初始化GCN重构器"""
        print("\n" + "-" * 80)
        print("步骤 3/4: 加载GCN重构器")
        print("-" * 80)
        
        config = self.grouping_config
        print(f"📂 模型路径: {config.model_path}")
        print(f"📂 配置路径: {config.config_path}")
        
        # 加载配置
        model_config = self.cfg_from_yaml_file(config.config_path)
        
        # 创建模型
        model = self.GCNModel(model_config.model)
        
        # 加载权重
        checkpoint = torch.load(config.model_path, map_location=self.device)
        
        if 'base_model' in checkpoint:
            state_dict = checkpoint['base_model']
        else:
            state_dict = checkpoint
        
        # 处理分布式训练权重
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = k[7:] if k.startswith('module.') else k
            new_state_dict[new_key] = v
        
        model.load_state_dict(new_state_dict)
        model.to(self.device)
        model.eval()
        
        total_params = sum(p.numel() for p in model.parameters())
        print(f"📊 模型参数: {total_params:,}")
        
        # 计算实际总词汇量（考虑自适应码本）
        if hasattr(model, 'semantic_codebooks') and hasattr(model.semantic_codebooks, 'tokens_config'):
            if model.semantic_codebooks.tokens_config:
                actual_vocab = sum(
                    model.semantic_codebooks.tokens_config.get(group_name, config.tokens_per_group)
                    for group_name in model.skeleton_graph.semantic_groups.keys()
                )
                print(f"📊 自适应码本配置: {config.num_groups}组 (V3)")
                print(f"   - 头部/躯干: 32 tokens")
                print(f"   - 手臂: 64 tokens")
                print(f"   - 腿部/脚: 64 tokens (V3: 128→64 防坍缩)")
                print(f"📊 总词汇量: {actual_vocab} (V3: 576 tokens)")
            else:
                print(f"📊 分组配置: {config.num_groups}组 × {config.tokens_per_group}个token = {config.total_tokens}总词汇量")
        else:
            print(f"📊 分组配置: {config.num_groups}组 × {config.tokens_per_group}个token = {config.total_tokens}总词汇量")
        
        print(f"📊 Token维度: {config.token_dim}")
        print("✅ GCN重构器加载成功!")
        
        self.gcn_reconstructor = model
    
    def _init_text_mapper(self):
        """初始化文本映射器"""
        print("\n" + "-" * 80)
        print("步骤 4/4: 初始化文本映射器")
        print("-" * 80)
        
        if self.text_mapping_available:
            self.text_mapper = self.CodebookTextMapper()
            print("🔤 文本映射器初始化完成")
        else:
            self.text_mapper = None
            print("⚠️  文本映射器不可用")
    
    def get_output_directory(self) -> str:
        """获取输出目录"""
        output_dir = self.grouping_config.output_dir
        os.makedirs(output_dir, exist_ok=True)
        return output_dir
    
    def extract_skeleton(self, radar_data: torch.Tensor) -> torch.Tensor:
        """
        从雷达数据提取骨架
        
        Args:
            radar_data: 雷达输入数据
            
        Returns:
            extracted_skeleton: 提取的25关节NTU骨架
        """
        with torch.no_grad():
            # 提取MARS 19关节骨架
            mars_skeleton = self.skeleton_extractor(radar_data)
            
            # 映射到NTU 25关节
            ntu_skeleton = self.joint_mapper(mars_skeleton)
            
        return ntu_skeleton
    
    def reconstruct_skeleton(self, skeleton: torch.Tensor, 
                           return_tokens: bool = True) -> Dict[str, Any]:
        """
        使用GCN重构骨架 - 完全照搬skeleton_extraction_reconstruction_pipeline.py的方法
        
        Args:
            skeleton: 输入骨架 [B, 25, 3]
            return_tokens: 是否返回token序列
            
        Returns:
            重构结果字典，包含重构骨架、token序列等
        """
        with torch.no_grad():
            # 标准化骨架数据（与GCN训练时一致）
            normalized_skeleton = self._normalize_skeleton(skeleton)
            
            # 转换为张量
            if isinstance(normalized_skeleton, np.ndarray):
                skeleton_tensor = torch.from_numpy(normalized_skeleton.astype(np.float32))
            else:
                skeleton_tensor = normalized_skeleton
            
            skeleton_tensor = skeleton_tensor.to(self.device)
            
            # GCN前向传播
            # 适配 Context-Aware 模型的输入格式
            # 模型期望输入: (B, C, T, V) = (B, 3, 1, 25)
            # skeleton_tensor 目前是 (B, 25, 3)
            
            # 1. 调整维度 (B, 25, 3) -> (B, 3, 25)
            input_tensor = skeleton_tensor.permute(0, 2, 1)
            
            # 2. 增加时间维度 (B, 3, 25) -> (B, 3, 1, 25)
            input_tensor = input_tensor.unsqueeze(2)
            
            # 3. 调用模型
            # 注意：Context-Aware 模型使用 skeleton_data 参数名，或者直接传参
            # 为了兼容性，我们尝试直接传参，因为 forward 函数签名通常是 forward(self, x, ...)
            # 但 GCNSkeletonTokenizer_10p 的 forward 签名是 forward(self, inp=None, skeleton_data=None, ...)
            # 所以最好使用关键字参数
            
            if 'GCNSkeletonTokenizer_10p' in self.grouping_config.model_class or \
               'GCNSkeletonTokenizer_5p_bone_update' in self.grouping_config.model_class:
                 # Context-Aware 模型特殊处理
                 # 输入需要是 (B, 1, 25, 3) 或者 (B, T, 25, 3)
                 # 我们这里构造 (B, 1, 25, 3)
                 model_input = skeleton_tensor.unsqueeze(1) # (B, 1, 25, 3)
                 output = self.gcn_reconstructor(skeleton_data=model_input, return_reconstruction=True)
                 
                 # 处理输出格式差异
                 if isinstance(output, dict):
                     # 提取 reconstructed
                     if 'reconstructed' in output:
                         # 输出可能是 (B, T, 25, 3) -> (B, 25, 3)
                         recon = output['reconstructed']
                         if recon.dim() == 4:
                             recon = recon.squeeze(1)
                         output['reconstructed'] = recon
                 elif isinstance(output, tuple):
                     # (reconstruction, ...)
                     output = {'reconstructed': output[0]}
            else:
                # 旧模型处理逻辑
                output = self.gcn_reconstructor(input_tensor, return_recon=True)
            
            # 提取结果
            reconstructed_xzy = output['reconstructed'].cpu().numpy()
            
            # 关键坐标转换：对重建的骨架进行坐标转换: (x,z,y) -> (x,y,z) 以匹配可视化
            reconstructed = reconstructed_xzy[:, :, [0, 2, 1]]  # [x,z,y] -> [x,y,z]
            
            # 将归一化结果也转换回(x,y,z)格式以保持一致性
            normalized_xyz = normalized_skeleton[:, :, [0, 2, 1]]  # [x,z,y] -> [x,y,z]
            
            result = {
                'original': skeleton,
                'normalized': normalized_xyz,
                'reconstructed': torch.from_numpy(reconstructed).to(self.device),
                'vq_loss': output.get('vq_loss', None),
            }
            
            if return_tokens and 'token_sequence' in output:
                result['tokens'] = output['token_sequence']
                
            if 'base_reconstructed' in output:
                result['base_reconstructed'] = output['base_reconstructed']
                
            if 'residual_scale' in output:
                result['residual_scale'] = output['residual_scale']
                
            if 'group_results' in output:
                result['group_results'] = output['group_results']
        
        return result
    
    def _normalize_skeleton(self, skeleton):
        """标准化骨架数据（与GCN训练时保持一致）- 完全照搬参考文件"""
        if isinstance(skeleton, torch.Tensor):
            skeleton = skeleton.cpu().numpy()
        
        normalized_skeletons = []
        for i in range(skeleton.shape[0]):
            single_skeleton = skeleton[i]
            
            # MARS映射器输出的是标准NTU格式(x,y,z)
            # 需要转换为GCN训练时使用的(x,z,y)格式
            # 注意：Context-Aware 模型训练时可能使用了不同的坐标系处理
            # 如果发现可视化倒立或方向错误，请检查这里
            single_skeleton_xzy = single_skeleton[:, [0, 2, 1]]  # [x,y,z] -> [x,z,y]
            
            # 禁用骨架对齐，因为它可能导致倒立问题
            aligned = single_skeleton_xzy  # 直接使用原始方向
            
            # 使用与训练时一致的标准化方法
            normalized = self._normalize_single_skeleton(aligned)
                
            normalized_skeletons.append(normalized)
        
        return np.array(normalized_skeletons)
    
    def _normalize_single_skeleton(self, skeleton):
        """标准化单个骨架 - 完全照搬参考文件"""
        # 计算质心
        centroid = np.mean(skeleton, axis=0)
        centered = skeleton - centroid
        
        # 使用最大距离进行缩放（与训练时一致）
        distances = np.sqrt(np.sum(centered**2, axis=1))
        max_distance = np.max(distances)
        
        if max_distance > 0:
            normalized = centered / max_distance
        else:
            normalized = centered
            
        return normalized
    
    def process_full_pipeline(self, radar_data: torch.Tensor, 
                             return_text: bool = False) -> Dict[str, Any]:
        """
        执行完整流水线: 雷达 -> 提取 -> 重构 -> (文本)
        
        Args:
            radar_data: 雷达输入数据
            return_text: 是否生成文本描述
            
        Returns:
            完整的处理结果字典
        """
        # 步骤1: 提取骨架
        extracted_skeleton = self.extract_skeleton(radar_data)
        
        # 步骤2: 重构骨架
        recon_result = self.reconstruct_skeleton(extracted_skeleton)
        
        # 步骤3: 文本映射（可选）
        if return_text and self.text_mapper and 'tokens' in recon_result:
            tokens = recon_result['tokens']
            text_descriptions = self.text_mapper.tokens_to_text(tokens, self.grouping_type)
            recon_result['text'] = text_descriptions
        
        # 添加提取的骨架到结果
        recon_result['extracted'] = extracted_skeleton
        
        return recon_result
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        return {
            'grouping_type': self.grouping_type,
            'grouping_name': self.grouping_config.name,
            'num_groups': self.grouping_config.num_groups,
            'tokens_per_group': self.grouping_config.tokens_per_group,
            'total_tokens': self.grouping_config.total_tokens,
            'token_dim': self.grouping_config.token_dim,
            'model_class': self.grouping_config.model_class,
            'output_dir': self.grouping_config.output_dir,
            'device': str(self.device),
        }
    
    def print_info(self):
        """打印流水线信息"""
        info = self.get_model_info()
        print("\n" + "=" * 80)
        print("流水线信息")
        print("=" * 80)
        for key, value in info.items():
            print(f"  {key}: {value}")
        print("=" * 80)


def create_pipeline(grouping_type: str = '5p', 
                   extractor_path: Optional[str] = None,
                   model_checkpoint: Optional[str] = None,
                   **kwargs) -> MultiGroupSkeletonPipeline:
    """
    工厂函数：创建指定分组类型的流水线
    
    Args:
        grouping_type: 分组类型 ('5p', '8p', etc.)
        extractor_path: 骨架提取器路径（可选，使用默认值）
        **kwargs: 其他参数传递给Pipeline
        
    Returns:
        配置好的Pipeline实例
    """
    if extractor_path is None:
        # 默认使用极简优化版提取器权重
        extractor_path = 'mars_optimized_best.pth'
    
    pipeline = MultiGroupSkeletonPipeline(
        extractor_model_path=extractor_path,
        grouping_type=grouping_type,
        model_checkpoint=model_checkpoint,
        **kwargs
    )
    
    return pipeline


# 示例用法
if __name__ == "__main__":
    print("多分组骨架流水线示例\n")
    
    # 示例1: 创建5-Part流水线
    print("=" * 80)
    print("创建 5-Part 流水线")
    print("=" * 80)
    pipeline_5p = create_pipeline(grouping_type='5p')
    pipeline_5p.print_info()
    
    print("\n")
    
    # 示例2: 创建8-Part流水线
    print("=" * 80)
    print("创建 8-Part 流水线")
    print("=" * 80)
    pipeline_8p = create_pipeline(grouping_type='8p')
    pipeline_8p.print_info()
    
    print("\n")
    
    # 示例3: 创建10-Part流水线
    print("=" * 80)
    print("创建 10-Part 流水线")
    print("=" * 80)
    pipeline_10p = create_pipeline(grouping_type='10p')
    pipeline_10p.print_info()
    
    # 示例4: 查看所有支持的分组配置
    print("\n" + "=" * 80)
    print("支持的分组配置")
    print("=" * 80)
    for key, config in GROUPING_CONFIGS.items():
        print(f"\n{key.upper()}:")
        print(f"  名称: {config.name}")
        print(f"  分组数: {config.num_groups}")
        print(f"  每组Token数: {config.tokens_per_group}")
        print(f"  总词汇量: {config.total_tokens}")
        print(f"  Token维度: {config.token_dim}")
        print(f"  模型类: {config.model_class}")
        print(f"  输出目录: {config.output_dir}")
