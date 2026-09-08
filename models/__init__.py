from .build import build_model_from_cfg
# 延迟导入,避免不必要的 knn_cuda 编译
# import models.dvae
# import models.Tokenizer
import models.GCNSkeletonTokenizer  # 导入GCN骨架Tokenizer (5-part)
import models.GCNSkeletonTokenizer_Gumbel  # 导入Gumbel-Softmax版本
import models.GCNSkeletonTokenizer_8p  # 导入GCN骨架Tokenizer (8-part语义分组)
import models.GCNSkeletonTokenizer_10p  # 导入GCN骨架Tokenizer (10-part语义分组)
import models.GCNSkeletonTokenizer_10p_final  # 导入GCN骨架Tokenizer (10-part语义分组) - Final Version
import models.GCNSkeletonTokenizer_10p_bone  # 导入Bone Vector版本 V5.2
import models.GCNSkeletonTokenizer_10p_bone_update # 导入Bone Vector Update版本 (17-channel Context)
import models.GCNSkeletonTokenizer_5p_bone_update # 导入5-Part Bone Member聯合量化版本
import models.GCN_SkeletonTokenizer10p_for_leg  # 导入腿部强化版GCN骨架Tokenizer
import models.GCNSkeletonTokenizer_1p
