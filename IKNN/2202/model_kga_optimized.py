"""
针对肩部关节优化的KGALight模型
目标：提高J0和J1的精度，从而将整体R²提升到0.95+
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

import sys
sys.path.insert(0, '/home/bonuli/IKNN/2202')
from model_kga import KGASimple


class KGALightOptimized(nn.Module):
    """
    优化版KGALight:
    1. 对J0, J1使用专门的注意力权重
    2. 增加肩部关节的特征表示
    3. 使用加权损失函数
    """
    def __init__(self, n_joints=7, pose_dim=7, d_model=64, n_heads=2, num_layers=2, dropout=0.1):
        super().__init__()

        self.n_joints = n_joints
        self.d_model = d_model

        # 肩部关节索引 (J0, J1)
        self.shoulder_joints = [0, 1]

        # 1. 输入编码
        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.rough_joint_encoder = nn.Sequential(
            nn.Linear(n_joints, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 2. 可学习的关节嵌入（增加肩部关节的嵌入维度）
        self.joint_embeddings = nn.Parameter(
            torch.randn(n_joints, d_model) * 0.02
        )

        # 肩部关节额外的嵌入（更强的表示能力）
        self.shoulder_embedding_enhance = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        # 3. 运动学邻接矩阵
        adj = torch.zeros(n_joints, n_joints)
        for i in range(n_joints - 1):
            adj[i, i+1] = 1.0
            adj[i+1, i] = 1.0
        for dist in range(2, 3):
            for i in range(n_joints - dist):
                weight = 1.0 / dist
                adj[i, i+dist] = weight
                adj[i+dist, i] = weight
        self.register_buffer('adjacency', adj)

        # 4. Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 5. 输出头
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_joints)
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, return_confidence=False, return_attention=False):
        """
        Args:
            x: (batch, 21) [目标位姿(7), 粗解(7), 精确角度(7)]
        """
        batch_size = x.shape[0]

        # 1. 分离输入 - 数据格式: [位姿(7), 粗解(7), 精确(7)]
        target_pose = x[:, :7]      # 位姿
        q_rough = x[:, 7:14]        # 粗解IK (位置7-13)

        # 2. 编码
        pose_feat = self.pose_encoder(target_pose)  # (batch, d_model)
        rough_feat = self.rough_joint_encoder(q_rough)  # (batch, d_model)

        # 3. 构建关节特征（肩部关节使用增强的嵌入）
        joint_features = []
        for i in range(self.n_joints):
            joint_feat = self.joint_embeddings[i].unsqueeze(0).expand(batch_size, -1)

            # 肩部关节使用增强的嵌入
            if i in self.shoulder_joints:
                joint_feat = joint_feat + self.shoulder_embedding_enhance(joint_feat)

            joint_feat = joint_feat + rough_feat + pose_feat
            joint_features.append(joint_feat.unsqueeze(1))

        joint_features = torch.cat(joint_features, dim=1)  # (batch, 7, d_model)

        # 4. Transformer编码
        x = self.transformer(joint_features)  # (batch, 7, d_model)

        # 5. 输出
        q_pred = self.output_head(x.mean(dim=1))  # (batch, 7)

        # 6. 残差连接（增加可学习的系数）
        if not hasattr(self, 'residual_coef'):
            self.register_parameter('residual_coef', nn.Parameter(torch.tensor(1.0)))
        q_pred = q_rough + self.residual_coef * torch.tanh(q_pred - q_rough)

        if return_attention:
            return q_pred, None
        if return_confidence:
            return q_pred, None
        return q_pred


class KGALightPlus(nn.Module):
    """
    KGALightPlus: 更大的模型容量，针对肩部关节优化
    """
    def __init__(self, n_joints=7, pose_dim=7, d_model=128, n_heads=4, num_layers=3, dropout=0.1):
        super().__init__()

        self.n_joints = n_joints
        self.d_model = d_model

        # 1. 输入编码
        self.pose_encoder = nn.Sequential(
            nn.Linear(pose_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.rough_joint_encoder = nn.Sequential(
            nn.Linear(n_joints, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 2. 可学习的关节嵌入
        self.joint_embeddings = nn.Parameter(
            torch.randn(n_joints, d_model) * 0.02
        )

        # 3. 运动学邻接矩阵
        adj = torch.zeros(n_joints, n_joints)
        for i in range(n_joints - 1):
            adj[i, i+1] = 1.0
            adj[i+1, i] = 1.0
        for dist in range(2, 3):
            for i in range(n_joints - dist):
                weight = 1.0 / dist
                adj[i, i+dist] = weight
                adj[i+dist, i] = weight
        self.register_buffer('adjacency', adj)

        # 4. Transformer编码器（更大）
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 5. 输出头
        self.output_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, n_joints)
        )

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x, return_confidence=False, return_attention=False):
        """
        Args:
            x: (batch, 21) [目标位姿(7), 粗解(7), 精确角度(7)]
        """
        batch_size = x.shape[0]

        # 1. 分离输入 - 数据格式: [位姿(7), 粗解(7), 精确(7)]
        target_pose = x[:, :7]      # 位姿
        q_rough = x[:, 7:14]        # 粗解IK (位置7-13)

        # 2. 编码
        pose_feat = self.pose_encoder(target_pose)
        rough_feat = self.rough_joint_encoder(q_rough)

        # 3. 构建关节特征
        joint_features = []
        for i in range(self.n_joints):
            joint_feat = self.joint_embeddings[i].unsqueeze(0).expand(batch_size, -1)
            joint_feat = joint_feat + rough_feat + pose_feat
            joint_features.append(joint_feat.unsqueeze(1))

        joint_features = torch.cat(joint_features, dim=1)

        # 4. Transformer编码
        x = self.transformer(joint_features)

        # 5. 输出
        q_pred = self.output_head(x.mean(dim=1))

        # 6. 残差连接
        if not hasattr(self, 'residual_coef'):
            self.register_parameter('residual_coef', nn.Parameter(torch.tensor(1.0)))
        q_pred = q_rough + self.residual_coef * torch.tanh(q_pred - q_rough)

        if return_attention:
            return q_pred, None
        if return_confidence:
            return q_pred, None
        return q_pred


# 导出
KGALightPlus = KGALightPlus
