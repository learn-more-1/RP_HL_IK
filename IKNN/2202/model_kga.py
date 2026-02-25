"""
KGALight神经网络IK模型
用于从目标位姿预测关节角度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class KGASimple(nn.Module):
    """
    简单的IK神经网络 (KGASimple)
    用于兼容model_kga_optimized.py的导入
    """
    def __init__(self, n_joints=7, pose_dim=7, d_model=64, dropout=0.1):
        super().__init__()
        self.n_joints = n_joints

        # 简单的MLP
        self.net = nn.Sequential(
            nn.Linear(pose_dim, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, n_joints)
        )

    def forward(self, x, return_confidence=False, return_attention=False):
        """
        Args:
            x: (batch, 21) [目标位姿(7), 粗解(7), 精确角度(7)]
        """
        # 只使用目标位姿 (前7维)
        target_pose = x[:, :7]
        q_pred = self.net(target_pose)

        if return_attention:
            return q_pred, None
        if return_confidence:
            return q_pred, None
        return q_pred


class KGALight(nn.Module):
    """
    轻量级IK神经网络
    输入: [目标位姿(7), 粗解IK(7), 精确解(7)] = 21维
    输出: 预测的关节角度(7维)
    """
    def __init__(self, n_joints=7, pose_dim=7, d_model=64, n_heads=2, num_layers=2, dropout=0.1):
        super().__init__()

        self.n_joints = n_joints
        self.d_model = d_model

        # 输入编码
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

        # 可学习的关节嵌入
        self.joint_embeddings = nn.Parameter(
            torch.randn(n_joints, d_model) * 0.02
        )

        # 运动学邻接矩阵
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

        # Transformer编码器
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

        # 输出头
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

        # 分离输入 - 数据格式: [位姿(7), 精确(7), 粗解(7)]
        target_pose = x[:, :7]      # 位姿
        q_rough = x[:, 7:14]        # 粗解IK

        # 编码
        pose_feat = self.pose_encoder(target_pose)  # (batch, d_model)
        rough_feat = self.rough_joint_encoder(q_rough)  # (batch, d_model)

        # 构建关节特征
        joint_features = []
        for i in range(self.n_joints):
            joint_feat = self.joint_embeddings[i].unsqueeze(0).expand(batch_size, -1)
            joint_feat = joint_feat + rough_feat + pose_feat
            joint_features.append(joint_feat.unsqueeze(1))

        joint_features = torch.cat(joint_features, dim=1)  # (batch, 7, d_model)

        # Transformer编码
        x = self.transformer(joint_features)  # (batch, 7, d_model)

        # 输出
        q_pred = self.output_head(x.mean(dim=1))  # (batch, 7)

        # 残差连接
        if not hasattr(self, 'residual_coef'):
            self.register_parameter('residual_coef', nn.Parameter(torch.tensor(1.0)))
        q_pred = q_rough + self.residual_coef * torch.tanh(q_pred - q_rough)

        if return_attention:
            return q_pred, None
        if return_confidence:
            return q_pred, None
        return q_pred
