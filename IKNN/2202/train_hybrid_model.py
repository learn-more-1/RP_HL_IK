"""
混合模型训练
对J0, J1直接预测，对J2-J6使用残差修正
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import logging
import sys
import os
from tqdm import tqdm

sys.path.insert(0, '/home/bonuli/IKNN')
sys.path.insert(0, '/home/bonuli/IKNN/2202')

from model_kga_optimized import KGALightOptimized
from dataset_simple import create_simple_dataloaders

try:
    from pinocchio_fk import PinocchioFK
    fk_solver = PinocchioFK("/home/bonuli/xr_teleoperate/assets/g1/g1_body29_hand14.urdf")
    PINOCCHIO_AVAILABLE = True
except:
    PINOCCHIO_AVAILABLE = False
    fk_solver = None

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    force=True
)
logger = logging.getLogger(__name__)


class HybridIKModel(nn.Module):
    """
    混合IK模型：
    - J0, J1: 直接从目标位姿预测（不依赖粗解）
    - J2-J6: 使用粗解残差修正
    """
    def __init__(self, pose_dim=7, d_model=128, dropout=0.1):
        super().__init__()

        # J0, J1 直接预测头
        self.shoulder_predictor = nn.Sequential(
            nn.Linear(pose_dim, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2)  # J0, J1
        )

        # J2-J6 残差修正模型（基于KGALightOptimized）
        self.residual_model = KGALightOptimized(
            n_joints=7,  # 仍然处理所有关节
            d_model=64,
            n_heads=2,
            num_layers=2,
            dropout=dropout
        )

        # 可学习的混合系数
        self.register_parameter('shoulder_weight', nn.Parameter(torch.tensor(0.5)))

    def forward(self, x):
        """
        Args:
            x: (batch, 21) [target_pose(7), coarse_angles(7), exact_angles(7)]
        """
        target_pose = x[:, :7]      # 位姿
        q_coarse = x[:, 7:14]       # 粗解IK

        # 1. 直接预测J0, J1
        j01_direct = self.shoulder_predictor(target_pose)  # (batch, 2)

        # 2. 使用残差模型预测所有关节
        q_residual = self.residual_model(x)  # (batch, 7)

        # 3. 混合输出
        q_pred = q_residual.clone()

        # J0, J1使用混合：直接预测 + 残差预测
        w = torch.sigmoid(self.shoulder_weight)
        q_pred[:, :2] = w * j01_direct + (1 - w) * q_residual[:, :2]

        # J2-J6只用残差预测
        # 但可以添加从J0, J1到J2-J6的运动学约束
        # q_pred[:, 2:] = q_residual[:, 2:]

        return q_pred


def compute_r2_per_joint(q_pred, q_true):
    """计算每个关节的R²"""
    r2_per_joint = []
    for j in range(q_pred.shape[1]):
        ss_res = torch.sum((q_true[:, j] - q_pred[:, j]) ** 2)
        ss_tot = torch.sum((q_true[:, j] - q_true[:, j].mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        r2_per_joint.append(r2.item())
    return r2_per_joint


class Config:
    # 数据
    data_path = "/home/bonuli/IKNN/2301/ACCAD_CMU_training_data_21d.npz"
    batch_size = 1024
    num_workers = 0  # Windows/multiprocessing兼容性

    # 模型
    d_model = 128
    dropout = 0.1

    # 训练
    epochs = 200
    initial_lr = 1e-3
    min_lr = 1e-6
    warmup_epochs = 5
    weight_decay = 1e-4
    max_norm = 1.0

    # 损失权重 - 对J0, J1使用更高的权重
    joint_weights = [5.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    # 设备
    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    # 保存路径
    save_dir = "/home/bonuli/IKNN/2202"
    save_name = "kga_hybrid.pth"


class WeightedMSELoss(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float32))

    def forward(self, pred, target):
        squared_diff = (pred - target) ** 2
        weighted_squared_diff = squared_diff * self.weights
        return weighted_squared_diff.mean()


def cosine_annealing_with_warmup(optimizer, epoch, warmup_epochs, max_epochs,
                                  initial_lr, min_lr):
    """Cosine annealing with warmup"""
    if epoch < warmup_epochs:
        lr = initial_lr * (epoch + 1) / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (max_epochs - warmup_epochs)
        lr = min_lr + (initial_lr - min_lr) * 0.5 * (1 + np.cos(np.pi * progress))

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


def train_epoch(model, train_loader, optimizer, device, mse_loss, config):
    """训练一个epoch"""
    model.train()

    total_loss = 0
    total_mse = 0

    for batch_x, batch_y in train_loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        optimizer.zero_grad()

        q_pred = model(batch_x)

        mse = mse_loss(q_pred, batch_y)
        loss = mse

        loss.backward()

        if config.max_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_norm)

        optimizer.step()

        total_loss += loss.item()
        total_mse += mse.item()

    n = len(train_loader)
    return {
        'loss': total_loss / n,
        'mse': total_mse / n
    }


def validate(model, val_loader, device, mse_loss, config):
    """验证"""
    model.eval()

    all_q_pred = []
    all_q_true = []
    total_loss = 0
    total_mse = 0

    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            q_pred = model(batch_x)

            mse = mse_loss(q_pred, batch_y)
            loss = mse

            total_loss += loss.item()
            total_mse += mse.item()

            all_q_pred.append(q_pred.cpu())
            all_q_true.append(batch_y.cpu())

    # 计算R²
    q_pred = torch.cat(all_q_pred, dim=0)
    q_true = torch.cat(all_q_true, dim=0)

    overall_r2 = 1 - (torch.sum((q_true - q_pred) ** 2) /
                      (torch.sum((q_true - q_true.mean()) ** 2) + 1e-8)).item()
    r2_per_joint = compute_r2_per_joint(q_pred, q_true)

    n = len(val_loader)
    return {
        'loss': total_loss / n,
        'mse': total_mse / n,
        'overall_r2': overall_r2,
        'r2_per_joint': r2_per_joint
    }


def main():
    config = Config()

    # 强制刷新输出
    import sys
    sys.stdout.flush()
    print("="*70, flush=True)
    print("混合IK模型训练 - J0,J1直接预测 + J2-J6残差修正", flush=True)
    print("="*70, flush=True)
    print(f"关节权重: {config.joint_weights}", flush=True)
    print(f"设备: {config.device}", flush=True)
    print("="*70, flush=True)

    logger.info("="*70)
    logger.info("混合IK模型训练 - J0,J1直接预测 + J2-J6残差修正")
    logger.info("="*70)
    logger.info(f"关节权重: {config.joint_weights}")
    logger.info(f"设备: {config.device}")
    logger.info("="*70)

    # 加载数据
    print("\n加载数据集...", flush=True)
    logger.info("\n加载数据集...")
    train_loader, val_loader, stats = create_simple_dataloaders(
        config.data_path,
        config,
        train_augmentation=False
    )
    print(f"训练集: {len(train_loader.dataset)} 样本", flush=True)
    print(f"验证集: {len(val_loader.dataset)} 样本", flush=True)
    logger.info(f"训练集: {len(train_loader.dataset)} 样本")
    logger.info(f"验证集: {len(val_loader.dataset)} 样本")

    # 创建模型
    logger.info("\n创建混合模型...")
    model = HybridIKModel(
        pose_dim=7,
        d_model=config.d_model,
        dropout=config.dropout
    )
    model = model.to(config.device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"总参数量: {total_params:,}")
    logger.info(f"可训练参数: {trainable_params:,}")

    # 损失函数
    mse_loss = WeightedMSELoss(weights=config.joint_weights).to(config.device)

    # 优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.initial_lr,
        weight_decay=config.weight_decay
    )

    # 训练循环
    best_val_r2 = 0
    best_epoch = 0

    logger.info("\n开始训练...")
    logger.info("="*70)

    for epoch in range(config.epochs):
        # 学习率调度
        lr = cosine_annealing_with_warmup(
            optimizer, epoch, config.warmup_epochs,
            config.epochs, config.initial_lr, config.min_lr
        )

        # 训练
        train_metrics = train_epoch(
            model, train_loader, optimizer, config.device,
            mse_loss, config
        )

        # 验证
        val_metrics = validate(
            model, val_loader, config.device,
            mse_loss, config
        )

        # 打印进度
        logger.info(
            f"Epoch {epoch+1:3d}/{config.epochs} | "
            f"LR: {lr:.6f} | "
            f"Train Loss: {train_metrics['loss']:.6f} | "
            f"Val Loss: {val_metrics['loss']:.6f} | "
            f"Val R²: {val_metrics['overall_r2']:.4f}"
        )

        # 每5个epoch打印详细R²
        if (epoch + 1) % 5 == 0:
            r2_str = " | ".join([f"J{i}: {r2:.4f}" for i, r2 in enumerate(val_metrics['r2_per_joint'])])
            logger.info(f"  Per-joint R²: {r2_str}")

        # 保存最佳模型
        if val_metrics['overall_r2'] > best_val_r2:
            best_val_r2 = val_metrics['overall_r2']
            best_epoch = epoch + 1

            save_path = os.path.join(config.save_dir, config.save_name)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_val_r2': best_val_r2,
                'best_val_loss': val_metrics['loss'],
                'r2_per_joint': val_metrics['r2_per_joint'],
                'config': config
            }, save_path)

            logger.info(f"  ✓ 保存最佳模型 (R²={best_val_r2:.4f})")

            # # 检查是否达到目标
            # if best_val_r2 >= 0.95:
            #     j0_r2 = val_metrics['r2_per_joint'][0]
            #     j1_r2 = val_metrics['r2_per_joint'][1]
            #     logger.info(f"\n🎉 达到目标R²≥0.95!")
            #     logger.info(f"  J0: {j0_r2:.4f}, J1: {j1_r2:.4f}")
            #     break

        # 早停
        if epoch + 1 - best_epoch > 50:
            logger.info(f"\n早停: {epoch+1 - best_epoch} epochs无改进")
            break

    logger.info("\n" + "="*70)
    logger.info("训练完成")
    logger.info("="*70)
    logger.info(f"最佳验证R²: {best_val_r2:.4f} (Epoch {best_epoch})")


if __name__ == "__main__":
    main()
