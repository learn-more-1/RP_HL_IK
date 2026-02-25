"""
泛化性测试脚本

用于在新的测试数据集上评估训练好的模型性能

测试数据集格式应与训练数据一致:
- training_data: (N, 21) - [位姿(7), 粗解(7), 精确(7)]
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sys
import logging

sys.path.insert(0, '/home/bonuli/IKNN/2202')

from train_hybrid_model import HybridIKModel, WeightedMSELoss, Config

logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    force=True
)
logger = logging.getLogger(__name__)


class TestIKDataset(Dataset):
    """
    测试数据集加载器

    数据格式（与训练数据一致）:
    - training_data: (N, 21) - [位姿(7), 粗解(7), 精确(7)]
    """

    def __init__(self, data_path, num_samples=None, seed=42):
        """
        Args:
            data_path: 数据路径
            num_samples: 随机采样数量，None表示使用全部数据
            seed: 随机种子
        """
        super().__init__()

        logger.info(f"加载测试数据集: {data_path}")
        data = np.load(data_path)

        # 支持新格式
        if 'training_data' in data:
            training_data = data['training_data'].astype(np.float32)
            total_samples = training_data.shape[0]

            # 随机采样
            if num_samples is not None and num_samples < total_samples:
                rng = np.random.default_rng(seed)
                indices = rng.choice(total_samples, size=num_samples, replace=False)
                indices = np.sort(indices)  # 保持顺序
                self.training_data = training_data[indices]
                logger.info(f"随机采样: {num_samples}/{total_samples} (seed={seed})")
            else:
                self.training_data = training_data

            self.num_samples = self.training_data.shape[0]

            # 分离各部分
            self.target_poses = self.training_data[:, 0:7]    # 位姿
            self.coarse_joints = self.training_data[:, 7:14]   # 粗解IK
            self.true_joints = self.training_data[:, 14:21]    # 精确解

            logger.info(f"使用新格式: training_data (N, 21)")
        else:
            raise ValueError(f"不支持的数据格式，可用keys: {list(data.keys())}")

        logger.info(f"  样本数: {self.num_samples}")
        logger.info(f"  位姿范围: min={self.target_poses.min():.3f}, max={self.target_poses.max():.3f}")
        logger.info(f"  粗解范围: min={self.coarse_joints.min():.3f}, max={self.coarse_joints.max():.3f}")
        logger.info(f"  精确范围: min={self.true_joints.min():.3f}, max={self.true_joints.max():.3f}")

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        target_pose = self.target_poses[idx]
        coarse_joint = self.coarse_joints[idx]
        true_joint = self.true_joints[idx]

        # 构建输入: 21维 [位姿(7), 精确(7), 粗解(7)]
        # KGALightOptimized的forward取 q_rough = x[:, 14:21]
        x = np.concatenate([target_pose, true_joint, coarse_joint], axis=0).astype(np.float32)
        y = true_joint.astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


def compute_r2_per_joint(q_pred, q_true):
    """计算每个关节的R²"""
    r2_per_joint = []
    for j in range(q_pred.shape[1]):
        ss_res = torch.sum((q_true[:, j] - q_pred[:, j]) ** 2)
        ss_tot = torch.sum((q_true[:, j] - q_true[:, j].mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)
        r2_per_joint.append(r2.item())
    return r2_per_joint


def compute_position_errors(q_pred, q_true, fk_solver):
    """
    计算末端位置误差（使用FK）

    Returns:
        pos_errors: numpy array (N,) 位置误差（米）
        pos_stats: dict 统计信息
    """
    if fk_solver is None:
        return None, None

    try:
        # 批量计算FK
        pred_positions = fk_solver.forward(q_pred)  # (N, 3)
        true_positions = fk_solver.forward(q_true)   # (N, 3)

        # 计算误差
        pos_errors = torch.norm(pred_positions - true_positions, dim=1)  # (N,)

        pos_stats = {
            'mean': pos_errors.mean().item(),
            'std': pos_errors.std().item(),
            'median': pos_errors.median().item(),
            'max': pos_errors.max().item(),
            'p95': torch.quantile(pos_errors, 0.95).item(),
            'p99': torch.quantile(pos_errors, 0.99).item(),
        }

        return pos_errors.cpu().numpy(), pos_stats
    except Exception as e:
        logger.warning(f"FK计算失败: {e}")
        return None, None


def test_generalization(
    test_data_path,
    model_path="/home/bonuli/IKNN/2202/kga_hybrid.pth",
    urdf_path="/home/bonuli/xr_teleoperate/assets/g1/g1_body29_hand14.urdf",
    batch_size=1024,
    device_id=1,
    num_samples=None
):
    """
    测试模型在数据集上的泛化性能

    Args:
        test_data_path: 测试数据集路径
        model_path: 训练好的模型路径
        urdf_path: URDF文件路径（用于FK验证）
        batch_size: 批量大小
        device_id: GPU设备ID
        num_samples: 随机采样数量，None表示使用全部数据
    """

    print("="*70, flush=True)
    print("泛化性测试", flush=True)
    print("="*70, flush=True)

    device = torch.device(f"cuda:{device_id}" if torch.cuda.is_available() else "cpu")
    print(f"\n设备: {device}", flush=True)
    print(f"模型: {model_path}", flush=True)
    print(f"测试数据: {test_data_path}", flush=True)
    if num_samples is not None:
        print(f"采样数量: {num_samples}", flush=True)

    # 1. 加载模型
    print("\n[1/6] 加载模型...", flush=True)
    model = HybridIKModel(
        pose_dim=7,
        d_model=128,
        dropout=0.1
    )

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()

    train_r2 = checkpoint.get('best_val_r2', 0)
    train_r2_per_joint = checkpoint.get('r2_per_joint', [0]*7)

    print(f"    模型已加载", flush=True)
    print(f"    训练集最佳R²: {train_r2:.4f}", flush=True)

    # 2. 加载测试数据
    print("\n[2/6] 加载测试数据...", flush=True)
    dataset = TestIKDataset(test_data_path, num_samples=num_samples)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False
    )

    print(f"    测试样本数: {len(dataset):,}", flush=True)

    # 3. 加载FK求解器
    print("\n[3/6] 加载FK求解器...", flush=True)
    fk_solver = None
    try:
        from pinocchio_fk import PinocchioFK
        fk_solver = PinocchioFK(urdf_path)
        print(f"    FK求解器已加载", flush=True)
    except Exception as e:
        print(f"    FK求解器加载失败: {e}", flush=True)

    # 4. 运行测试
    print("\n[4/6] 运行测试...", flush=True)

    all_q_pred = []
    all_q_true = []
    total_loss = 0.0

    # 损失权重
    joint_weights = torch.tensor([5.0, 6.0, 1.0, 1.0, 1.0, 1.0, 1.0]).to(device)
    mse_loss = WeightedMSELoss(weights=joint_weights).to(device)

    num_batches = len(dataloader)
    for batch_idx, (batch_x, batch_y) in enumerate(dataloader):
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        # 前向传播
        q_pred = model(batch_x)

        # 计算损失
        loss = mse_loss(q_pred, batch_y)
        total_loss += loss.item() * batch_x.shape[0]

        all_q_pred.append(q_pred.detach().cpu())
        all_q_true.append(batch_y.detach().cpu())

        # 清理GPU内存
        del batch_x, batch_y, q_pred, loss
        torch.cuda.empty_cache()

        if (batch_idx + 1) % 100 == 0:
            print(f"    进度: {batch_idx + 1}/{num_batches} batches", flush=True)

    # 5. 计算指标
    print("\n[5/6] 计算评估指标...", flush=True)

    q_pred = torch.cat(all_q_pred, dim=0)  # (N, 7)
    q_true = torch.cat(all_q_true, dim=0)  # (N, 7)

    # 整体R²
    ss_res = torch.sum((q_true - q_pred) ** 2)
    ss_tot = torch.sum((q_true - q_true.mean()) ** 2)
    overall_r2 = 1 - ss_res / (ss_tot + 1e-8)

    # 每个关节的R²
    r2_per_joint = compute_r2_per_joint(q_pred, q_true)

    # RMSE per joint
    rmse_per_joint = torch.sqrt(torch.mean((q_true - q_pred) ** 2, dim=0))
    mae_per_joint = torch.mean(torch.abs(q_true - q_pred), dim=0)

    # 位置误差
    pos_errors, pos_stats = compute_position_errors(q_pred, q_true, fk_solver)

    # 平均损失
    avg_loss = total_loss / len(dataset)

    # 6. 输出结果
    print("\n[6/6] 测试结果:", flush=True)
    print("="*70, flush=True)

    print(f"\n{'指标':<20s} {'值':>15s}", flush=True)
    print(f"{'-'*35}", flush=True)
    print(f"{'样本数':<20s} {len(dataset):>15,}", flush=True)
    print(f"{'整体R²':<20s} {overall_r2:>15.4f}", flush=True)
    print(f"{'平均损失':<20s} {avg_loss:>15.6f}", flush=True)

    print(f"\n各关节R²:", flush=True)
    joint_names = ['J0(Sh.Pitch)', 'J1(Sh.Roll)', 'J2(Sh.Yaw)', 'J3(Elbow)',
                   'J4(Wr.Roll)', 'J5(Wr.Pitch)', 'J6(Wr.Yaw)']
    for i, (name, r2) in enumerate(zip(joint_names, r2_per_joint)):
        print(f"  {name:12s}: R²={r2:>7.4f}", flush=True)

    print(f"\n各关节RMSE (弧度):", flush=True)
    for i, (name, rmse) in enumerate(zip(joint_names, rmse_per_joint)):
        print(f"  {name:12s}: {rmse:>7.4f}", flush=True)

    print(f"\n各关节MAE (度):", flush=True)
    for i, (name, mae) in enumerate(zip(joint_names, mae_per_joint)):
        print(f"  {name:12s}: {mae * 180 / np.pi:>7.4f}", flush=True)

    if pos_stats is not None:
        print(f"\n末端位置误差统计:", flush=True)
        print(f"  平均: {pos_stats['mean']*1000:>10.4f} mm", flush=True)
        print(f"  标准差: {pos_stats['std']*1000:>10.4f} mm", flush=True)
        print(f"  中位数: {pos_stats['median']*1000:>10.4f} mm", flush=True)
        print(f"  最大: {pos_stats['max']*1000:>10.4f} mm", flush=True)
        print(f"  95分位: {pos_stats['p95']*1000:>10.4f} mm", flush=True)
        print(f"  99分位: {pos_stats['p99']*1000:>10.4f} mm", flush=True)

    # 与训练集对比
    print(f"\n{'='*70}", flush=True)
    print("与训练集对比:", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"{'数据集':<15s} {'R²':>10s} {'差异':>10s}", flush=True)
    print(f"{'-'*35}", flush=True)
    print(f"{'训练集':<15s} {train_r2:>10.4f} {'-':>10s}", flush=True)
    print(f"{'测试集':<15s} {overall_r2:>10.4f} {overall_r2-train_r2:>+10.4f}", flush=True)

    # R²差异
    r2_diff = overall_r2 - train_r2
    if r2_diff > -0.05:
        print(f"\n✓ 泛化性能{'良好' if r2_diff > 0 else '可接受'} (差异: {r2_diff:+.4f})", flush=True)
    else:
        print(f"\n⚠ 泛化性能下降较多 (差异: {r2_diff:+.4f})", flush=True)

    print(f"\n{'='*70}", flush=True)
    print("测试完成!", flush=True)
    print(f"{'='*70}", flush=True)

    return {
        'overall_r2': overall_r2.item(),
        'r2_per_joint': r2_per_joint,
        'rmse_per_joint': rmse_per_joint.detach().cpu().numpy(),
        'mae_per_joint_deg': (mae_per_joint * 180 / np.pi).detach().cpu().numpy(),
        'avg_loss': avg_loss,
        'pos_stats': pos_stats
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='模型泛化性测试')
    parser.add_argument('--test_data', '-t',
                       default="/home/bonuli/IKNN/2301/GRAB_training_data_21d.npz",
                       help='测试数据集路径')
    parser.add_argument('--model', '-m',
                       default="/home/bonuli/IKNN/2202/kga_hybrid.pth",
                       help='模型路径')
    parser.add_argument('--urdf',
                       default="/home/bonuli/xr_teleoperate/assets/g1/g1_body29_hand14.urdf",
                       help='URDF文件路径')
    parser.add_argument('--batch_size', '-b',
                       type=int,
                       default=1024,
                       help='批量大小')
    parser.add_argument('--device', '-d',
                       type=int,
                       default=1,
                       help='GPU设备ID')
    parser.add_argument('--num_samples', '-n',
                       type=int,
                       default=None,
                       help='随机采样数量（None表示全部数据）')

    args = parser.parse_args()

    test_generalization(
        test_data_path=args.test_data,
        model_path=args.model,
        urdf_path=args.urdf,
        batch_size=args.batch_size,
        device_id=args.device,
        num_samples=args.num_samples
    )
