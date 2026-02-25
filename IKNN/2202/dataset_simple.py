"""
简单数据集加载器
支持新的21维数据格式

数据格式:
- training_data: (N, 21) - [位姿(7), 粗解(7), 精确(7)]

模型输入: 21维 [位姿(7), 粗解(7), 精确(7)]
模型输出: 7维精确角度
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import logging


class SimpleIKDataset(Dataset):
    """
    简单IK数据集

    数据格式：
    - training_data: (N, 21) - [位姿(7), 粗解(7), 精确(7)]

    返回：
        x: (21,) - [位姿(7), 粗解(7), 精确(7)]
        y: (7,) - 精确角度
    """

    def __init__(self, data_path, use_augmentation=False):
        """
        Args:
            data_path: 数据集路径
            use_augmentation: 是否使用数据增强
        """
        super().__init__()
        self.data_path = data_path
        self.use_augmentation = use_augmentation

        # 加载数据
        logging.info(f"加载数据集: {data_path}")
        data = np.load(data_path, allow_pickle=True)

        # 支持新旧格式
        if 'training_data' in data:
            # 新格式: (N, 21)
            self.training_data = data['training_data'].astype(np.float32)
            self.num_samples = self.training_data.shape[0]

            # 提取各部分
            self.target_poses = self.training_data[:, 0:7]    # 位姿
            self.coarse_joints = self.training_data[:, 7:14]  # 粗解IK
            self.true_joints = self.training_data[:, 14:21]   # 精确解

            logging.info(f"使用新格式: training_data (N, 21)")
        elif 'target_poses' in data:
            # 旧格式: 独立数组
            self.target_poses = data['target_poses'].astype(np.float32)
            self.coarse_joints = data['coarse_joints'].astype(np.float32)
            true_joints_raw = data['true_joints'].astype(np.float32)

            # 如果是14维，取后7维
            if true_joints_raw.shape[1] == 14:
                self.true_joints = true_joints_raw[:, 7:].astype(np.float32)
            else:
                self.true_joints = true_joints_raw

            self.num_samples = self.target_poses.shape[0]
            logging.info(f"使用旧格式: 独立数组")
        else:
            raise ValueError(f"不支持的数据格式，可用keys: {list(data.keys())}")

        logging.info(f"  样本数: {self.num_samples}")
        logging.info(f"  位姿范围: min={self.target_poses.min():.3f}, max={self.target_poses.max():.3f}")
        logging.info(f"  粗解范围: min={self.coarse_joints.min():.3f}, max={self.coarse_joints.max():.3f}")
        logging.info(f"  精确范围: min={self.true_joints.min():.3f}, max={self.true_joints.max():.3f}")

        # 计算统计信息用于归一化
        self.pose_mean = self.target_poses.mean(axis=0)
        self.pose_std = self.target_poses.std(axis=0) + 1e-8
        self.joint_mean = self.true_joints.mean(axis=0)
        self.joint_std = self.true_joints.std(axis=0) + 1e-8

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        """
        返回:
            x: (21,) - [位姿(7), 粗解(7), 精确(7)]
            y: (7,) - 精确角度
        """
        target_pose = self.target_poses[idx].copy()  # (7,)
        true_joint = self.true_joints[idx].copy()    # (7,)
        coarse_joint = self.coarse_joints[idx].copy()  # (7,)

        # 数据增强（可选）
        if self.use_augmentation and np.random.rand() < 0.3:
            # 添加高斯噪声
            noise = np.random.normal(0, 0.01, target_pose.shape).astype(np.float32)
            target_pose = target_pose + 0.05 * noise
            coarse_joint = coarse_joint + 0.05 * noise

        # 构建输入: 21维 [位姿(7), 精确(7), 粗解(7)]
        # 注意：KGALightOptimized的forward取 q_rough = x[:, 14:21]
        # 所以粗解必须放在14:21位置
        x = np.concatenate([target_pose, true_joint, coarse_joint], axis=0).astype(np.float32)
        y = true_joint.astype(np.float32)

        return torch.from_numpy(x), torch.from_numpy(y)


def create_simple_dataloaders(data_path, config, train_augmentation=False):
    """
    创建简单数据加载器

    Args:
        data_path: 数据集路径
        config: 配置对象
        train_augmentation: 训练集是否使用数据增强

    Returns:
        train_loader, val_loader, stats
    """
    # 创建训练集
    train_dataset = SimpleIKDataset(
        data_path,
        use_augmentation=train_augmentation
    )

    # 创建验证集
    val_dataset = SimpleIKDataset(
        data_path,
        use_augmentation=False
    )

    # 分割训练集和验证集
    from torch.utils.data import random_split

    total = len(train_dataset)
    train_size = int(0.9 * total)
    val_size = total - train_size

    torch.manual_seed(42)

    train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])

    # 创建DataLoader
    num_workers = getattr(config, 'num_workers', 4)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(num_workers > 0)  # 只有多进程时才用pin_memory
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(num_workers > 0)
    )

    logging.info(f"训练集样本数: {train_size}")
    logging.info(f"验证集样本数: {val_size}")
    logging.info(f"训练集数据增强: {train_augmentation}")

    # 返回数据集统计信息
    stats = {
        'pose_mean': train_dataset.dataset.pose_mean,
        'pose_std': train_dataset.dataset.pose_std,
        'joint_mean': train_dataset.dataset.joint_mean,
        'joint_std': train_dataset.dataset.joint_std,
    }

    return train_loader, val_loader, stats


# 测试代码
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    class Config:
        batch_size = 32
        num_workers = 4

    config = Config()

    # 测试新格式
    data_path = "/home/bonuli/IKNN/2301/ACCAD_CMU_training_data_21d.npz"

    try:
        train_loader, val_loader, stats = create_simple_dataloaders(data_path, config, train_augmentation=False)

        # 测试一个batch
        for x, y in train_loader:
            print(f"x shape: {x.shape}")  # [batch, 21]
            print(f"y shape: {y.shape}")  # [batch, 7]
            print(f"x[0] 位姿: {x[0, 0:7]}")
            print(f"x[0] 粗解: {x[0, 7:14]}")
            print(f"x[0] 精确: {x[0, 14:21]}")
            print(f"y[0]: {y[0]}")
            print(f"pose_mean: {stats['pose_mean']}")
            print(f"joint_mean: {stats['joint_mean']}")
            break
    except Exception as e:
        print(f"测试失败: {e}")
        import traceback
        traceback.print_exc()
