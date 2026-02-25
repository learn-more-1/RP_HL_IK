#!/usr/bin/env python3
"""
GRAB数据格式转换脚本

将ee_v3和ik_v4数据转换为训练格式：
- 输入：end_effector_poses (7维), ik_solutions (7维), exact_joints (7维)
- 输出：training_data (21维) = [位姿(7), 粗解(7), 精确(7)]

与ACCAD_CMU_training_data_21d.npz格式一致
"""

import numpy as np
import argparse


def convert_grab_to_training_format(
    ee_file: str,
    ik_file: str,
    output_file: str
):
    """
    转换GRAB数据到训练格式

    Args:
        ee_file: ee_v3文件路径 (包含end_effector_poses)
        ik_file: ik_v4文件路径 (包含ik_solutions和y)
        output_file: 输出文件路径
    """

    print("="*70)
    print("GRAB数据格式转换")
    print("="*70)

    # 1. 加载ee_v3文件
    print(f"\n[1/4] 加载ee文件: {ee_file}")
    ee_data = np.load(ee_file)
    print(f"  可用keys: {list(ee_data.keys())}")

    if 'end_effector_poses' not in ee_data:
        raise ValueError(f"ee_file中未找到'end_effector_poses'")

    end_effector_poses = ee_data['end_effector_poses'].astype(np.float32)
    num_samples = end_effector_poses.shape[0]
    print(f"  end_effector_poses shape: {end_effector_poses.shape}")
    print(f"  样本数: {num_samples:,}")

    # 2. 加载ik_v4文件
    print(f"\n[2/4] 加载ik文件: {ik_file}")
    ik_data = np.load(ik_file)
    print(f"  可用keys: {list(ik_data.keys())}")

    if 'ik_solutions' not in ik_data:
        raise ValueError(f"ik_file中未找到'ik_solutions'")
    if 'y' not in ik_data:
        raise ValueError(f"ik_file中未找到'y'")

    ik_solutions = ik_data['ik_solutions'].astype(np.float32)
    y_data = ik_data['y'].astype(np.float32)

    print(f"  ik_solutions shape: {ik_solutions.shape}")
    print(f"  y shape: {y_data.shape}")

    # y[:, 7:] 是精确关节角度
    exact_joints = y_data[:, 7:].astype(np.float32)
    print(f"  exact_joints (y[:, 7:]) shape: {exact_joints.shape}")

    # 3. 验证数据一致性
    print(f"\n[3/4] 验证数据一致性...")

    if end_effector_poses.shape[0] != ik_solutions.shape[0]:
        raise ValueError(f"样本数不匹配: ee={end_effector_poses.shape[0]}, ik={ik_solutions.shape[0]}")

    if end_effector_poses.shape[0] != exact_joints.shape[0]:
        raise ValueError(f"样本数不匹配: ee={end_effector_poses.shape[0]}, exact={exact_joints.shape[0]}")

    if end_effector_poses.shape[1] != 7:
        raise ValueError(f"end_effector_poses维度错误: {end_effector_poses.shape[1]}")

    if ik_solutions.shape[1] != 7:
        raise ValueError(f"ik_solutions维度错误: {ik_solutions.shape[1]}")

    if exact_joints.shape[1] != 7:
        raise ValueError(f"exact_joints维度错误: {exact_joints.shape[1]}")

    print("  ✓ 样本数一致")
    print("  ✓ 维度正确")

    # 4. 合并为21维数据
    print(f"\n[4/4] 合并数据...")

    # training_data: (N, 21) = [位姿(7), 粗解(7), 精确(7)]
    training_data = np.concatenate([
        end_effector_poses,  # 0:7   - 位姿
        ik_solutions,        # 7:14  - 粗解IK
        exact_joints         # 14:21 - 精确解
    ], axis=1).astype(np.float32)

    print(f"  training_data shape: {training_data.shape}")

    # 打印统计信息
    print(f"\n数据统计:")
    print(f"  位姿范围: [{training_data[:, 0:7].min():.3f}, {training_data[:, 0:7].max():.3f}]")
    print(f"  粗解范围: [{training_data[:, 7:14].min():.3f}, {training_data[:, 7:14].max():.3f}]")
    print(f"  精确范围: [{training_data[:, 14:21].min():.3f}, {training_data[:, 14:21].max():.3f}]")

    # 打印第一个样本
    print(f"\n第一个样本:")
    print(f"  位姿: {training_data[0, 0:7]}")
    print(f"  粗解: {training_data[0, 7:14]}")
    print(f"  精确: {training_data[0, 14:21]}")

    # 5. 保存
    print(f"\n保存到: {output_file}")
    np.savez_compressed(
        output_file,
        training_data=training_data
    )

    # 验证保存
    test_data = np.load(output_file)
    assert test_data['training_data'].shape == (num_samples, 21)
    print("  ✓ 保存验证成功")

    print(f"\n{'='*70}")
    print(f"转换完成!")
    print(f"  输出文件: {output_file}")
    print(f"  样本数: {num_samples:,}")
    print(f"  格式: training_data (N, 21) = [位姿(7), 粗解(7), 精确(7)]")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description='GRAB数据格式转换')
    parser.add_argument('--ee_file',
                       default='/home/bonuli/IKNN/2301/GRAB_training_data_ee_v3.npz',
                       help='ee_v3文件路径')
    parser.add_argument('--ik_file',
                       default='/home/bonuli/IKNN/2301/GRAB_training_data_ik_v4.npz',
                       help='ik_v4文件路径')
    parser.add_argument('--output', '-o',
                       default='/home/bonuli/IKNN/2301/GRAB_training_data_21d.npz',
                       help='输出文件路径')

    args = parser.parse_args()

    convert_grab_to_training_format(
        ee_file=args.ee_file,
        ik_file=args.ik_file,
        output_file=args.output
    )


if __name__ == '__main__':
    main()
