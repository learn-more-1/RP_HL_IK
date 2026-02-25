#!/usr/bin/env python3
"""
使用DLS方法计算末端位姿对应的逆解
与训练时使用的配置完全一致

关键修正：
- 使用标准模型（无FreeFlyer），与process_dataset_v3.py和pinocchio_fk.py保持一致
- 使用left_wrist_yaw_link作为末端执行器
- 不使用reduced_robot，直接操作完整模型
"""

import numpy as np
import pinocchio as pin
from multiprocessing import Pool, cpu_count
import argparse
from tqdm import tqdm
import warnings
import os

warnings.filterwarnings('ignore')
os.environ['PINOCCHIO_VERBOSE'] = '0'


class DLSIKSolver:
    """阻尼最小二乘法(DLS)逆运动学求解器

    使用标准模型（无FreeFlyer），与训练时完全一致
    """

    def __init__(self, urdf_path: str, silent=False):
        # 使用标准模型（与process_dataset_v3.py和pinocchio_fk.py一致）
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()

        # 关节顺序（与训练数据一致）
        self.joint_names = [
            'left_shoulder_pitch_joint',
            'left_shoulder_roll_joint',
            'left_shoulder_yaw_joint',
            'left_elbow_joint',
            'left_wrist_roll_joint',
            'left_wrist_pitch_joint',
            'left_wrist_yaw_joint',
        ]

        # 获取关节ID
        self.joint_ids = []
        for name in self.joint_names:
            jid = self.model.getJointId(name)
            self.joint_ids.append(jid)

        # 末端执行器frame（与训练一致）
        self.ee_frame_name = 'left_wrist_yaw_link'
        self.ee_frame_id = self.model.getFrameId(self.ee_frame_name)

        if not silent:
            print(f"  Model DOF: nq={self.model.nq}, nv={self.model.nv}")
            print(f"  Joint IDs: {self.joint_ids}")
            print(f"  End effector: {self.ee_frame_name} (ID: {self.ee_frame_id})")

    def solve_ik(self, target_pose: np.ndarray, q_init: np.ndarray = None,
                 max_iterations: int = 100, damping: float = 0.005,
                 position_tol: float = 1e-3, rotation_tol: float = 1e-2) -> np.ndarray:
        """
        求解逆运动学

        Args:
            target_pose: 目标位姿 [x, y, z, qx, qy, qz, qw]
            q_init: 初始关节角度（7个关节），None表示使用零位
            max_iterations: 最大迭代次数
            damping: DLS阻尼系数
            position_tol: 位置收敛容差（米）
            rotation_tol: 旋转收敛容差（弧度）

        Returns:
            关节角度（7个）
        """
        # 初始化关节角度（零位配置）
        q = np.zeros(self.model.nq)

        # 设置初始值
        if q_init is not None:
            for jid, angle in zip(self.joint_ids, q_init):
                q[jid] = angle

        # 解析目标位姿
        target_pos = target_pose[:3]
        # quaternion: [qx, qy, qz, qw]
        target_quat = pin.Quaternion(target_pose[6], target_pose[3], target_pose[4], target_pose[5])
        target_rot = target_quat.toRotationMatrix()

        # 获取关节限位
        q_limit_min = []
        q_limit_max = []
        for jid in self.joint_ids:
            joint = self.model.joints[jid]
            idx_q = joint.idx_q
            if idx_q < len(self.model.lowerPositionLimit):
                q_limit_min.append(self.model.lowerPositionLimit[idx_q])
                q_limit_max.append(self.model.upperPositionLimit[idx_q])
            else:
                q_limit_min.append(-np.pi)
                q_limit_max.append(np.pi)

        q_limit_min = np.array(q_limit_min)
        q_limit_max = np.array(q_limit_max)

        alpha = 0.8  # 步长因子

        # DLS迭代
        for iteration in range(max_iterations):
            # 计算雅可比和当前末端位姿
            pin.computeJointJacobians(self.model, self.data, q)
            pin.framesForwardKinematics(self.model, self.data, q)

            current_ee = self.data.oMf[self.ee_frame_id]
            current_pos = current_ee.translation
            current_rot = current_ee.rotation

            # 计算误差
            pos_error = target_pos - current_pos
            rot_error = pin.log3(target_rot @ current_rot.T)

            pos_error_norm = np.linalg.norm(pos_error)
            rot_error_norm = np.linalg.norm(rot_error)

            # 检查收敛
            if pos_error_norm < position_tol and rot_error_norm < rotation_tol:
                break

            error = np.concatenate([pos_error, rot_error])

            # 获取末端执行器雅可比矩阵
            J_full = pin.getFrameJacobian(
                self.model,
                self.data,
                self.ee_frame_id,
                pin.LOCAL_WORLD_ALIGNED
            )

            # 提取左臂关节对应的雅可比列
            J = J_full[:, self.joint_ids]

            # DLS求解: (J^T J + λ²I) dq = J^T error
            try:
                JtJ = J.T @ J
                damping_matrix = (damping ** 2) * np.eye(J.shape[1])
                dq = np.linalg.solve(JtJ + damping_matrix, J.T @ error)
            except np.linalg.LinAlgError:
                # 如果矩阵奇异，使用伪逆
                dq = np.linalg.pinv(J) @ error

            # 更新关节角度
            q_arm_new = np.array([q[jid] for jid in self.joint_ids]) + alpha * dq
            q_arm_new = np.clip(q_arm_new, q_limit_min, q_limit_max)

            # 应用到完整配置
            for jid, angle in zip(self.joint_ids, q_arm_new):
                q[jid] = angle

        # 提取左臂关节角度
        result = np.array([q[jid] for jid in self.joint_ids])
        return result


def process_chunk(args):
    """处理数据块（用于多进程）"""
    ee_poses_chunk, urdf_path, start_idx, init_joints_chunk = args
    solver = DLSIKSolver(urdf_path, silent=True)

    results = []
    for i in range(len(ee_poses_chunk)):
        target_pose = ee_poses_chunk[i]
        q_init = init_joints_chunk[i] if init_joints_chunk is not None else None
        joint_angles = solver.solve_ik(target_pose, q_init)
        results.append(joint_angles)

    return np.array(results), start_idx


def main():
    parser = argparse.ArgumentParser(description='使用DLS方法计算逆解（标准模型版本）')
    parser.add_argument('--input', '-i',
                       default='/home/bonuli/IKNN/2301/GRAB_training_data_ee_v3.npz',
                       help='输入数据文件路径')
    parser.add_argument('--output', '-o',
                       default='GRAB_training_data_ik_v4.npz',
                       help='输出数据文件路径')
    parser.add_argument('--urdf',
                       default='/home/bonuli/xr_teleoperate/assets/g1/g1_body29_hand14.urdf',
                       help='URDF模型文件路径')
    parser.add_argument('--num_workers', '-n',
                       type=int,
                       default=40,
                       help='工作进程数')
    parser.add_argument('--chunk_size',
                       type=int,
                       default=1000,
                       help='每个数据块的大小')
    parser.add_argument('--max_iterations',
                       type=int,
                       default=100,
                       help='DLS最大迭代次数')
    parser.add_argument('--damping',
                       type=float,
                       default=0.005,
                       help='DLS阻尼系数')
    parser.add_argument('--use_original_init',
                       action='store_true',
                       help='使用原始关节角度作为初始化')

    args = parser.parse_args()

    if args.num_workers is None:
        num_workers = cpu_count()
    else:
        num_workers = args.num_workers

    print(f"Using {num_workers} worker processes")
    print(f"Loading data from {args.input}...")

    data = np.load(args.input)
    print(f"Available keys in npz: {list(data.keys())}")

    if 'end_effector_poses' not in data:
        raise ValueError("Input file must contain 'end_effector_poses' key")

    ee_poses = data['end_effector_poses']
    print(f"End effector poses shape: {ee_poses.shape}")

    init_joints = None
    if args.use_original_init and 'y' in data:
        init_joints = data['y'][:, -7:]
        print(f"Using original joint angles as initialization")

    print("\nInitializing DLS IK solver (standard model, matching training)...")
    solver = DLSIKSolver(args.urdf)

    print("\nTesting with first sample...")
    q_init = init_joints[0] if init_joints is not None else None

    test_solution = solver.solve_ik(ee_poses[0], q_init,
                                    max_iterations=args.max_iterations,
                                    damping=args.damping)
    print(f"Test solution: {test_solution}")
    if init_joints is not None:
        print(f"Original: {init_joints[0]}")

    # 验证解的正确性
    q_test = np.zeros(solver.model.nq)
    for jid, angle in zip(solver.joint_ids, test_solution):
        q_test[jid] = angle
    pin.framesForwardKinematics(solver.model, solver.data, q_test)
    ee_test = solver.data.oMf[solver.ee_frame_id]
    pos_error = np.linalg.norm(ee_poses[0][:3] - ee_test.translation)
    print(f"Position error: {pos_error*1000:.4f} mm")

    num_samples = len(ee_poses)
    print(f"\nComputing IK solutions for {num_samples} samples...")

    chunks = []
    for i in range(0, num_samples, args.chunk_size):
        chunk = ee_poses[i:i+args.chunk_size]
        init_chunk = init_joints[i:i+args.chunk_size] if init_joints is not None else None
        chunks.append((chunk, args.urdf, i, init_chunk))

    print(f"Split into {len(chunks)} chunks")

    results = np.zeros((num_samples, 7))

    with Pool(processes=num_workers) as pool:
        with tqdm(total=num_samples, desc="Solving IK", unit="samples") as pbar:
            for chunk_results, start_idx in pool.imap_unordered(process_chunk, chunks):
                end_idx = start_idx + len(chunk_results)
                results[start_idx:end_idx] = chunk_results
                pbar.update(len(chunk_results))

    print("\nComputation complete!")
    print(f"IK solutions shape: {results.shape}")

    if init_joints is not None:
        diff = np.abs(results - init_joints)
        print(f"\nDifference from original joints:")
        print(f"  RMS error: {np.sqrt(np.mean(diff**2)):.6f} rad")

    print(f"\nSaving results to {args.output}...")

    output_data = dict(data)
    output_data['ik_solutions'] = results

    np.savez_compressed(args.output, **output_data)

    print(f"Done! Saved to {args.output}")
    print(f"\nNote: This script uses standard model (no FreeFlyer) to match training configuration.")


if __name__ == '__main__':
    main()
