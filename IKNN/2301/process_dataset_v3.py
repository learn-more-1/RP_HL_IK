#!/usr/bin/env python3
"""使用FreeFlyer模型计算末端位姿"""

import numpy as np
import pinocchio as pin
from multiprocessing import Pool, cpu_count
import argparse
from tqdm import tqdm
import warnings
import os

warnings.filterwarnings('ignore')
os.environ['PINOCCHIO_VERBOSE'] = '0'

_pinocchio_model = None
_pinocchio_data = None
_joint_ids = []
_wrist_frame_id = None


def init_model(urdf_path):
    global _pinocchio_model, _pinocchio_data, _joint_ids, _wrist_frame_id
    _pinocchio_model = pin.buildModelFromUrdf(urdf_path)
    _pinocchio_data = _pinocchio_model.createData()

    joint_names = [
        'left_shoulder_pitch_joint',
        'left_shoulder_roll_joint',
        'left_shoulder_yaw_joint',
        'left_elbow_joint',
        'left_wrist_roll_joint',
        'left_wrist_pitch_joint',
        'left_wrist_yaw_joint'
    ]

    _joint_ids = []
    for name in joint_names:
        joint_id = _pinocchio_model.getJointId(name)
        if joint_id < _pinocchio_model.njoints:
            _joint_ids.append(joint_id)

    wrist_link = "left_wrist_yaw_link"
    _wrist_frame_id = _pinocchio_model.getFrameId(wrist_link)
    
    print(f"  Model DOF: {_pinocchio_model.nq}")
    print(f"  Joints: {len(_joint_ids)}")
    print(f"  Wrist frame: {wrist_link} (ID: {_wrist_frame_id})")


def compute_fk(joint_angles):
    q = np.zeros(_pinocchio_model.nq)
    for jid, angle in zip(_joint_ids, joint_angles):
        q[jid] = angle
    pin.framesForwardKinematics(_pinocchio_model, _pinocchio_data, q)
    wrist_pose = _pinocchio_data.oMf[_wrist_frame_id]
    position = wrist_pose.translation
    rotation_matrix = wrist_pose.rotation
    quaternion = pin.Quaternion(rotation_matrix)
    quat_coeffs = quaternion.coeffs()
    result = np.concatenate([position, quat_coeffs])
    return result


def process_chunk(args):
    data_chunk, _, start_idx = args
    results = []
    for i in range(len(data_chunk)):
        pose = compute_fk(data_chunk[i])
        results.append(pose)
    return np.array(results), start_idx


def main():
    parser = argparse.ArgumentParser(description='使用FreeFlyer模型计算末端位姿')
    parser.add_argument('--input', '-i',
                       default='/data0/wwb_data/ygx_data/data_ygx_pose+dof/GRAB_training_data.npz',
                       help='输入数据文件路径')
    parser.add_argument('--output', '-o',
                       default='/home/bonuli/IKNN/2301/GRAB_training_data_ee_v3.npz',
                       help='输出数据文件路径')
    parser.add_argument('--urdf',
                       default='/home/bonuli/xr_teleoperate/assets/g1/g1_body29_hand14.urdf',
                       help='URDF模型文件路径')
    parser.add_argument('--num_workers', '-n',
                       type=int,
                       default=32,
                       help='工作进程数')
    parser.add_argument('--chunk_size',
                       type=int,
                       default=5000,
                       help='每个数据块的大小')

    args = parser.parse_args()

    if args.num_workers is None:
        num_workers = cpu_count()
    else:
        num_workers = args.num_workers

    print(f"Using {num_workers} worker processes")
    print(f"Loading data from {args.input}...")

    data = np.load(args.input)
    print(f"Available keys in npz: {list(data.keys())}")

    if 'y' not in data:
        raise ValueError("Input file must contain 'y' key")

    y = data['y']
    print(f"Data shape: {y.shape}")

    joint_angles = y[:, -7:]
    print(f"Joint angles shape: {joint_angles.shape}")

    print("\nInitializing Pinocchio model...")
    init_model(args.urdf)

    print("\nTesting with first sample...")
    test_pose = compute_fk(joint_angles[0])
    print(f"Sample result - Position: {test_pose[:3]}")
    print(f"Sample result - Quaternion: {test_pose[3:]}")

    num_samples = len(joint_angles)
    print(f"\nComputing end effector poses for {num_samples} samples...")

    chunks = []
    for i in range(0, num_samples, args.chunk_size):
        chunk = joint_angles[i:i+args.chunk_size]
        chunks.append((chunk, args.urdf, i))

    print(f"Split into {len(chunks)} chunks")

    results = np.zeros((num_samples, 7))

    with Pool(processes=num_workers) as pool:
        with tqdm(total=num_samples, desc="Processing", unit="samples") as pbar:
            for chunk_results, start_idx in pool.imap_unordered(process_chunk, chunks):
                end_idx = start_idx + len(chunk_results)
                results[start_idx:end_idx] = chunk_results
                pbar.update(len(chunk_results))

    print("\nComputation complete!")
    print(f"Results shape: {results.shape}")

    print(f"\nPosition statistics:")
    print(f"  Mean: {np.mean(results[:, :3], axis=0)}")
    print(f"  Std:  {np.std(results[:, :3], axis=0)}")

    print(f"\nSaving results to {args.output}...")

    output_data = dict(data)
    output_data['end_effector_poses'] = results

    np.savez_compressed(args.output, **output_data)

    print(f"Done! Saved to {args.output}")
    print(f"Added 'end_effector_poses' key with shape {results.shape}")


if __name__ == '__main__':
    main()
