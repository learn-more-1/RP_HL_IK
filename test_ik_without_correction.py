#!/usr/bin/env python3
"""
测试移除坐标系修正后的IK求解器
"""

import numpy as np
import sys
import logging
logging.basicConfig(level=logging.WARNING)

sys.path.append('/home/wsy/xr_teleoperate')

from teleop.robot_control.robot_ik_fast import G1_29_ArmIK

print("=" * 70)
print("测试IK求解器（无坐标系修正）")
print("=" * 70)

# 初始化IK求解器
arm_ik = G1_29_ArmIK(Unit_Test=True, Visualization=False)

# 测试目标位姿（在训练数据范围内）
test_targets = [
    {
        "name": "训练数据均值附近",
        "left_pos": [0.114, 0.164, 0.013],
        "right_pos": [0.114, -0.164, 0.013]
    },
    {
        "name": "训练数据范围内",
        "left_pos": [0.0, 0.2, 0.1],
        "right_pos": [0.0, -0.2, 0.1]
    },
    {
        "name": "接近训练数据边界",
        "left_pos": [0.18, 0.3, 0.25],
        "right_pos": [0.18, -0.3, 0.25]
    }
]

print("\n训练数据范围:")
print("  X: [-0.200, 0.200]")
print("  Y: [-0.143, 0.421]")
print("  Z: [-0.080, 0.295]")

current_q = np.zeros(arm_ik.reduced_robot.model.nq)

for i, target in enumerate(test_targets):
    print(f"\n测试 {i+1}: {target['name']}")

    # 构建目标位姿
    left_wrist_pose = np.eye(4)
    left_wrist_pose[:3, 3] = target['left_pos']

    right_wrist_pose = np.eye(4)
    right_wrist_pose[:3, 3] = target['right_pos']

    # 检查是否在训练范围内
    left_pos = np.array(target['left_pos'])
    in_range = (
        -0.200 <= left_pos[0] <= 0.200 and
        -0.143 <= left_pos[1] <= 0.421 and
        -0.080 <= left_pos[2] <= 0.295
    )

    status = "✓" if in_range else "⚠"
    print(f"  左手位置: {left_pos} {status}")

    # 调用IK
    try:
        sol_q, sol_tauff = arm_ik.solve_ik_fast(
            left_wrist_pose,
            right_wrist_pose,
            current_q,
            None
        )

        if sol_q is not None:
            print(f"  ✓ IK求解成功")
            print(f"    腰部: [{sol_q[0]:.3f}, {sol_q[1]:.3f}, {sol_q[2]:.3f}]")
            print(f"    左臂: [{sol_q[3]:.3f}, {sol_q[4]:.3f}, {sol_q[5]:.3f}, ...]")
            current_q = sol_q.copy()
        else:
            print(f"  ✗ IK求解返回None")
    except Exception as e:
        print(f"  ✗ IK求解出错: {e}")

print("\n" + "=" * 70)
print("测试完成")
print("=" * 70)
