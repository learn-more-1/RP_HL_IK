#!/usr/bin/env python3
"""
调试VR模式IK求解器 - 显示详细信息并减少日志输出
"""

import numpy as np
import pinocchio as pin
import time
import sys
import logging
sys.path.append('/home/wsy/xr_teleoperate')

# 只显示WARNING及以上级别的日志
logging.basicConfig(
    level=logging.WARNING,
    format='%(levelname)s: %(message)s'
)

from teleop.robot_control.robot_ik_fast import G1_29_ArmIK

def main():
    print("=" * 70)
    print("调试VR模式IK求解器")
    print("=" * 70)

    # 初始化IK求解器
    arm_ik = G1_29_ArmIK(Unit_Test=True, Visualization=False)

    # 检查神经网络
    if arm_ik.nn_2202_model is not None:
        print("✓ 2202神经网络模型已加载")
    else:
        print("✗ 2202神经网络模型未加载")

    # 初始化TeleVuer
    try:
        from televuer import TeleVuerWrapper
        tv_wrapper = TeleVuerWrapper(
            use_hand_tracking=False,
            binocular=False,
            img_shape=(720, 1280),
            display_mode='pass-through',
            zmq=False,
            webrtc=False,
        )
        print("✓ TeleVuer初始化成功")
    except Exception as e:
        print(f"✗ TeleVuer初始化失败: {e}")
        return

    # 训练数据范围（实际测量值）
    print("\n训练数据位置范围（baselink坐标）:")
    print("  X: [-0.200, 0.200] 米")
    print("  Y: [-0.143, 0.421] 米")
    print("  Z: [-0.080, 0.295] 米")
    print("  Mean: [0.114, 0.164, 0.013]")

    print("\n坐标系说明:")
    print("  tv_wrapper已经做了从VR到机器人坐标系的变换")
    print("  直接使用tv_wrapper输出，不需要额外修正")

    print("\n开始VR模式调试（按Ctrl+C退出）...")
    print("观察左手位置是否在训练范围内\n")

    current_q = np.zeros(arm_ik.reduced_robot.model.nq)
    frame_count = 0
    last_diff_print_time = time.time()

    try:
        while True:
            # 获取VR数据
            tele_data = tv_wrapper.get_tele_data()
            left_wrist_pose = tele_data.left_wrist_pose
            right_wrist_pose = tele_data.right_wrist_pose

            # 提取位置信息（tv_wrapper已处理坐标变换）
            left_pos = left_wrist_pose[:3, 3]

            # 检查是否在训练范围内（使用实际训练数据范围）
            in_range = (
                -0.200 <= left_pos[0] <= 0.200 and
                -0.143 <= left_pos[1] <= 0.421 and
                -0.080 <= left_pos[2] <= 0.295
            )

            # 调用IK
            sol_q, sol_tauff = arm_ik.solve_ik_fast(
                left_wrist_pose,
                right_wrist_pose,
                current_q,
                None
            )

            if sol_q is not None:
                current_q = sol_q.copy()

                # 每0.5秒打印一次状态
                if time.time() - last_diff_print_time > 0.5:
                    status_icon = "✓" if in_range else "⚠"
                    print(f"[{status_icon}] 帧{frame_count:4d} | "
                          f"左手位置: [{left_pos[0]:6.3f}, {left_pos[1]:6.3f}, {left_pos[2]:6.3f}]")
                    last_diff_print_time = time.time()

            frame_count += 1
            time.sleep(0.033)  # ~30Hz

    except KeyboardInterrupt:
        print("\n\n用户中断，退出...")
    finally:
        tv_wrapper.close()
        print("✓ TeleVuer连接已关闭")
        print("=" * 70)


if __name__ == "__main__":
    main()
