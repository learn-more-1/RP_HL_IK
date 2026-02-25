import casadi
import meshcat.geometry as mg
import numpy as np
import pinocchio as pin
import time
from pinocchio import casadi as cpin
from pinocchio.visualize import MeshcatVisualizer
import os
import sys
import pickle
import logging_mp
logger_mp = logging_mp.get_logger(__name__)
parent2_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(parent2_dir)

# 神经网络IK相关导入
import torch

# # 添加RP_HL_IK项目路径（旧模型）
# rp_hl_ik_path = '/home/shiyanyan/wwb/xr_teleoperate/Pieper'
# if rp_hl_ik_path not in sys.path:
#     sys.path.insert(0, rp_hl_ik_path)

# # 添加2002项目路径（新隐式IK模型）
# model_2002_path = '/home/wsy/xr_teleoperate/2002'
# if model_2002_path not in sys.path:
#     sys.path.insert(0, model_2002_path)

# 添加2202项目路径（KGALight神经网络IK模型）
model_2202_path = '/home/wsy/xr_teleoperate/IKNN/2202'
if model_2202_path not in sys.path:
    sys.path.insert(0, model_2202_path)

# 延迟导入，只在需要时加载
NEURAL_IK_AVAILABLE = False
NEURAL_IK_2202_AVAILABLE = False
# try:
#     from model import ImplicitIKEnsemble, NormalizationLayer
#     NEURAL_IK_AVAILABLE = True
#     print("✓ ImplicitIKEnsemble 模型导入成功")
# except ImportError as e:
#     print(f"✗ 无法导入神经网络IK模型: {e}")
#     logger_mp.warning(f"无法导入神经网络IK模型: {e}")

# 尝试导入2202的KGALight模型
try:
    # 检查是否存在model_kga.py
    import os
    model_kga_path = os.path.join(model_2202_path, 'model_kga.py')
    if os.path.exists(model_kga_path):
        from model_kga import KGALight
        NEURAL_IK_2202_AVAILABLE = True
        print("✓ KGALight 模型导入成功")
    else:
        print("✗ model_kga.py 不存在，2202模型不可用")
        logger_mp.warning("model_kga.py 不存在，2202模型不可用")
except ImportError as e:
    print(f"✗ 无法导入KGALight模型: {e}")
    logger_mp.warning(f"无法导入KGALight模型: {e}")

from teleop.utils.weighted_moving_filter import WeightedMovingFilter

class G1_29_ArmIK:
    def __init__(self, Unit_Test = False, Visualization = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        self.Unit_Test = Unit_Test
        self.Visualization = Visualization

        # fixed cache file path
        self.cache_path = "g1_29_model_cache.pkl"

        if not self.Unit_Test:
            self.urdf_path = '/home/wsy/xr_teleoperate/assets/g1/g1_body29_hand14.urdf'
            self.model_dir = '/home/wsy/xr_teleoperate/assets/g1/'
        else:
            self.urdf_path = '/home/wsy/xr_teleoperate/assets/g1/g1_body29_hand14.urdf'
            self.model_dir = '/home/wsy/xr_teleoperate/assets/g1/'
        # Try loading cache first
        if os.path.exists(self.cache_path) and (not self.Visualization):
            logger_mp.info(f"[G1_29_ArmIK] >>> Loading cached robot model: {self.cache_path}")
            self.robot, self.reduced_robot = self.load_cache()
        else:
            logger_mp.info("[G1_29_ArmIK] >>> Loading URDF (slow)...")
            self.robot = pin.RobotWrapper.BuildFromURDF(self.urdf_path, self.model_dir)

            self.mixed_jointsToLockIDs = [
                                            "left_hip_pitch_joint" ,
                                            "left_hip_roll_joint" ,
                                            "left_hip_yaw_joint" ,
                                            "left_knee_joint" ,
                                            "left_ankle_pitch_joint" ,
                                            "left_ankle_roll_joint" ,
                                            "right_hip_pitch_joint" ,
                                            "right_hip_roll_joint" ,
                                            "right_hip_yaw_joint" ,
                                            "right_knee_joint" ,
                                            "right_ankle_pitch_joint" ,
                                            "right_ankle_roll_joint" ,
                                            "waist_yaw_joint" ,
                                            "waist_roll_joint" ,
                                            "waist_pitch_joint" ,
                                            
                                            "left_hand_thumb_0_joint" ,
                                            "left_hand_thumb_1_joint" ,
                                            "left_hand_thumb_2_joint" ,
                                            "left_hand_middle_0_joint" ,
                                            "left_hand_middle_1_joint" ,
                                            "left_hand_index_0_joint" ,
                                            "left_hand_index_1_joint" ,
                                            
                                            "right_hand_thumb_0_joint" ,
                                            "right_hand_thumb_1_joint" ,
                                            "right_hand_thumb_2_joint" ,
                                            "right_hand_index_0_joint" ,
                                            "right_hand_index_1_joint" ,
                                            "right_hand_middle_0_joint",
                                            "right_hand_middle_1_joint"
                                        ]

            self.reduced_robot = self.robot.buildReducedRobot(
                list_of_joints_to_lock=self.mixed_jointsToLockIDs,
                reference_configuration=np.array([0.0] * self.robot.model.nq),
            )

            self.reduced_robot.model.addFrame(
                pin.Frame('L_ee',
                          self.reduced_robot.model.getJointId('left_wrist_yaw_joint'),
                          pin.SE3(np.eye(3),
                                  np.array([0.05,0,0]).T),
                          pin.FrameType.OP_FRAME)
            )
            self.reduced_robot.model.addFrame(
                pin.Frame('R_ee',
                          self.reduced_robot.model.getJointId('right_wrist_yaw_joint'),
                          pin.SE3(np.eye(3),
                                  np.array([0.05,0,0]).T),
                          pin.FrameType.OP_FRAME)
            )
            # Save cache (only after everything is built)
            if not os.path.exists(self.cache_path):
                self.save_cache()
                logger_mp.info(f">>> Cache saved to {self.cache_path}")

        # for i in range(self.reduced_robot.model.nframes):
        #     frame = self.reduced_robot.model.frames[i]
        #     frame_id = self.reduced_robot.model.getFrameId(frame.name)
        #     logger_mp.debug(f"Frame ID: {frame_id}, Name: {frame.name}")

        # Creating Casadi models and data for symbolic computing
        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()

        # Creating symbolic variables
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1) 
        self.cTf_l = casadi.SX.sym("tf_l", 4, 4)
        self.cTf_r = casadi.SX.sym("tf_r", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        # Get the hand joint ID and define the error function
        self.L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        self.R_hand_id = self.reduced_robot.model.getFrameId("R_ee")

        self.translational_error = casadi.Function(
            "translational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    self.cdata.oMf[self.L_hand_id].translation - self.cTf_l[:3,3],
                    self.cdata.oMf[self.R_hand_id].translation - self.cTf_r[:3,3]
                )
            ],
        )
        self.rotational_error = casadi.Function(
            "rotational_error",
            [self.cq, self.cTf_l, self.cTf_r],
            [
                casadi.vertcat(
                    cpin.log3(self.cdata.oMf[self.L_hand_id].rotation @ self.cTf_l[:3,:3].T),
                    cpin.log3(self.cdata.oMf[self.R_hand_id].rotation @ self.cTf_r[:3,:3].T)
                )
            ],
        )

        # Defining the optimization problem
        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.var_q_last = self.opti.parameter(self.reduced_robot.model.nq)   # for smooth
        self.param_tf_l = self.opti.parameter(4, 4)
        self.param_tf_r = self.opti.parameter(4, 4)
        self.translational_cost = casadi.sumsqr(self.translational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.rotation_cost = casadi.sumsqr(self.rotational_error(self.var_q, self.param_tf_l, self.param_tf_r))
        self.regularization_cost = casadi.sumsqr(self.var_q)
        self.smooth_cost = casadi.sumsqr(self.var_q - self.var_q_last)

        # Setting optimization constraints and goals
        self.opti.subject_to(self.opti.bounded(
            self.reduced_robot.model.lowerPositionLimit,
            self.var_q,
            self.reduced_robot.model.upperPositionLimit)
        )
        self.opti.minimize(50 * self.translational_cost + self.rotation_cost + 0.02 * self.regularization_cost + 0.1 * self.smooth_cost)

        opts = {
            # CasADi-level options
            'expand': True, 
            'detect_simple_bounds': True,
            'calc_lam_p': False,  # https://github.com/casadi/casadi/wiki/FAQ:-Why-am-I-getting-%22NaN-detected%22in-my-optimization%3F
            'print_time':False,   # print or not
            # IPOPT solver options
            'ipopt.sb': 'yes',    # disable Ipopt's license message
            'ipopt.print_level': 0,
            'ipopt.max_iter': 30, 
            'ipopt.tol': 1e-4,
            'ipopt.acceptable_tol': 5e-4,
            'ipopt.acceptable_iter': 5,
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.derivative_test': 'none',
            'ipopt.jacobian_approximation': 'exact',
            # 'ipopt.hessian_approximation': 'limited-memory',
        }
        self.opti.solver("ipopt", opts)

        # 初始化数据 - 腰部固定为0，只优化手臂关节
        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.smooth_filter = WeightedMovingFilter(np.array([0.4, 0.3, 0.2, 0.1]), self.reduced_robot.model.nq)
        self.vis = None

        # 神经网络IK配置
        self.use_nn_ik = True  # 开关：启用/禁用神经网络IK
        self.nn_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.use_2202_model = True  # 使用2202 KGALight/Hybrid模型

        # 初始化神经网络模型（静默模式，避免多线程print阻塞）
        if self.use_nn_ik and NEURAL_IK_AVAILABLE:
            self._init_neural_ik()
        else:
            self.neural_ik_model = None
            if self.use_nn_ik:
                logger_mp.warning("2002神经网络IK未启用：模型不可用")

        # 初始化2202神经网络模型（左手专用）
        self.nn_2202_model = None
        if self.use_nn_ik and self.use_2202_model and NEURAL_IK_2202_AVAILABLE:
            self._init_neural_ik_2202()
        elif self.use_nn_ik and self.use_2202_model:
            logger_mp.warning("2202神经网络IK未启用：模型不可用")

        if self.Visualization:
            # Initialize the Meshcat visualizer for visualization
            self.vis = MeshcatVisualizer(self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model)
            self.vis.initViewer(open=True) 
            self.vis.loadViewerModel("pinocchio") 
            self.vis.displayFrames(True, frame_ids=[107, 108], axis_length = 0.15, axis_width = 5)
            self.vis.display(pin.neutral(self.reduced_robot.model))

            # Enable the display of end effector target frames with short axis lengths and greater width.
            frame_viz_names = ['L_ee_target', 'R_ee_target']
            FRAME_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            FRAME_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],
                          [0, 1, 0], [0.6, 1, 0],
                          [0, 0, 1], [0, 0.6, 1]]).astype(np.float32).T
            )
            axis_length = 0.1
            axis_width = 20
            for frame_viz_name in frame_viz_names:
                self.vis.viewer[frame_viz_name].set_object(
                    mg.LineSegments(
                        mg.PointsGeometry(
                            position=axis_length * FRAME_AXIS_POSITIONS,
                            color=FRAME_AXIS_COLORS,
                        ),
                        mg.LineBasicMaterial(
                            linewidth=axis_width,
                            vertexColors=True,
                        ),
                    )
                )

            # 添加神经网络IK预测的肘部和手腕yaw位置标记（坐标轴形式）
            # 定义坐标轴颜色：黄-粉-黑 对应 X-Y-Z
            COORD_AXIS_COLORS = (
                np.array([[1, 1, 0], [1, 1, 0.6],      # 黄色 X轴
                          [1, 0.4, 0.7], [1, 0.7, 0.8],  # 粉色 Y轴
                          [0, 0, 0], [0.4, 0.4, 0.4]]).astype(np.float32).T  # 黑色 Z轴
            )
            COORD_AXIS_POSITIONS = (
                np.array([[0, 0, 0], [1, 0, 0],
                          [0, 0, 0], [0, 1, 0],
                          [0, 0, 0], [0, 0, 1]]).astype(np.float32).T
            )
            coord_axis_length = 0.08
            coord_axis_width = 5

            # 神经网络预测的肘部位置（黄粉黑坐标轴）
            self.vis.viewer['nn_left_elbow'].set_object(
                mg.LineSegments(
                    mg.PointsGeometry(
                        position=coord_axis_length * COORD_AXIS_POSITIONS,
                        color=COORD_AXIS_COLORS,
                    ),
                    mg.LineBasicMaterial(
                        linewidth=coord_axis_width,
                        vertexColors=True,
                    ),
                )
            )

            # 神经网络预测的手腕yaw位置（黄粉黑坐标轴）
            self.vis.viewer['nn_left_wrist_yaw'].set_object(
                mg.LineSegments(
                    mg.PointsGeometry(
                        position=coord_axis_length * COORD_AXIS_POSITIONS,
                        color=COORD_AXIS_COLORS,
                    ),
                    mg.LineBasicMaterial(
                        linewidth=coord_axis_width,
                        vertexColors=True,
                    ),
                )
            )

            # 传统IK的手腕yaw位置（红绿蓝，用于对比）
            TRAD_AXIS_COLORS = (
                np.array([[1, 0, 0], [1, 0.6, 0],      # 红色 X轴
                          [0, 1, 0], [0.6, 1, 0],      # 绿色 Y轴
                          [0, 0, 1], [0.6, 0.6, 1]]).astype(np.float32).T  # 蓝色 Z轴
            )
            self.vis.viewer['trad_left_wrist_yaw'].set_object(
                mg.LineSegments(
                    mg.PointsGeometry(
                        position=coord_axis_length * COORD_AXIS_POSITIONS,
                        color=TRAD_AXIS_COLORS,
                    ),
                    mg.LineBasicMaterial(
                        linewidth=coord_axis_width,
                        vertexColors=True,
                    ),
                )
            )

    # Save both robot.model and reduced_robot.model
    def save_cache(self):
        data = {
            "robot_model": self.robot.model,
            "reduced_model": self.reduced_robot.model,
        }

        with open(self.cache_path, "wb") as f:
            pickle.dump(data, f)

    # Load both robot.model and reduced_robot.model
    def load_cache(self):
        with open(self.cache_path, "rb") as f:
            data = pickle.load(f)

        robot = pin.RobotWrapper()
        robot.model = data["robot_model"]
        robot.data = robot.model.createData()

        reduced_robot = pin.RobotWrapper()
        reduced_robot.model = data["reduced_model"]
        reduced_robot.data = reduced_robot.model.createData()

        return robot, reduced_robot

    def scale_arms(self, human_left_pose, human_right_pose, human_arm_length=0.60, robot_arm_length=0.75):
        scale_factor = robot_arm_length / human_arm_length
        robot_left_pose = human_left_pose.copy()
        robot_right_pose = human_right_pose.copy()
        robot_left_pose[:3, 3] *= scale_factor
        robot_right_pose[:3, 3] *= scale_factor
        return robot_left_pose, robot_right_pose

    # def _init_neural_ik(self):
    #     """初始化隐式IK神经网络模型 (ImplicitIKEnsemble)"""
    #     print("[DEBUG] _init_neural_ik 开始执行...")
    #     try:
    #         # 隐式IK模型权重路径
    #         checkpoint_path = '/home/wsy/xr_teleoperate/2002/implicit_ik_2002.pth'
    #         print(f"[DEBUG] checkpoint_path: {checkpoint_path}")

    #         # 检查文件是否存在
    #         if not os.path.exists(checkpoint_path):
    #             print(f"[WARNING] 神经网络权重文件不存在: {checkpoint_path}")
    #             logger_mp.warning(f"神经网络权重文件不存在: {checkpoint_path}")
    #             self.neural_ik_model = None
    #             self.norm_layer = None
    #             return

    #         print("[DEBUG] 开始加载权重文件...")
    #         # 加载权重
    #         checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    #         print(f"[DEBUG] 权重文件加载成功，keys: {checkpoint.keys()}")

    #         # 获取配置
    #         config = checkpoint.get('config', {})
    #         print(f"[DEBUG] 模型配置: {config}")

    #         print("[DEBUG] 开始初始化模型...")
    #         # 初始化隐式IK集成模型
    #         self.neural_ik_model = ImplicitIKEnsemble(
    #             pose_dim=config.get('pose_dim', 7),
    #             joint_dim=config.get('joint_dim', 7),
    #             hidden_dim=config.get('hidden_dim', 2000),
    #             num_freqs=config.get('num_freqs', 15),
    #             num_models=config.get('num_models', 8)
    #         ).to(self.nn_device)
    #         print("[DEBUG] 模型初始化成功")

    #         print("[DEBUG] 开始加载模型权重...")
    #         # 加载模型权重
    #         self.neural_ik_model.load_state_dict(checkpoint["model_state_dict"])
    #         self.neural_ik_model.eval()  # 切换到推理模式
    #         print("[DEBUG] 模型权重加载成功")

    #         # 初始化归一化层
    #         pose_mean = checkpoint.get('pose_mean', np.zeros(7))
    #         pose_std = checkpoint.get('pose_std', np.ones(7))
    #         joint_mean = checkpoint.get('joint_mean', np.zeros(7))
    #         joint_std = checkpoint.get('joint_std', np.ones(7))

    #         self.norm_layer = NormalizationLayer(
    #             pose_mean=pose_mean,
    #             pose_std=pose_std,
    #             joint_mean=joint_mean,
    #             joint_std=joint_std
    #         ).to(self.nn_device)
    #         print("[DEBUG] 归一化层初始化成功")

    #         logger_mp.info(f"✓ 隐式IK神经网络模型已加载 (device: {self.nn_device})")
    #         print(f"[INFO] ✓ 隐式IK神经网络模型已加载 (device: {self.nn_device})")

    #     except Exception as e:
    #         print(f"[ERROR] 神经网络IK初始化失败: {e}")
    #         import traceback
    #         traceback.print_exc()
    #         logger_mp.error(f"神经网络IK初始化失败: {e}")
    #         self.neural_ik_model = None
    #         self.norm_layer = None

    def _init_neural_ik_2202(self):
        """初始化2202 HybridIKModel神经网络模型 (左手专用)"""
        print("[DEBUG] _init_neural_ik_2202 开始执行...")
        try:
            # 2202模型权重路径
            checkpoint_path = '/home/wsy/xr_teleoperate/IKNN/2202/kga_hybrid.pth'
            print(f"[DEBUG] checkpoint_path: {checkpoint_path}")

            # 检查文件是否存在
            if not os.path.exists(checkpoint_path):
                print(f"[WARNING] 2202神经网络权重文件不存在: {checkpoint_path}")
                logger_mp.warning(f"2202神经网络权重文件不存在: {checkpoint_path}")
                self.nn_2202_model = None
                return

            print("[DEBUG] 开始加载权重文件...")
            # 导入HybridIKModel (使用train_hybrid_model.py中的定义)
            # HybridIKModel包含KGALightOptimized作为残差模型
            sys.path.insert(0, '/home/wsy/xr_teleoperate/IKNN/2202')

            # 关键：先导入train_hybrid_model模块，这样pickle才能找到Config类
            import train_hybrid_model
            # 设置模块映射，让pickle能找到Config类（解决__main__模块问题）
            import types
            # 将Config类添加到调用者的__main__模块中
            import __main__
            __main__.Config = train_hybrid_model.Config
            sys.modules['train_hybrid_model'] = train_hybrid_model
            from train_hybrid_model import HybridIKModel

            print("[DEBUG] 开始初始化2202 HybridIKModel...")
            # 初始化HybridIKModel (包含KGALightOptimized)
            self.nn_2202_model = HybridIKModel(
                pose_dim=7,
                d_model=128,
                dropout=0.1
            ).to(self.nn_device)
            print("[DEBUG] 2202 HybridIKModel初始化成功 (包含KGALightOptimized)")

            print("[DEBUG] 开始加载模型权重...")
            # 加载权重，使用strict=False避免Config类问题（参考test_generalization.py第181行）
            checkpoint = torch.load(checkpoint_path, map_location=self.nn_device, weights_only=False)
            self.nn_2202_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            self.nn_2202_model.eval()  # 切换到推理模式
            print("[DEBUG] 模型权重加载成功")

            logger_mp.info(f"✓ 2202 HybridIKModel神经网络模型已加载 (device: {self.nn_device})")
            print(f"[INFO] ✓ 2202 HybridIKModel (KGALightOptimized) 已加载 (device: {self.nn_device})")

            # 保存性能信息
            if 'r2_per_joint' in checkpoint:
                self.nn_2202_r2 = checkpoint['r2_per_joint']
                print(f"[INFO] 2202模型 R² per joint: {self.nn_2202_r2}")
            if 'best_val_r2' in checkpoint:
                print(f"[INFO] 2202模型 Best Val R²: {checkpoint['best_val_r2']:.4f}")

        except Exception as e:
            print(f"[ERROR] 2202神经网络IK初始化失败: {e}")
            import traceback
            traceback.print_exc()
            logger_mp.error(f"2202神经网络IK初始化失败: {e}")
            self.nn_2202_model = None

    def _solve_neural_ik_2202_left(self, left_wrist_pose, left_rough_solution, q_full=None):
        """
        使用2202 KGALight/Hybrid神经网络求解左臂IK

        参数:
            left_wrist_pose: 左手腕目标位姿 (4x4 numpy数组，baselink坐标)
            left_rough_solution: 左臂粗解IK (7维 numpy数组)
            q_full: 完整关节配置 (17维，用于计算肩部位置)

        返回:
            left_arm_joints: 预测的左臂关节角度 (7维)
        """
        if self.nn_2202_model is None:
            # 模型未加载，返回粗解
            return left_rough_solution

        try:
            # 1. 提取baselink坐标下的目标位姿
            target_pos_baselink = left_wrist_pose[:3, 3]  # [x, y, z]
            target_rot_mat = left_wrist_pose[:3, :3]
            target_quat = pin.Quaternion(target_rot_mat).coeffs()  # [qx, qy, qz, qw]

            # 2. 转换到肩部相对坐标系
            # 神经网络训练数据是肩部相对坐标，需要做坐标变换
            if q_full is not None and len(q_full) == self.reduced_robot.model.nq:
                # 使用当前关节配置计算肩部位置
                pin.forwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q_full)
                pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q_full)

                # 获取左肩frame位置
                try:
                    left_shoulder_link_id = self.reduced_robot.model.getFrameId("left_shoulder_pitch_link")
                    shoulder_pose = self.reduced_robot.data.oMf[left_shoulder_link_id]
                    shoulder_pos = shoulder_pose.translation
                except:
                    # 如果找不到肩部frame，使用固定偏移（从waist到左肩）
                    # 左肩相对于waist: [0, 0.1, 0.292]
                    shoulder_pos = np.array([0.0, 0.1, 0.292])
            else:
                # 使用固定的肩部位置（零位配置下）
                shoulder_pos = np.array([0.0, 0.1, 0.292])

            # 从baselink坐标转换到肩部相对坐标
            target_pos = target_pos_baselink - shoulder_pos

            # 调试输出（偶尔输出）
            if np.random.rand() < 0.01:  # 1%概率输出
                logger_mp.debug(f"[2202-NN] 坐标变换: baselink={target_pos_baselink}, shoulder={shoulder_pos}, local={target_pos}")

            # 3. 准备输入数据
            # HybridIKModel期望格式: [位姿(7), 粗解(7), 精确(7)]
            # 见train_hybrid_model.py第75行和第78行
            target_pose = np.concatenate([target_pos, target_quat])  # [7]

            # 构建输入: [位姿(7), 粗解(7), 粗解(7)]
            # x[:, :7] = target_pose (位姿)
            # x[:, 7:14] = q_coarse (粗解)
            # x[:, 14:21] = exact_angles (精确解，这里用粗解作为近似)
            input_data = np.concatenate([target_pose, left_rough_solution, left_rough_solution])  # [21]

            # 转换为tensor
            input_tensor = torch.from_numpy(input_data.copy()).float().unsqueeze(0).to(self.nn_device)  # [1, 21]

            # 4. 神经网络推理
            with torch.no_grad():
                pred_angles = self.nn_2202_model(input_tensor)
                left_arm_joints = pred_angles.cpu().numpy().flatten()  # [7]

            return left_arm_joints

        except Exception as e:
            logger_mp.error(f"2202神经网络IK求解失败: {e}，使用粗解结果")
            import traceback
            traceback.print_exc()
            return left_rough_solution

    def _solve_neural_ik_left(self, left_wrist_pose, current_left_arm_q):
        """
        使用隐式IK神经网络求解左臂IK（无需历史帧）

        参数:
            left_wrist_pose: 左手腕目标位姿 (4x4 numpy数组)
            current_left_arm_q: 当前左臂关节角度 (7维，来自传统IK，此处仅作为备选返回值)

        返回:
            left_arm_joints: 预测的左臂关节角度 (7维)
        """
        if self.neural_ik_model is None or self.norm_layer is None:
            # 模型未加载，返回传统IK结果
            return current_left_arm_q

        try:
            # 1. 提取目标位姿
            target_pos = left_wrist_pose[:3, 3]  # [x, y, z]
            target_rot_mat = left_wrist_pose[:3, :3]
            target_quat = pin.Quaternion(target_rot_mat).coeffs()  # [qx, qy, qz, qw]

            # 2. 准备输入数据 [位置3 + 四元数4]
            target_pose = np.concatenate([target_pos, target_quat])  # [7]

            # 转换为tensor
            target_pose_tensor = torch.from_numpy(target_pose.copy()).float().unsqueeze(0).to(self.nn_device)  # [1, 7]

            # 3. 归一化输入
            target_pose_norm = self.norm_layer.normalize_pose(target_pose_tensor)

            # 4. 隐式IK神经网络推理（无需历史帧）
            with torch.no_grad():
                pred_angles_norm = self.neural_ik_model(
                    target_pose_norm,
                    current_angles=None  # 隐式IK不需要当前关节角
                )
                # 反归一化输出
                pred_angles = self.norm_layer.denormalize_joint(pred_angles_norm)
                left_arm_joints = pred_angles.cpu().numpy().flatten()  # [7]

            return left_arm_joints

        except Exception as e:
            logger_mp.error(f"隐式IK神经网络求解失败: {e}，使用传统IK结果")
            import traceback
            traceback.print_exc()
            return current_left_arm_q

    def solve_ik(self, left_wrist, right_wrist, current_lr_arm_motor_q = None, current_lr_arm_motor_dq = None):
        if current_lr_arm_motor_q is not None:
            self.init_data = current_lr_arm_motor_q
        self.opti.set_initial(self.var_q, self.init_data)

        # left_wrist, right_wrist = self.scale_arms(left_wrist, right_wrist)
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)   # for visualization
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)  # for visualization

        self.opti.set_value(self.param_tf_l, left_wrist)
        self.opti.set_value(self.param_tf_r, right_wrist)
        self.opti.set_value(self.var_q_last, self.init_data) # for smooth

        try:
            sol = self.opti.solve()
            # sol = self.opti.solve_limited()

            sol_q = self.opti.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            # ===== 混合IK：神经网络替换左臂 =====
            if self.use_nn_ik and self.neural_ik_model is not None:
                try:
                    # 使用隐式IK神经网络预测左臂
                    left_arm_traditional = sol_q[:7].copy()  # 保存传统IK结果（已平滑）
                    left_arm_nn = self._solve_neural_ik_left(left_wrist, left_arm_traditional)

                    # 替换左臂结果
                    sol_q[:7] = left_arm_nn

                    # 计算差异（调试输出）
                    diff_per_joint = np.abs(left_arm_nn - left_arm_traditional)
                    diff_total = np.linalg.norm(left_arm_nn - left_arm_traditional)

                    # 简化输出
                    print(f"[ImplicitIK] 关节差异:{diff_total:.4f}rad")
                    print(f"             各关节差异: [{diff_per_joint[0]:.4f}, {diff_per_joint[1]:.4f}, {diff_per_joint[2]:.4f}, {diff_per_joint[3]:.4f}, {diff_per_joint[4]:.4f}, {diff_per_joint[5]:.4f}, {diff_per_joint[6]:.4f}]")

                    # ===== 可视化神经网络预测的关节位置 =====
                    if self.Visualization:
                        # 使用神经网络预测的关节角度计算前向运动学
                        pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data, sol_q)

                        # 获取肘部关节位置（left_elbow_joint）
                        elbow_joint_id = self.reduced_robot.model.getJointId('left_elbow_joint')
                        elbow_pose = self.reduced_robot.data.oMi[elbow_joint_id].homogeneous
                        self.vis.viewer['nn_left_elbow'].set_transform(elbow_pose)

                        # 获取手腕yaw关节位置（left_wrist_yaw_joint）
                        wrist_yaw_joint_id = self.reduced_robot.model.getJointId('left_wrist_yaw_joint')
                        wrist_yaw_pose = self.reduced_robot.data.oMi[wrist_yaw_joint_id].homogeneous
                        self.vis.viewer['nn_left_wrist_yaw'].set_transform(wrist_yaw_pose)

                        # 同时显示传统IK对应的手腕yaw位置（黑色球体，用于对比）
                        pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data,
                                                     np.concatenate([left_arm_traditional, sol_q[7:]]))
                        trad_wrist_yaw_pose = self.reduced_robot.data.oMi[wrist_yaw_joint_id].homogeneous
                        self.vis.viewer['trad_left_wrist_yaw'].set_transform(trad_wrist_yaw_pose)

                except Exception as nn_ik_error:
                    print(f"[ImplicitIK] 神经网络IK处理出错: {nn_ik_error}")

            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            return sol_q, sol_tauff
        
        except Exception as e:
            logger_mp.error(f"ERROR in convergence, plotting debug info.{e}")

            sol_q = self.opti.debug.value(self.var_q)
            self.smooth_filter.add_data(sol_q)
            sol_q = self.smooth_filter.filtered_data

            if current_lr_arm_motor_dq is not None:
                v = current_lr_arm_motor_dq * 0.0
            else:
                v = (sol_q - self.init_data) * 0.0

            self.init_data = sol_q

            sol_tauff = pin.rnea(self.reduced_robot.model, self.reduced_robot.data, sol_q, v, np.zeros(self.reduced_robot.model.nv))

            logger_mp.error(f"sol_q:{sol_q} \nmotorstate: \n{current_lr_arm_motor_q} \nleft_pose: \n{left_wrist} \nright_pose: \n{right_wrist}")

            # ===== 混合IK：神经网络替换左臂（异常分支）=====
            if self.use_nn_ik and self.neural_ik_model is not None:
                # 尝试使用神经网络预测左臂
                left_arm_nn = self._solve_neural_ik_left(left_wrist, sol_q[:7])
                # 替换显示用的左臂结果
                sol_q[:7] = left_arm_nn

            if self.Visualization:
                self.vis.display(sol_q)  # for visualization

            # return sol_q, sol_tauff
            return current_lr_arm_motor_q, np.zeros(self.reduced_robot.model.nv)

    def solve_ik_fast(self, left_wrist, right_wrist, current_lr_arm_motor_q=None, current_lr_arm_motor_dq=None):
        """
        快速IK求解器 - 左手神经网络+右手DLS混合方法

        混合策略:
        - 左手: 使用2202 KGALight神经网络IK (DLS作为粗解)
        - 右手: 使用DLS (阻尼最小二乘法)
        - 腰部: 固定为0，不参与IK求解

        参数:
            left_wrist: 左手腕目标位姿 (4x4)
            right_wrist: 右手腕目标位姿 (4x4)
            current_lr_arm_motor_q: 当前关节角度
            current_lr_arm_motor_dq: 当前关节速度

        返回:
            sol_q: 解出的关节角度
            sol_tauff: 对应的关节力矩
        """
        # 初始化 - 腰部固定为0
        if current_lr_arm_motor_q is not None:
            q = current_lr_arm_motor_q.copy()
            self.init_data = q.copy()
        else:
            q = self.init_data.copy()

        # 强制固定腰部关节为0 (前3个关节)
        q[0:3] = 0.0
        self.init_data[0:3] = 0.0

        # 目标位姿
        target_left_pos = left_wrist[:3, 3].copy()
        target_left_rot = left_wrist[:3, :3].copy()
        target_right_pos = right_wrist[:3, 3].copy()
        target_right_rot = right_wrist[:3, :3].copy()

        # 关节限位缓存
        q_limit_min = self.reduced_robot.model.lowerPositionLimit.copy()
        q_limit_max = self.reduced_robot.model.upperPositionLimit.copy()

        # DLS参数 - 与compute_ik_dataset_v4.py一致
        max_iterations = 100
        damping = 0.005
        position_tol = 1e-3
        rotation_tol = 1e-2
        alpha = 0.8  # 步长因子

        # 可视化
        if self.Visualization:
            self.vis.viewer['L_ee_target'].set_transform(left_wrist)
            self.vis.viewer['R_ee_target'].set_transform(right_wrist)

        # 确保data对象与model同步
        if len(self.reduced_robot.data.oMf) != self.reduced_robot.model.nframes:
            logger_mp.warning(f"oMf size mismatch. Recreating data. oMf_size={len(self.reduced_robot.data.oMf)}, nframes={self.reduced_robot.model.nframes}")
            self.reduced_robot.data = self.reduced_robot.model.createData()

        # 获取末端执行器frame ID
        L_hand_id = self.reduced_robot.model.getFrameId("L_ee")
        R_hand_id = self.reduced_robot.model.getFrameId("R_ee")

        # ========== 第一阶段: DLS求解粗解（双手） ==========
        # 使用DLS为右手求解，同时为左手生成粗解供神经网络使用
        for iteration in range(max_iterations):
            # 计算雅可比和当前末端位姿
            pin.computeJointJacobians(self.reduced_robot.model, self.reduced_robot.data, q)
            pin.framesForwardKinematics(self.reduced_robot.model, self.reduced_robot.data, q)

            # 获取当前末端位姿
            current_left = self.reduced_robot.data.oMf[L_hand_id]
            current_right = self.reduced_robot.data.oMf[R_hand_id]

            # 计算位置误差
            pos_error_l = target_left_pos - current_left.translation
            pos_error_r = target_right_pos - current_right.translation

            # 计算旋转误差 - 使用pin.log3 (与compute_ik_dataset_v4.py一致)
            rot_error_l = pin.log3(target_left_rot @ current_left.rotation.T)
            rot_error_r = pin.log3(target_right_rot @ current_right.rotation.T)

            # 计算误差范数
            pos_error_norm = np.linalg.norm(pos_error_l) + np.linalg.norm(pos_error_r)
            rot_error_norm = np.linalg.norm(rot_error_l) + np.linalg.norm(rot_error_r)

            # 检查收敛
            if pos_error_norm < position_tol and rot_error_norm < rotation_tol:
                break

            # 合并误差向量（12维：左臂6+右臂6）
            error = np.concatenate([pos_error_l, rot_error_l, pos_error_r, rot_error_r])

            # 获取末端执行器雅可比矩阵 (LOCAL_WORLD_ALIGNED)
            J_left = pin.getFrameJacobian(
                self.reduced_robot.model,
                self.reduced_robot.data,
                L_hand_id,
                pin.LOCAL_WORLD_ALIGNED
            )
            J_right = pin.getFrameJacobian(
                self.reduced_robot.model,
                self.reduced_robot.data,
                R_hand_id,
                pin.LOCAL_WORLD_ALIGNED
            )

            # 堆叠雅可比矩阵 (12 x nq)
            J = np.vstack([J_left, J_right])

            # DLS求解: (J^T J + λ²I) dq = J^T error
            # 参考compute_ik_dataset_v4.py的求解方式
            try:
                JtJ = J.T @ J
                damping_matrix = (damping ** 2) * np.eye(J.shape[1])
                dq = np.linalg.solve(JtJ + damping_matrix, J.T @ error)
            except np.linalg.LinAlgError:
                # 如果矩阵奇异，使用伪逆
                dq = np.linalg.pinv(J) @ error

            # 更新关节角度（使用步长因子）
            q_new = q + alpha * dq

            # 关节限位 clipping
            q_new = np.clip(q_new, q_limit_min, q_limit_max)

            # 强制固定腰部关节为0
            q_new[0:3] = 0.0

            q = q_new

        # 提取左臂DLS粗解 (7维: 腰部3关节 + 左臂前4关节)
        # 注意：q的索引顺序是 [腰部(3), 左臂(7), 右臂(7)]
        # 左臂7个关节在索引3-9位置
        left_arm_dls_rough = q[3:10].copy()

        # ========== 第二阶段: 左手使用神经网络精化 ==========
        if self.nn_2202_model is not None:
            try:
                # 使用2202神经网络优化左手
                # 传入完整的q以便计算肩部位置进行坐标变换
                left_arm_nn = self._solve_neural_ik_2202_left(left_wrist, left_arm_dls_rough, q)

                # 替换左手结果
                q[3:10] = left_arm_nn

                # 调试输出 - 左手DLS vs 神经网络
                diff_per_joint = np.abs(left_arm_nn - left_arm_dls_rough)
                diff_total = np.linalg.norm(left_arm_nn - left_arm_dls_rough)

                # 打印左手对比（注释掉以减少输出）
                # print(f"[左手IK] DLS: [{left_arm_dls_rough[0]:6.3f}, {left_arm_dls_rough[1]:6.3f}, {left_arm_dls_rough[2]:6.3f}, {left_arm_dls_rough[3]:6.3f}, {left_arm_dls_rough[4]:6.3f}, {left_arm_dls_rough[5]:6.3f}, {left_arm_dls_rough[6]:6.3f}]")
                # print(f"[左手IK] NN:  [{left_arm_nn[0]:6.3f}, {left_arm_nn[1]:6.3f}, {left_arm_nn[2]:6.3f}, {left_arm_nn[3]:6.3f}, {left_arm_nn[4]:6.3f}, {left_arm_nn[5]:6.3f}, {left_arm_nn[6]:6.3f}]")
                # print(f"[左手IK] 差异: [{diff_per_joint[0]:6.3f}, {diff_per_joint[1]:6.3f}, {diff_per_joint[2]:6.3f}, {diff_per_joint[3]:6.3f}, {diff_per_joint[4]:6.3f}, {diff_per_joint[5]:6.3f}, {diff_per_joint[6]:6.3f}] (总计: {diff_total:.4f} rad)")

                # 只在差异很大时打印警告
                if diff_total > 1.0:
                    logger_mp.warning(f"[2202-NN] 左手关节差异过大: {diff_total:.4f} rad，目标可能超出训练范围")

                logger_mp.debug(f"[2202-NN] 左手关节差异: {diff_total:.4f} rad")
                logger_mp.debug(f"[2202-NN] 各关节差异: [{diff_per_joint[0]:.4f}, {diff_per_joint[1]:.4f}, {diff_per_joint[2]:.4f}, {diff_per_joint[3]:.4f}, {diff_per_joint[4]:.4f}, {diff_per_joint[5]:.4f}, {diff_per_joint[6]:.4f}]")

            except Exception as nn_ik_error:
                logger_mp.error(f"[2202-NN] 神经网络IK处理出错: {nn_ik_error}，使用DLS粗解")

        # 平滑滤波
        self.smooth_filter.add_data(q)
        sol_q = self.smooth_filter.filtered_data

        # 强制固定腰部关节为0（平滑滤波后再次确保）
        sol_q[0:3] = 0.0

        # 计算关节速度
        if current_lr_arm_motor_dq is not None:
            v = current_lr_arm_motor_dq * 0.0
        else:
            v = (sol_q - self.init_data) * 0.0

        self.init_data = sol_q

        # 计算关节力矩
        sol_tauff = pin.rnea(
            self.reduced_robot.model,
            self.reduced_robot.data,
            sol_q,
            v,
            np.zeros(self.reduced_robot.model.nv)
        )

        # 可视化
        if self.Visualization:
            self.vis.display(sol_q)

        return sol_q, sol_tauff


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='G1 Arm IK (Pure) - Fixed Pose or VR Input')
    parser.add_argument('--input-mode', type=str, choices=['fixed', 'vr'], default='fixed',
                        help='Input mode: "fixed" for hardcoded poses, "vr" for TeleVuer VR device')
    parser.add_argument('--fast', action='store_true',
                        help='Use fast DLS IK solver instead of CasADi+IPOPT')
    parser.add_argument('--img-server-ip', type=str, default='192.168.123.164',
                        help='IP address of image server for TeleVuer')
    args = parser.parse_args()

    # 初始化 IK 求解器
    arm_ik = G1_29_ArmIK(Unit_Test=True, Visualization=True)

    # 初始化 TeleVuer (如果使用 VR 模式)
    tv_wrapper = None
    if args.input_mode == 'vr':
        try:
            from televuer import TeleVuerWrapper
            tv_wrapper = TeleVuerWrapper(
                use_hand_tracking=False,  # ← 改成 False，使用手柄
                binocular=False,
                img_shape=(720, 1280),
                display_mode='pass-through',
                zmq=False,
                webrtc=False,
            )
            logger_mp.info("✓ TeleVuer initialized for VR input mode")
        except ImportError as e:
            logger_mp.error(f"Failed to import TeleVuer: {e}")
            logger_mp.error("Falling back to fixed pose mode")
            args.input_mode = 'fixed'
        except Exception as e:
            logger_mp.error(f"Failed to initialize TeleVuer: {e}")
            logger_mp.error("Falling back to fixed pose mode")
            args.input_mode = 'fixed'

    # ===== 模式配置 =====
    if args.fast:
        logger_mp.info("Using Fast DLS IK solver (Damped Least Squares)")
    else:
        logger_mp.info("Using Traditional IK solver (CasADi + IPOPT)")

    if args.input_mode == 'vr':
        logger_mp.info("VR Input Mode enabled - waiting for VR device connection...")
    else:
        # ===== 固定位姿模式配置 =====
        rotation_speed = 0.005
        noise_amplitude_translation = 0.001
        noise_amplitude_rotation = 0.01

        # initial positon
        L_tf_target = pin.SE3(
            pin.Quaternion(1, 0, 0, 0),
            np.array([0.25, +0.25, 0.1]),
        )

        R_tf_target = pin.SE3(
            pin.Quaternion(1, 0, 0, 0),
            np.array([0.25, -0.25, 0.1]),
        )

        logger_mp.info("=" * 70)
        logger_mp.info("📏 FIXED POSE MODE (Pure G1 IK)")
        logger_mp.info("=" * 70)
        logger_mp.info(f"Left target:  {L_tf_target.translation}")
        logger_mp.info(f"Right target: {R_tf_target.translation}")
        logger_mp.info("=" * 70)

    try:
        if args.input_mode == 'fixed':
            user_input = input("\nPress 's' to start fixed pose IK test:\n")
            if user_input.lower() != 's':
                logger_mp.info("Exiting...")
                sys.exit(0)

        step = 0
        logger_mp.info("\n" + "=" * 70)
        logger_mp.info("🚀 Starting IK loop...")
        logger_mp.info("=" * 70 + "\n")

        # 初始化当前状态跟踪（VR 模式需要）
        # 注意：reduced_robot.model.nq = 17 (腰部3 + 左臂7 + 右臂7)
        current_lr_arm_q = np.zeros(arm_ik.reduced_robot.model.nq)  # 17维：3腰部 + 7左臂 + 7右臂

        while True:
            # ===== VR 输入模式 =====
            if args.input_mode == 'vr' and tv_wrapper is not None:
                try:
                    # 从 TeleVuer 获取手部位姿
                    tele_data = tv_wrapper.get_tele_data()
                    left_wrist_pose = tele_data.left_wrist_pose
                    right_wrist_pose = tele_data.right_wrist_pose

                    # 注意：tv_wrapper返回的数据已经做了坐标变换
                    # 不需要额外的修正，直接使用tv_wrapper的输出即可

                    # 调用 IK 求解，传入当前状态并接收返回值
                    # 默认使用快速IK求解器（左手神经网络+右手DLS）
                    if args.fast:
                        sol_q, sol_tauff = arm_ik.solve_ik_fast(
                            left_wrist_pose,
                            right_wrist_pose,
                            current_lr_arm_q,
                            None
                        )
                    else:
                        # 如果没有指定--fast，默认还是使用快速IK（左手神经网络+右手DLS）
                        sol_q, sol_tauff = arm_ik.solve_ik_fast(
                            left_wrist_pose,
                            right_wrist_pose,
                            current_lr_arm_q,
                            None
                        )

                    # 更新当前状态
                    if sol_q is not None:
                        current_lr_arm_q = sol_q.copy()

                        # 每30帧（约1秒）打印一次状态
                        if step % 30 == 0:
                            # 检查左手位置是否在训练范围内
                            left_pos = left_wrist_pose[:3, 3]
                            in_range = (
                                -0.865 <= left_pos[0] <= 1.000 and
                                -0.577 <= left_pos[1] <= 0.578 and
                                -1.101 <= left_pos[2] <= 0.599
                            )
                            status = "✓" if in_range else "⚠"

                            print(f"[{status}] 帧{step:4d} | "
                                  f"左手位置: [{left_pos[0]:6.3f}, {left_pos[1]:6.3f}, {left_pos[2]:6.3f}] | "
                                  f"腰部: [{sol_q[0]:5.2f}, {sol_q[1]:5.2f}, {sol_q[2]:5.2f}]")
                    else:
                        print("[WARNING] IK求解返回None")

                    step += 1
                    time.sleep(0.033)  # ~30Hz

                except Exception as e:
                    logger_mp.error(f"VR input error: {e}")
                    import traceback
                    traceback.print_exc()
                    time.sleep(0.1)
                    continue

            # ===== 固定位姿模式 =====
            else:
                # Apply rotation noise with bias towards y and z axes
                rotation_noise_L = pin.Quaternion(
                    np.cos(np.random.normal(0, noise_amplitude_rotation) / 2),0,np.random.normal(0, noise_amplitude_rotation / 2),0).normalized()  # y bias

                rotation_noise_R = pin.Quaternion(
                    np.cos(np.random.normal(0, noise_amplitude_rotation) / 2),0,0,np.random.normal(0, noise_amplitude_rotation / 2)).normalized()  # z bias

                if step <= 120:
                    angle = rotation_speed * step
                    L_tf_target.rotation = (rotation_noise_L * pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)).toRotationMatrix()  # y axis
                    R_tf_target.rotation = (rotation_noise_R * pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))).toRotationMatrix()  # z axis
                    L_tf_target.translation += (np.array([0.001,  0.001, 0.001]) + np.random.normal(0, noise_amplitude_translation, 3))
                    R_tf_target.translation += (np.array([0.001, -0.001, 0.001]) + np.random.normal(0, noise_amplitude_translation, 3))
                else:
                    angle = rotation_speed * (240 - step)
                    L_tf_target.rotation = (rotation_noise_L * pin.Quaternion(np.cos(angle / 2), 0, np.sin(angle / 2), 0)).toRotationMatrix()  # y axis
                    R_tf_target.rotation = (rotation_noise_R * pin.Quaternion(np.cos(angle / 2), 0, 0, np.sin(angle / 2))).toRotationMatrix()  # z axis
                    L_tf_target.translation -= (np.array([0.001,  0.001, 0.001]) + np.random.normal(0, noise_amplitude_translation, 3))
                    R_tf_target.translation -= (np.array([0.001, -0.001, 0.001]) + np.random.normal(0, noise_amplitude_translation, 3))

                # 根据参数选择IK求解器
                if args.fast:
                    arm_ik.solve_ik_fast(L_tf_target.homogeneous, R_tf_target.homogeneous)
                else:
                    arm_ik.solve_ik(L_tf_target.homogeneous, R_tf_target.homogeneous)

                step += 1
                if step > 240:
                    step = 0
                time.sleep(0.1)

    except KeyboardInterrupt:
        logger_mp.info("Interrupted by user. Shutting down cleanly.")
    finally:
        # 清理 TeleVuer 连接
        if tv_wrapper is not None:
            try:
                tv_wrapper.close()
                logger_mp.info("✓ TeleVuer connection closed")
            except Exception as e:
                logger_mp.error(f"Failed to close TeleVuer: {e}")
        sys.exit(0)