"""
转换checkpoint，提取纯净的模型权重
避免Config类依赖问题
"""

import torch
import sys

# 添加路径以导入HybridIKModel
sys.path.insert(0, '/home/wsy/xr_teleoperate/IKNN/2202')

print("导入训练脚本...")
# 先导入训练脚本以便能正确加载Config
from train_hybrid_model import HybridIKModel

print("加载原始checkpoint...")
checkpoint_path = '/home/wsy/xr_teleoperate/IKNN/2202/kga_hybrid.pth'

checkpoint = torch.load(checkpoint_path, map_location='cpu')

print(f"Checkpoint keys: {list(checkpoint.keys())}")

# 提取关键信息
model_state_dict = checkpoint['model_state_dict']
best_val_r2 = checkpoint.get('best_val_r2', 0.0)
r2_per_joint = checkpoint.get('r2_per_joint', [0.0] * 7)

print(f"Best Val R²: {best_val_r2:.4f}")
print(f"R² per joint: {r2_per_joint}")

# 创建新的checkpoint，只包含模型权重和必要信息
new_checkpoint = {
    'model_state_dict': model_state_dict,
    'best_val_r2': best_val_r2,
    'r2_per_joint': r2_per_joint,
    'model_info': {
        'pose_dim': 7,
        'd_model': 128,
        'dropout': 0.1
    }
}

# 保存新的checkpoint
new_path = '/home/wsy/xr_teleoperate/IKNN/2202/kga_hybrid_clean.pth'
torch.save(new_checkpoint, new_path)

print(f"\n✓ 已保存纯净checkpoint到: {new_path}")
print("现在可以使用这个文件，无需担心Config类依赖问题")

# 验证新checkpoint可以正确加载
print("\n验证新checkpoint...")
test_checkpoint = torch.load(new_path, map_location='cpu')
print(f"新checkpoint keys: {list(test_checkpoint.keys())}")

# 测试模型加载
print("\n测试模型加载...")
model = HybridIKModel(
    pose_dim=7,
    d_model=128,
    dropout=0.1
)
model.load_state_dict(test_checkpoint['model_state_dict'])
model.eval()
print("✓ 模型加载成功")
