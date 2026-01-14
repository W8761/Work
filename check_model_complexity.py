"""
检查模型复杂度和数据集大小
"""
import os
import torch
from networks.unet import UNet
from networks.swin_unet_baseline import SwinUnetBaseline
from networks.vision_transformer import SwinUnet

# 检查数据集大小
train_dir = './data/train/images'
val_dir = './data/val/images'
test_dir = './data/test/images'

train_count = len(os.listdir(train_dir)) if os.path.exists(train_dir) else 0
val_count = len(os.listdir(val_dir)) if os.path.exists(val_dir) else 0
test_count = len(os.listdir(test_dir)) if os.path.exists(test_dir) else 0

print("="*60)
print("数据集规模分析")
print("="*60)
print(f"训练集样本数: {train_count}")
print(f"验证集样本数: {val_count}")
print(f"测试集样本数: {test_count}")
print(f"总样本数: {train_count + val_count + test_count}")
print()

# 计算模型参数量
print("="*60)
print("模型参数量对比")
print("="*60)

# U-Net
unet = UNet(n_channels=3, n_classes=1)
unet_params = sum(p.numel() for p in unet.parameters())
unet_trainable = sum(p.numel() for p in unet.parameters() if p.requires_grad)
print(f"U-Net:")
print(f"  总参数量: {unet_params:,} ({unet_params/1e6:.2f}M)")
print(f"  可训练参数: {unet_trainable:,}")
print()

# Swin-Unet Baseline
baseline = SwinUnetBaseline(
    img_size=224, patch_size=4, in_chans=3, num_classes=1,
    embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
    window_size=7
)
baseline_params = sum(p.numel() for p in baseline.parameters())
baseline_trainable = sum(p.numel() for p in baseline.parameters() if p.requires_grad)
print(f"Swin-Unet (Baseline):")
print(f"  总参数量: {baseline_params:,} ({baseline_params/1e6:.2f}M)")
print(f"  可训练参数: {baseline_trainable:,}")
print()

# Swin-Unet+CA
improved = SwinUnet(
    img_size=224, patch_size=4, in_chans=3, num_classes=1,
    embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
    window_size=7
)
improved_params = sum(p.numel() for p in improved.parameters())
improved_trainable = sum(p.numel() for p in improved.parameters() if p.requires_grad)
print(f"Swin-Unet+CA (Improved):")
print(f"  总参数量: {improved_params:,} ({improved_params/1e6:.2f}M)")
print(f"  可训练参数: {improved_trainable:,}")
print()

# 参数量对比
print("="*60)
print("参数量对比分析")
print("="*60)
print(f"U-Net vs Swin-Unet: {baseline_params/unet_params:.2f}x")
print(f"U-Net vs Swin-Unet+CA: {improved_params/unet_params:.2f}x")
print()

# 参数/样本比
print("="*60)
print("参数/样本比例（经验法则：应该 < 10）")
print("="*60)
print(f"U-Net: {unet_params/train_count:.2f}")
print(f"Swin-Unet: {baseline_params/train_count:.2f}")
print(f"Swin-Unet+CA: {improved_params/train_count:.2f}")
print()
print("⚠️  如果比例 > 10，说明模型相对于数据过复杂，容易过拟合")

