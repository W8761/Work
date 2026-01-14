#训练脚本
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MedicalDataset
# 引入官方代码里的配置和模型
from networks.vision_transformer import SwinUnet
from config import get_config  # 如果官方包里有 config.py
import argparse
import logging
import os
import random
import numpy as np
import torch.backends.cudnn as cudnn

# --- 配置 ---
TRAIN_IMG = './data/train/images'
TRAIN_MASK = './data/train/masks'
VAL_IMG = './data/val/images'
VAL_MASK = './data/val/masks'
PRETRAINED_PATH = './pretrained_ckpt/swin_tiny_patch4_window7_224.pth'

BATCH_SIZE = 8  # 显存小就改 4
# 改用更稳定的学习率，配合 AdamW 优化器
LR = 1e-4
EPOCHS = 100

# 注意：当前环境的 CUDA 与显卡不兼容，这里强制使用 CPU 训练
DEVICE = "cpu"


def dice_loss(pred, target, smooth: float = 1e-5):
    """
    二值 Dice Loss，pred 为概率 (0~1)，target 为 0/1 掩码。
    这里按整体前景计算一个全局 Dice，避免网络收敛到“全背景”。
    """
    # 展平成一维
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)

    intersection = (pred_flat * target_flat).sum()
    denom = pred_flat.pow(2).sum() + target_flat.pow(2).sum()
    dice = (2. * intersection + smooth) / (denom + smooth)
    return 1.0 - dice


def train():
    # 1. 数据
    train_loader = DataLoader(MedicalDataset(TRAIN_IMG, TRAIN_MASK, 'train'),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(MedicalDataset(VAL_IMG, VAL_MASK, 'val'),
                            batch_size=1, shuffle=False)

    # 2. 模型 (Swin-Tiny 配置)
    # img_size=224, patch_size=4, in_chans=3, num_classes=1, embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24], window_size=7
    model = SwinUnet(img_size=224, patch_size=4, in_chans=3, num_classes=1,
                     embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                     window_size=7).to(DEVICE)

    # 3. 加载预训练权重 (关键！)
    if os.path.exists(PRETRAINED_PATH):
        print(f"正在加载预训练权重: {PRETRAINED_PATH}")
        pretrained_dict = torch.load(PRETRAINED_PATH, map_location=DEVICE)

        # 过滤掉不匹配的键 (比如我们的 ca_skips 是新加的，head 是要改的)
        model_dict = model.state_dict()
        # Swin 官方权重里的 key 可能带 'model.' 前缀，也可能不带，需要处理
        if 'model' in pretrained_dict: pretrained_dict = pretrained_dict['model']

        # 剔除形状不匹配的 (head) 和 我们新加的 (ca_skips)
        pretrained_dict = {k: v for k, v in pretrained_dict.items()
                           if k in model_dict and v.shape == model_dict[k].shape}

        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)  # strict=False 允许我们加新模块
        print("✅ 预训练权重加载成功！(跳过了新加的 CA 模块)")
    else:
        print("⚠️ 警告: 未找到预训练权重，训练将非常困难！")

    # 4. 优化器与损失函数
    # 使用 AdamW + 小学习率，使包含 CA 的模型更稳定地收敛
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    bce_criterion = nn.BCEWithLogitsLoss()
    lambda_dice = 1.0  # Dice Loss 权重，可以按需要调整

    best_loss = float('inf')

    print("开始训练...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)

            optimizer.zero_grad()
            logits = model(img)

            # BCE with logits
            bce_loss = bce_criterion(logits, mask)
            # Dice loss 基于概率
            probs = torch.sigmoid(logits)
            d_loss = dice_loss(probs, mask)

            loss = bce_loss + lambda_dice * d_loss
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                logits = model(img)
                bce_loss = bce_criterion(logits, mask)
                probs = torch.sigmoid(logits)
                d_loss = dice_loss(probs, mask)
                loss = bce_loss + lambda_dice * d_loss
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch + 1} | Train: {train_loss / len(train_loader):.4f} | Val: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_swin_ca.pth')
            print("🎉 保存最佳模型")


if __name__ == "__main__":
    train()