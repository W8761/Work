"""
训练 Baseline Swin-Unet 模型（不带CA）
用于对比实验
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MedicalDataset
from networks.swin_unet_baseline import SwinUnetBaseline
import os

# 配置
TRAIN_IMG = './data/train/images'
TRAIN_MASK = './data/train/masks'
VAL_IMG = './data/val/images'
VAL_MASK = './data/val/masks'
PRETRAINED_PATH = './pretrained_ckpt/swin_tiny_patch4_window7_224.pth'

BATCH_SIZE = 8
LR = 0.01
EPOCHS = 100

# 注意：你的显卡 CUDA 计算能力与当前 PyTorch 版本不兼容，
# torch.cuda.is_available() 虽然为 True，但实际无法运行 CUDA kernel。
# 为避免 RuntimeError: no kernel image is available...，这里强制使用 CPU 训练。
DEVICE = 'cpu'


def train():
    # 数据
    train_loader = DataLoader(
        MedicalDataset(TRAIN_IMG, TRAIN_MASK, 'train'),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        MedicalDataset(VAL_IMG, VAL_MASK, 'val'),
        batch_size=1, shuffle=False
    )
    
    # 模型（Baseline，不带CA）
    model = SwinUnetBaseline(
        img_size=224, patch_size=4, in_chans=3, num_classes=1,
        embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
        window_size=7
    ).to(DEVICE)
    
    # 加载预训练权重
    if os.path.exists(PRETRAINED_PATH):
        print(f"正在加载预训练权重: {PRETRAINED_PATH}")
        pretrained_dict = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        if 'model' in pretrained_dict:
            pretrained_dict = pretrained_dict['model']
        
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items()
                          if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict, strict=False)
        print("✅ 预训练权重加载成功！")
    else:
        print("⚠️ 警告: 未找到预训练权重")
    
    # 优化器和损失函数
    optimizer = optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    best_loss = float('inf')
    
    print("开始训练 Baseline 模型...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            out = model(img)
            loss = criterion(out, mask)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # 验证
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                out = model(img)
                val_loss += criterion(out, mask).item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"Epoch {epoch + 1}/{EPOCHS} | Train: {train_loss / len(train_loader):.4f} | Val: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_swin_baseline.pth')
            print("🎉 保存最佳Baseline模型")
    
    print("训练完成！")


if __name__ == "__main__":
    train()

