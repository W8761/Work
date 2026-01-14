"""
训练改进版 CA-TransUNet 模型
解决性能下降问题

改进点：
1. 只在通道数>=32的跳跃连接处应用CA
2. 使用改进的CA模块（动态reduction，残差连接）
3. 保留原始skip特征信息
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MedicalDataset
from networks.transunet_ca_improved import ImprovedCATransUNet
import os


# 配置（与train_transunet.py保持一致，确保公平对比）
TRAIN_IMG = './data/train/images'
TRAIN_MASK = './data/train/masks'
VAL_IMG = './data/val/images'
VAL_MASK = './data/val/masks'

BATCH_SIZE = 4  # CA-TransUNet较大，使用较小的batch size
LR = 1e-4  # 使用与改进模型相同的学习率
EPOCHS = 150  # 增加训练轮数，因为CA模块需要更多时间收敛
DEVICE = "cpu"  # 使用CPU


def dice_loss(pred, target, smooth=1e-5):
    """Dice Loss函数"""
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    denom = pred_flat.pow(2).sum() + target_flat.pow(2).sum()
    dice = (2. * intersection + smooth) / (denom + smooth)
    return 1.0 - dice


def train():
    # 数据（使用7:2:1划分的数据集）
    train_loader = DataLoader(
        MedicalDataset(TRAIN_IMG, TRAIN_MASK, 'train'),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        MedicalDataset(VAL_IMG, VAL_MASK, 'val'),
        batch_size=1, shuffle=False
    )
    
    # 模型（改进版 CA-TransUNet）
    model = ImprovedCATransUNet(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,  # 使用较小的embed_dim (原始768较大)
        depth=8,  # 使用较小的depth (原始12较大)
        num_heads=6,  # embed_dim / 64
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_channels=[128, 64, 32, 16],  # 简化的解码器通道数
        ca_reduction=16  # 改进：使用更小的reduction，更适合小通道数
    ).to(DEVICE)
    
    # 优化器和损失函数（与改进模型保持一致）
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    bce_criterion = nn.BCEWithLogitsLoss()
    lambda_dice = 1.0
    
    # 学习率调度器（可选，帮助模型更好收敛）
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=10, verbose=True
    )
    
    best_loss = float('inf')
    
    print("开始训练改进版 CA-TransUNet 模型...")
    print(f"训练配置: Batch Size={BATCH_SIZE}, LR={LR}, Epochs={EPOCHS}")
    print(f"损失函数: BCE + Dice (λ={lambda_dice})")
    print(f"数据划分: 7:2:1 (train:val:test)")
    print(f"改进点:")
    print(f"  - 只在通道数>=32的跳跃连接处应用CA")
    print(f"  - 使用改进的CA模块（动态reduction，残差连接）")
    print(f"  - 保留原始skip特征信息")
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"可训练参数: {trainable_params:,}")
    
    # 统计CA应用情况
    ca_layers = sum(1 for block in model.decoder_blocks if block.use_ca)
    print(f"应用CA的层数: {ca_layers}/{len(model.decoder_blocks)}")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        train_bce_loss = 0
        train_dice_loss = 0
        
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            
            # 前向传播
            out = model(img)
            
            # 计算损失（BCE + Dice）
            bce_loss = bce_criterion(out, mask)
            probs = torch.sigmoid(out)
            d_loss = dice_loss(probs, mask)
            loss = bce_loss + lambda_dice * d_loss
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_bce_loss += bce_loss.item()
            train_dice_loss += d_loss.item()
        
        # 验证
        model.eval()
        val_loss = 0
        val_bce_loss = 0
        val_dice_loss = 0
        
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                out = model(img)
                
                bce_loss = bce_criterion(out, mask)
                probs = torch.sigmoid(out)
                d_loss = dice_loss(probs, mask)
                loss = bce_loss + lambda_dice * d_loss
                
                val_loss += loss.item()
                val_bce_loss += bce_loss.item()
                val_dice_loss += d_loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_val_bce = val_bce_loss / len(val_loader)
        avg_val_dice = val_dice_loss / len(val_loader)
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"Epoch {epoch + 1}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} (BCE: {avg_val_bce:.4f}, Dice: {avg_val_dice:.4f}) | "
              f"LR: {current_lr:.6f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_catransunet_improved.pth')
            print("🎉 保存最佳改进版CA-TransUNet模型")
    
    print("\n训练完成！")
    print(f"最佳验证损失: {best_loss:.4f}")
    print(f"模型已保存至: best_catransunet_improved.pth")
    print("\n改进说明:")
    print("1. 只在通道数>=32的层应用CA，避免小特征图上的信息损失")
    print("2. 使用动态reduction参数，更适合小通道数")
    print("3. CA模块使用残差连接，保留原始特征信息")
    print("4. 增加训练轮数，确保CA模块充分训练")


if __name__ == "__main__":
    train()

