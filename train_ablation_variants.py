"""
训练消融实验的各个变体模型
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import MedicalDataset
from networks.transunet_ca_ablation import AblationCATransUNet
import os
import sys


# 配置
TRAIN_IMG = './data/train/images'
TRAIN_MASK = './data/train/masks'
VAL_IMG = './data/val/images'
VAL_MASK = './data/val/masks'

BATCH_SIZE = 4
LR = 1e-4
EPOCHS = 100
DEVICE = "cpu"


def dice_loss(pred, target, smooth=1e-5):
    """Dice Loss函数"""
    pred_flat = pred.contiguous().view(-1)
    target_flat = target.contiguous().view(-1)
    
    intersection = (pred_flat * target_flat).sum()
    denom = pred_flat.pow(2).sum() + target_flat.pow(2).sum()
    dice = (2. * intersection + smooth) / (denom + smooth)
    return 1.0 - dice


def train_variant(variant_name, use_ca, selective_ca, dynamic_reduction, residual_ca, ca_reduction=32):
    """训练指定变体"""
    # 数据
    train_loader = DataLoader(
        MedicalDataset(TRAIN_IMG, TRAIN_MASK, 'train'),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        MedicalDataset(VAL_IMG, VAL_MASK, 'val'),
        batch_size=1, shuffle=False
    )
    
    # 模型
    model = AblationCATransUNet(
        img_size=224,
        patch_size=16,
        in_channels=3,
        num_classes=1,
        embed_dim=384,
        depth=8,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
        decoder_channels=[128, 64, 32, 16],
        ca_reduction=ca_reduction,
        use_ca=use_ca,
        selective_ca=selective_ca,
        dynamic_reduction=dynamic_reduction,
        residual_ca=residual_ca
    ).to(DEVICE)
    
    # 优化器和损失函数
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    bce_criterion = nn.BCEWithLogitsLoss()
    lambda_dice = 1.0
    
    best_loss = float('inf')
    ckpt_path = f'best_catransunet_{variant_name.lower().replace(" ", "_")}.pth'
    
    print(f"\n开始训练 {variant_name}...")
    print(f"配置: use_ca={use_ca}, selective_ca={selective_ca}, "
          f"dynamic_reduction={dynamic_reduction}, residual_ca={residual_ca}, "
          f"ca_reduction={ca_reduction}")
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,} ({total_params/1e6:.2f}M)")
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            
            out = model(img)
            
            bce_loss = bce_criterion(out, mask)
            probs = torch.sigmoid(out)
            d_loss = dice_loss(probs, mask)
            loss = bce_loss + lambda_dice * d_loss
            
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
                
                bce_loss = bce_criterion(out, mask)
                probs = torch.sigmoid(out)
                d_loss = dice_loss(probs, mask)
                loss = bce_loss + lambda_dice * d_loss
                
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch + 1}/{EPOCHS} | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), ckpt_path)
            print(f"🎉 保存最佳模型: {ckpt_path}")
    
    print(f"\n{variant_name} 训练完成！")
    print(f"最佳验证损失: {best_loss:.4f}")
    print(f"模型已保存至: {ckpt_path}")


def main():
    """主函数：训练所有消融实验变体"""
    print("="*80)
    print("消融实验变体训练")
    print("="*80)
    
    variants = [
        {
            'name': 'v2',
            'use_ca': True,
            'selective_ca': True,
            'dynamic_reduction': False,
            'residual_ca': False,
            'ca_reduction': 32
        },
        {
            'name': 'v3',
            'use_ca': True,
            'selective_ca': True,
            'dynamic_reduction': True,
            'residual_ca': False,
            'ca_reduction': 32
        }
    ]
    
    # Variant 1 和 Variant 4 已经有对应的训练脚本
    print("\n注意：")
    print("- Variant 1 (所有层CA) 请使用 train_catransunet.py")
    print("- Variant 4 (完整改进版) 请使用 train_catransunet_improved.py")
    print("- 本脚本将训练 Variant 2 和 Variant 3")
    
    for variant in variants:
        train_variant(
            variant_name=variant['name'],
            use_ca=variant['use_ca'],
            selective_ca=variant['selective_ca'],
            dynamic_reduction=variant['dynamic_reduction'],
            residual_ca=variant['residual_ca'],
            ca_reduction=variant['ca_reduction']
        )
    
    print("\n" + "="*80)
    print("所有消融实验变体训练完成！")
    print("="*80)
    print("\n训练完成后，运行 ablation_study.py 进行对比实验")


if __name__ == "__main__":
    main()

