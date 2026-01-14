"""
简单排查：查看改进模型 (SwinUnet + CA) 在一张测试图上的输出概率范围和前景比例
"""
import os
import torch
import numpy as np

from dataset import MedicalDataset
from networks.vision_transformer import SwinUnet


def main():
    DEVICE = "cpu"  # 强制用 CPU，避免 CUDA 兼容问题

    TEST_IMG = "./data/test/images"
    TEST_MASK = "./data/test/masks"
    CKPT_PATH = "./best_swin_ca.pth"
    PRETRAINED_PATH = "./pretrained_ckpt/swin_tiny_patch4_window7_224.pth"

    print(f"使用设备: {DEVICE}")

    # 加载测试数据
    dataset = MedicalDataset(TEST_IMG, TEST_MASK, mode="test")
    print(f"测试集大小: {len(dataset)}")
    if len(dataset) == 0:
        print("❌ 测试集为空，请检查 data/test 路径。")
        return

    img, mask = dataset[0]
    img = img.unsqueeze(0).to(DEVICE)
    mask_np = mask.squeeze().numpy()

    # 初始化改进模型（带 CA）
    model = SwinUnet(
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=7,
    ).to(DEVICE)

    # 先加载 ImageNet 预训练（可选）
    if os.path.exists(PRETRAINED_PATH):
        print(f"加载预训练权重: {PRETRAINED_PATH}")
        pretrained_dict = torch.load(PRETRAINED_PATH, map_location=DEVICE)
        if "model" in pretrained_dict:
            pretrained_dict = pretrained_dict["model"]
        model_dict = model.state_dict()
        filtered = {
            k: v
            for k, v in pretrained_dict.items()
            if k in model_dict and v.shape == model_dict[k].shape
        }
        model_dict.update(filtered)
        model.load_state_dict(model_dict, strict=False)

    # 再加载你训练好的 best_swin_ca.pth
    if os.path.exists(CKPT_PATH):
        print(f"加载改进模型权重: {CKPT_PATH}")
        state = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(state, strict=False)
    else:
        print(f"❌ 未找到 {CKPT_PATH}，只用预训练权重测试。")

    model.eval()
    with torch.no_grad():
        out = model(img)  # (1, 1, H, W)
        prob = torch.sigmoid(out)
        prob_np = prob.squeeze().cpu().numpy()

    print(f"prob min: {prob_np.min():.6f}, max: {prob_np.max():.6f}")
    fg_ratio = (prob_np > 0.5).mean()
    print(f"前景像素比例 (prob>0.5): {fg_ratio:.6f}")

    # 再看一下阈值化后的预测和 GT 的前景比例
    pred_bin = (prob_np > 0.5).astype(np.uint8)
    gt_bin = (mask_np > 0.5).astype(np.uint8)
    print(f"pred 前景像素数: {pred_bin.sum()}, GT 前景像素数: {gt_bin.sum()}")


if __name__ == "__main__":
    main()


