#数据集划分与预处理
import os
import shutil
import random
from PIL import Image
import numpy as np
from tqdm import tqdm

# --- 配置 (修改你的原始数据路径) ---
RAW_DATA_PATH = r"D:\CV_Project\CVC-ClinicDB\PNG"  # <--- 改这里！！！
TARGET_PATH = r"./data"
IMG_SIZE = (224, 224)  # Swin-Unet 必须是 224


def process_and_split():
    if os.path.exists(TARGET_PATH): shutil.rmtree(TARGET_PATH)

    # 1. 寻找原图和Mask路径
    img_src = os.path.join(RAW_DATA_PATH, "Original")
    mask_src = os.path.join(RAW_DATA_PATH, "Ground Truth")

    # 容错：如果文件夹名字不对，尝试自动寻找
    if not os.path.exists(img_src):
        for d in os.listdir(RAW_DATA_PATH):
            if "Original" in d or "images" in d: img_src = os.path.join(RAW_DATA_PATH, d)
            if "Ground" in d or "masks" in d: mask_src = os.path.join(RAW_DATA_PATH, d)

    print(f"源数据路径: {img_src}")

    # 2. 读取并乱序
    files = [f for f in os.listdir(img_src) if f.endswith(('.png', '.jpg', '.tif'))]
    random.seed(42)
    random.shuffle(files)

    # 3. 划分索引
    total = len(files)
    n_train = int(total * 0.7)
    n_val = int(total * 0.2)

    splits = {
        'train': files[:n_train],
        'val': files[n_train:n_train + n_val],
        'test': files[n_train + n_val:]
    }

    # 4. 处理并保存
    print("开始处理数据 (Resize to 224x224)...")
    for mode, file_list in splits.items():
        save_img_dir = os.path.join(TARGET_PATH, mode, "images")
        save_mask_dir = os.path.join(TARGET_PATH, mode, "masks")
        os.makedirs(save_img_dir, exist_ok=True)
        os.makedirs(save_mask_dir, exist_ok=True)

        for name in tqdm(file_list, desc=mode):
            # 处理图片
            img = Image.open(os.path.join(img_src, name)).convert('RGB')
            img = img.resize(IMG_SIZE, Image.BICUBIC)
            img.save(os.path.join(save_img_dir, name.replace('.tif', '.png')))

            # 处理 Mask (尝试不同后缀)
            mask_name = name
            if not os.path.exists(os.path.join(mask_src, mask_name)):
                mask_name = name.replace('.png', '.tif')  # CVC 常见情况

            if os.path.exists(os.path.join(mask_src, mask_name)):
                mask = Image.open(os.path.join(mask_src, mask_name)).convert('L')
                mask = mask.resize(IMG_SIZE, Image.NEAREST)
                # 二值化
                mask_np = np.array(mask)
                mask_np = np.where(mask_np > 127, 255, 0).astype(np.uint8)
                Image.fromarray(mask_np).save(os.path.join(save_mask_dir, name.replace('.tif', '.png')))

    print("✅ 数据准备完成！")


if __name__ == "__main__":
    process_and_split()