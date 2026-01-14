#处理 CVC-ClinicDB 原始数据
import os
import shutil
from PIL import Image
import numpy as np
from tqdm import tqdm

# --- 1. 配置路径 (请修改为你下载的真实路径) ---
RAW_DATA_PATH = r"D:\CV_Project\CVC-ClinicDB\PNG"
# 假设该文件夹下有 'Original' 和 'Ground Truth' 两个子文件夹
# 如果下载的版本不一样，请手动修改下面的文件夹名

TARGET_PATH = r"./data"  # 准备好的数据放这里

# Swin-Unet 必须使用 224x224
IMG_SIZE = (224, 224)


def process_cvc():
    # 清理旧数据
    if os.path.exists(TARGET_PATH):
        shutil.rmtree(TARGET_PATH)

    img_save_dir = os.path.join(TARGET_PATH, "images")
    mask_save_dir = os.path.join(TARGET_PATH, "masks")
    os.makedirs(img_save_dir, exist_ok=True)
    os.makedirs(mask_save_dir, exist_ok=True)

    print(f"🚀 开始处理 CVC-ClinicDB 数据集...")
    print(f"目标尺寸: {IMG_SIZE}")

    # 自动寻找可能的文件夹名字 (不同下载源名字可能不同)
    img_folders = ["Original", "images", "CVC-ClinicDB/Original"]
    mask_folders = ["Ground Truth", "masks", "CVC-ClinicDB/Ground Truth"]

    src_img_dir = None
    src_mask_dir = None

    # 找原图文件夹
    for d in img_folders:
        path = os.path.join(RAW_DATA_PATH, d)
        if os.path.exists(path):
            src_img_dir = path
            break

    # 找标签文件夹
    for d in mask_folders:
        path = os.path.join(RAW_DATA_PATH, d)
        if os.path.exists(path):
            src_mask_dir = path
            break

    if not src_img_dir or not src_mask_dir:
        print(f"❌ 错误: 在 {RAW_DATA_PATH} 下没找到 Original 或 Ground Truth 文件夹。")
        print("请手动检查文件夹名字并修改代码里的 img_folders 列表。")
        return

    # 获取文件列表
    valid_exts = ['.png', '.jpg', '.jpeg', '.tif', '.bmp']
    files = [f for f in os.listdir(src_img_dir) if os.path.splitext(f)[1].lower() in valid_exts]

    count = 0
    for file_name in tqdm(files):
        # 1. 处理原图
        img_path = os.path.join(src_img_dir, file_name)
        img = Image.open(img_path).convert('RGB')  # 确保是 RGB
        img = img.resize(IMG_SIZE, Image.BICUBIC)  # 双线性插值缩放

        # 2. 处理 Mask
        # CVC 数据集通常原图和Mask文件名一致，或者Mask也是 .png/.tif
        # 如果文件名不一致，可以在这里加逻辑
        mask_path = os.path.join(src_mask_dir, file_name)

        # 容错：有些下载源 mask 是 .tif 而原图是 .png
        if not os.path.exists(mask_path):
            mask_path = os.path.join(src_mask_dir, file_name.replace('.png', '.tif'))

        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert('L')  # 转灰度
            mask = mask.resize(IMG_SIZE, Image.NEAREST)  # 最近邻插值 (防止产生新的像素值)

            # 确保是 0/255 二值图
            mask_np = np.array(mask)
            # 如果最大值是1，乘以255；如果是其他乱七八糟的值，做二值化处理
            mask_np = np.where(mask_np > 127, 255, 0).astype(np.uint8)
            mask = Image.fromarray(mask_np)

            # 保存
            save_name = f"{count:04d}.png"  # 重命名为 0001.png 方便管理
            img.save(os.path.join(img_save_dir, save_name))
            mask.save(os.path.join(mask_save_dir, save_name))

            count += 1

    print(f"✅ 处理完成！共整理了 {count} 张图片。")
    print(f"数据已保存至: {TARGET_PATH}")


if __name__ == "__main__":
    process_cvc()