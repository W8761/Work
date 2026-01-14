#PyTorch Dataset 实现 数据集图片信息增强
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import random
from PIL import Image
import torchvision.transforms.functional as TF


class MedicalDataset(Dataset):#加载图像和掩码
    def __init__(self, img_dir, mask_dir, mode='train'):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.mode = mode
        self.images = sorted(os.listdir(img_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        name = self.images[index]
        img_path = os.path.join(self.img_dir, name)
        mask_path = os.path.join(self.mask_dir, name)

        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        # 再次确保尺寸正确 (双保险)
        image = cv2.resize(image, (224, 224))
        mask = cv2.resize(mask, (224, 224))

        # --- 数据增强 ---
        if self.mode == 'train':
            image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            mask_pil = Image.fromarray(mask)

            # 随机翻转
            if random.random() > 0.5:
                image_pil = TF.hflip(image_pil)
                mask_pil = TF.hflip(mask_pil)
            if random.random() > 0.5:
                image_pil = TF.vflip(image_pil)
                mask_pil = TF.vflip(mask_pil)

            # 随机旋转
            if random.random() > 0.5:
                angle = random.uniform(-20, 20)
                image_pil = TF.rotate(image_pil, angle, interpolation=TF.InterpolationMode.BILINEAR)
                mask_pil = TF.rotate(mask_pil, angle, interpolation=TF.InterpolationMode.NEAREST)

            image = cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)
            mask = np.array(mask_pil)

        # 归一化 & 转 Tensor
        image = image.astype(np.float32) / 255.0
        image = image.transpose((2, 0, 1))  # HWC -> CHW
        mask = mask.astype(np.float32) / 255.0
        mask = np.expand_dims(mask, axis=0)

        return torch.from_numpy(image), torch.from_numpy(mask)