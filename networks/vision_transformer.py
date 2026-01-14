#改进的 SwinUnet 包装类
# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math
from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np
from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# --- 1. Coordinate Attention 模块 ---
#同时关注通道和空间位置、使用水平和垂直方向的池化、生成空间感知的注意力权重
class CoordAtt(nn.Module):
    def __init__(self, inp, oup, reduction=32):
        super(CoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        mip = max(8, inp // reduction)

        self.conv1 = nn.Conv2d(inp, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()

        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_w * a_h
        return out


# --- 2. 兼容版 SwinUnet ---
class SwinUnet(nn.Module):
    # 修改了 __init__，增加了 **kwargs 来接收 patch_size 等参数
    def __init__(self, config=None, img_size=224, num_classes=21843, zero_head=False, vis=False, **kwargs):
        super(SwinUnet, self).__init__()

        # --- [关键修改] 兼容性处理开始 ---
        # 如果 train.py 没有传 config，而是传了 patch_size 等参数
        # 我们在这里手动构建一个临时的 config 对象
        if config is None:
            from yacs.config import CfgNode as CN
            config = CN()
            config.DATA = CN()
            config.DATA.IMG_SIZE = img_size
            config.MODEL = CN()
            config.MODEL.SWIN = CN()
            config.MODEL.DROP_RATE = kwargs.get('drop_rate', 0.0)
            config.MODEL.DROP_PATH_RATE = kwargs.get('drop_path_rate', 0.1)

            # 从 kwargs 中提取参数，如果没传则使用默认值
            config.MODEL.SWIN.PATCH_SIZE = kwargs.get('patch_size', 4)
            config.MODEL.SWIN.IN_CHANS = kwargs.get('in_chans', 3)
            config.MODEL.SWIN.EMBED_DIM = kwargs.get('embed_dim', 96)
            config.MODEL.SWIN.DEPTHS = kwargs.get('depths', [2, 2, 6, 2])
            config.MODEL.SWIN.NUM_HEADS = kwargs.get('num_heads', [3, 6, 12, 24])
            config.MODEL.SWIN.WINDOW_SIZE = kwargs.get('window_size', 7)
            config.MODEL.SWIN.MLP_RATIO = kwargs.get('mlp_ratio', 4.)
            config.MODEL.SWIN.QKV_BIAS = kwargs.get('qkv_bias', True)
            config.MODEL.SWIN.QK_SCALE = kwargs.get('qk_scale', None)
            config.MODEL.SWIN.APE = kwargs.get('ape', False)
            config.MODEL.SWIN.PATCH_NORM = kwargs.get('patch_norm', True)
            config.TRAIN = CN()
            config.TRAIN.USE_CHECKPOINT = False
        # --- 兼容性处理结束 ---

        self.num_classes = num_classes
        self.zero_head = zero_head
        self.config = config

        self.swin_unet = SwinTransformerSys(img_size=config.DATA.IMG_SIZE,
                                            patch_size=config.MODEL.SWIN.PATCH_SIZE,
                                            in_chans=config.MODEL.SWIN.IN_CHANS,
                                            num_classes=self.num_classes,
                                            embed_dim=config.MODEL.SWIN.EMBED_DIM,
                                            depths=config.MODEL.SWIN.DEPTHS,
                                            num_heads=config.MODEL.SWIN.NUM_HEADS,
                                            window_size=config.MODEL.SWIN.WINDOW_SIZE,
                                            mlp_ratio=config.MODEL.SWIN.MLP_RATIO,
                                            qkv_bias=config.MODEL.SWIN.QKV_BIAS,
                                            qk_scale=config.MODEL.SWIN.QK_SCALE,
                                            drop_rate=config.MODEL.DROP_RATE,
                                            drop_path_rate=config.MODEL.DROP_PATH_RATE,
                                            ape=config.MODEL.SWIN.APE,
                                            patch_norm=config.MODEL.SWIN.PATCH_NORM,
                                            use_checkpoint=config.TRAIN.USE_CHECKPOINT)

        # Coordinate Attention
        # 这里的输入通道应该是 num_classes (即分割的类别数)
        self.coord_att = CoordAtt(inp=num_classes, oup=num_classes, reduction=32)

    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        # 原始输出
        logits = self.swin_unet(x)

        # 加入 Coordinate Attention 增强
        logits = self.coord_att(logits)

        return logits

    def load_from(self, config):
        pretrained_path = config.MODEL.PRETRAIN_CKPT
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            if "model" not in pretrained_dict:
                print("---start load pretrained modle by splitting---")
                pretrained_dict = {k[17:]: v for k, v in pretrained_dict.items()}
                for k in list(pretrained_dict.keys()):
                    if "output" in k:
                        print("delete key:{}".format(k))
                        del pretrained_dict[k]
                msg = self.swin_unet.load_state_dict(pretrained_dict, strict=False)
                return
            pretrained_dict = pretrained_dict['model']
            print("---start load pretrained modle of swin encoder---")

            model_dict = self.swin_unet.state_dict()
            full_dict = copy.deepcopy(pretrained_dict)
            for k, v in pretrained_dict.items():
                if "layers." in k:
                    current_layer_num = 3 - int(k[7:8])
                    current_k = "layers_up." + str(current_layer_num) + k[8:]
                    full_dict.update({current_k: v})
            for k in list(full_dict.keys()):
                if k in model_dict:
                    if full_dict[k].shape != model_dict[k].shape:
                        print("delete:{};shape pretrain:{};shape model:{}".format(k, v.shape, model_dict[k].shape))
                        del full_dict[k]

            msg = self.swin_unet.load_state_