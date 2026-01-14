"""
原始 Swin-Unet 模型（不带 Coordinate Attention）
用于对比实验
"""
import copy
import torch
import torch.nn as nn
from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys


class SwinUnetBaseline(nn.Module):
    """原始 Swin-Unet，不带 Coordinate Attention"""
    
    def __init__(self, config=None, img_size=224, num_classes=1, zero_head=False, vis=False, **kwargs):
        super(SwinUnetBaseline, self).__init__()
        
        # 兼容性处理（与 vision_transformer.py 相同）
        if config is None:
            from yacs.config import CfgNode as CN
            config = CN()
            config.DATA = CN()
            config.DATA.IMG_SIZE = img_size
            config.MODEL = CN()
            config.MODEL.SWIN = CN()
            config.MODEL.DROP_RATE = kwargs.get('drop_rate', 0.0)
            config.MODEL.DROP_PATH_RATE = kwargs.get('drop_path_rate', 0.1)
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
        
        self.num_classes = num_classes
        self.zero_head = zero_head
        self.config = config
        
        # 只使用 SwinTransformerSys，不添加 CA
        self.swin_unet = SwinTransformerSys(
            img_size=config.DATA.IMG_SIZE,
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
            use_checkpoint=config.TRAIN.USE_CHECKPOINT
        )
    
    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # 直接输出，不添加 CA
        logits = self.swin_unet(x)
        return logits
    
    def load_from(self, config):
        """加载预训练权重（与 vision_transformer.py 相同）"""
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
            
            msg = self.swin_unet.load_state_dict(full_dict, strict=False)
            print("---pretrained weight loaded---")
            print("missing_keys:", set(msg.missing_keys))
            print("unexpected_keys:", set(msg.unexpected_keys))

