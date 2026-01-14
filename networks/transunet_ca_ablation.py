"""
消融实验用 CA-TransUNet 变体
用于验证各个改进点的有效性
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .transunet_ca import ViTEncoder


class CoordAtt(nn.Module):
    """标准 Coordinate Attention 模块"""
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


class AblationDecoderBlock(nn.Module):
    """消融实验用解码器块
    
    参数：
    - use_ca: 是否使用CA
    - selective_ca: 是否选择性应用CA（只在>=32通道时）
    - dynamic_reduction: 是否使用动态reduction
    - residual_ca: 是否使用残差连接
    """
    
    def __init__(self, in_channels, out_channels, skip_channels=0, 
                 reduction=32, use_ca=True, selective_ca=False, 
                 dynamic_reduction=False, residual_ca=False):
        super().__init__()
        self.skip_channels = skip_channels
        
        # 决定是否应用CA
        if use_ca:
            if selective_ca:
                # 选择性CA：只在通道数>=32时使用
                self.use_ca = skip_channels >= 32
            else:
                # 所有层都使用CA
                self.use_ca = True
        else:
            self.use_ca = False
        
        # Coordinate Attention 模块
        if self.use_ca:
            if dynamic_reduction:
                # 动态reduction
                if skip_channels < 32:
                    actual_reduction = max(4, skip_channels // 4)
                else:
                    actual_reduction = reduction
            else:
                # 固定reduction
                actual_reduction = reduction
            
            self.ca = CoordAtt(inp=skip_channels, oup=skip_channels, reduction=actual_reduction)
            self.residual_ca = residual_ca
        else:
            self.ca = None
            self.residual_ca = False
        
        # 卷积层
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x, skip=None):
        if skip is not None:
            if self.use_ca:
                skip_attended = self.ca(skip)
                if self.residual_ca:
                    # 残差连接：保留原始skip信息
                    skip_attended = skip + skip_attended * 0.5
            else:
                skip_attended = skip
            
            x = torch.cat([x, skip_attended], dim=1)
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class AblationCATransUNet(nn.Module):
    """
    消融实验用 CA-TransUNet 模型
    
    参数：
    - use_ca: 是否使用CA
    - selective_ca: 是否选择性应用CA（只在>=32通道时）
    - dynamic_reduction: 是否使用动态reduction
    - residual_ca: 是否使用残差连接
    """
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1,
                 decoder_channels=[256, 128, 64, 32], ca_reduction=32,
                 use_ca=True, selective_ca=False, dynamic_reduction=False, residual_ca=False):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # ViT编码器
        self.encoder = ViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )
        
        # 将ViT特征投影到解码器通道
        self.proj_layer = nn.Conv2d(embed_dim, decoder_channels[0], kernel_size=1)
        
        # 跳跃连接投影层
        self.skip_projs = nn.ModuleList([
            nn.Conv2d(embed_dim, decoder_channels[3], kernel_size=1),
            nn.Conv2d(embed_dim, decoder_channels[2], kernel_size=1),
            nn.Conv2d(embed_dim, decoder_channels[1], kernel_size=1),
        ])
        
        # 解码器（使用消融实验DecoderBlock）
        self.decoder_blocks = nn.ModuleList([
            AblationDecoderBlock(
                decoder_channels[i], 
                decoder_channels[i+1], 
                skip_channels=decoder_channels[len(decoder_channels)-1-i],
                reduction=ca_reduction,
                use_ca=use_ca,
                selective_ca=selective_ca,
                dynamic_reduction=dynamic_reduction,
                residual_ca=residual_ca
            )
            for i in range(len(decoder_channels)-1)
        ])
        
        # 最终输出层
        self.final = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)
    
    def forward(self, x):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        if x.shape[2] != self.img_size or x.shape[3] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        # ViT编码器
        x_encoded, hidden_states, patch_h, patch_w = self.encoder(x)
        
        # 提取不同层的特征用于跳跃连接
        depth = len(hidden_states)
        indices = [
            max(0, depth // 4 - 1),
            max(0, depth // 2 - 1),
            max(0, 3 * depth // 4 - 1),
            depth - 1
        ]
        
        skip_features = [hidden_states[i] for i in indices[:3]]
        bottleneck = hidden_states[indices[3]]
        
        def reshape_to_2d(x, h, w):
            B, N, C = x.shape
            x = x.transpose(1, 2).reshape(B, C, h, w)
            return x
        
        # 瓶颈层
        bottleneck_2d = reshape_to_2d(bottleneck, patch_h, patch_w)
        x = self.proj_layer(bottleneck_2d)
        
        # 跳跃连接特征
        skip_features_2d = []
        for i, skip_feat in enumerate(skip_features):
            skip_2d = reshape_to_2d(skip_feat, patch_h, patch_w)
            skip_2d = self.skip_projs[i](skip_2d)
            skip_features_2d.append(skip_2d)
        
        # 解码器路径
        for i, decoder_block in enumerate(self.decoder_blocks):
            if i < len(skip_features_2d):
                skip = skip_features_2d[i]
                target_h, target_w = skip.shape[2:]
                x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
            else:
                x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
                skip = None
            
            x = decoder_block(x, skip)
        
        # 上采样到原始图像尺寸
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        # 最终输出
        output = self.final(x)
        return output

