"""
改进版 CA-TransUNet 模型实现
解决性能下降问题

改进策略：
1. 只在通道数>=32的跳跃连接处应用CA
2. 使用改进的CA模块（动态reduction，残差连接）
3. 保留原始skip特征信息
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .transunet_ca import ViTEncoder, PatchEmbedding, TransformerBlock


class ImprovedCoordAtt(nn.Module):
    """改进的 Coordinate Attention 模块
    针对小通道数优化 reduction 参数
    """
    def __init__(self, inp, oup, reduction=16):  # 默认改为16，更适合小通道数
        super(ImprovedCoordAtt, self).__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))

        # 动态调整 reduction，确保中间通道数不会太小
        if inp < 32:
            reduction = max(4, inp // 4)  # 对于小通道数，使用更小的reduction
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

        # 使用残差连接，保留原始信息
        out = identity + identity * a_w * a_h * 0.5  # 加权融合
        return out


class ImprovedCADecoderBlock(nn.Module):
    """改进的带 Coordinate Attention 的解码器块
    
    改进点：
    1. 使用残差连接保留原始skip特征
    2. 只在通道数>=32的层应用CA（避免小特征图上的信息损失）
    3. 使用改进的CA模块
    """
    
    def __init__(self, in_channels, out_channels, skip_channels=0, reduction=16, use_ca=True):
        super().__init__()
        self.skip_channels = skip_channels
        self.use_ca = use_ca and skip_channels >= 32  # 只在通道数>=32时使用CA
        
        # Coordinate Attention 模块（只在合适的情况下应用）
        if self.use_ca:
            self.ca = ImprovedCoordAtt(inp=skip_channels, oup=skip_channels, reduction=reduction)
        
        # 卷积层（处理拼接后的特征）
        self.conv1 = nn.Conv2d(in_channels + skip_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x, skip=None):
        """
        Args:
            x: 上采样后的特征 [B, in_channels, H, W]
            skip: 跳跃连接特征 [B, skip_channels, H, W]
        
        Returns:
            out: 输出特征 [B, out_channels, H, W]
        """
        if skip is not None:
            # 如果使用CA，应用注意力；否则直接使用原始skip
            if self.use_ca:
                skip_attended = self.ca(skip)
            else:
                skip_attended = skip
            
            # 加权特征 + 上采样特征 -> 拼接
            x = torch.cat([x, skip_attended], dim=1)
        
        # 拼接后 -> 卷积
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class ImprovedCATransUNet(nn.Module):
    """
    改进版 CA-TransUNet 模型
    
    改进策略：
    1. 只在通道数>=32的跳跃连接处应用CA
    2. 使用改进的CA模块（动态reduction，残差连接）
    3. 保留原始skip特征信息
    """
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1,
                 decoder_channels=[256, 128, 64, 32], ca_reduction=16):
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
            nn.Conv2d(embed_dim, decoder_channels[3], kernel_size=1),  # 第1个skip (浅层, 16通道)
            nn.Conv2d(embed_dim, decoder_channels[2], kernel_size=1),  # 第2个skip (中层, 32通道)
            nn.Conv2d(embed_dim, decoder_channels[1], kernel_size=1),  # 第3个skip (深层, 64通道)
        ])
        
        # 解码器（使用改进的DecoderBlock）
        # 只在通道数>=32的层应用CA
        self.decoder_blocks = nn.ModuleList([
            ImprovedCADecoderBlock(
                decoder_channels[i], 
                decoder_channels[i+1], 
                skip_channels=decoder_channels[len(decoder_channels)-1-i],
                reduction=ca_reduction,
                use_ca=(decoder_channels[len(decoder_channels)-1-i] >= 32)  # 只在>=32通道时使用CA
            )
            for i in range(len(decoder_channels)-1)
        ])
        
        # 最终输出层
        self.final = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)
    
    def forward(self, x):
        # 如果输入是单通道，转换为3通道
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # 确保输入尺寸正确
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

