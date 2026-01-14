"""
CA-TransUNet 模型实现（改进版）
在跳跃连接处应用 Coordinate Attention

流程：
1. CNN特征 (Skip) -> [Coordinate Attention] -> 加权特征
2. 加权特征 + 上采样特征 -> 拼接
3. 拼接 -> 卷积
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PatchEmbedding(nn.Module):
    """将图像分割成patches并嵌入"""
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        B, C, H, W = x.shape
        # 确保输入尺寸正确
        if H != self.img_size or W != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        x = self.proj(x)  # B, embed_dim, H/patch_size, W/patch_size
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # B, num_patches, embed_dim
        return x, H, W


class TransformerBlock(nn.Module):
    """Transformer编码器块"""
    
    def __init__(self, embed_dim=768, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        # Self-attention
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP
        x = x + self.mlp(self.norm2(x))
        return x


class ViTEncoder(nn.Module):
    """Vision Transformer编码器"""
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768, 
                 depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # 位置编码
        num_patches = (img_size // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # 初始化位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
    
    def forward(self, x):
        # Patch embedding
        x, H, W = self.patch_embed(x)  # B, num_patches, embed_dim
        
        # 添加位置编码
        x = x + self.pos_embed
        x = self.dropout(x)
        
        # 存储每层的特征用于跳跃连接
        hidden_states = []
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
            hidden_states.append(x)
        
        x = self.norm(x)
        
        return x, hidden_states, H, W


# --- Coordinate Attention 模块 ---
class CoordAtt(nn.Module):
    """Coordinate Attention 模块"""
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


class CADecoderBlock(nn.Module):
    """带 Coordinate Attention 的 TransUNet 解码器块
    
    流程：
    1. Skip特征 -> Coordinate Attention -> 加权特征
    2. 上采样特征 + 加权特征 -> 拼接
    3. 拼接后 -> 卷积
    """
    
    def __init__(self, in_channels, out_channels, skip_channels=0, reduction=32):
        super().__init__()
        self.skip_channels = skip_channels
        
        # Coordinate Attention 模块（应用到跳跃连接）
        if skip_channels > 0:
            self.ca = CoordAtt(inp=skip_channels, oup=skip_channels, reduction=reduction)
        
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
            # Skip特征 -> Coordinate Attention -> 加权特征
            skip_attended = self.ca(skip)
            
            # 加权特征 + 上采样特征 -> 拼接
            x = torch.cat([x, skip_attended], dim=1)
        
        # 拼接后 -> 卷积
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class CATransUNet(nn.Module):
    """
    CA-TransUNet 模型（改进版）
    在跳跃连接处应用 Coordinate Attention
    
    改进点：
    - Skip特征通过 Coordinate Attention 进行加权
    - 增强特征的空间-通道表达能力
    """
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1,
                 decoder_channels=[256, 128, 64, 32], ca_reduction=32):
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
        # 瓶颈层投影
        self.proj_layer = nn.Conv2d(embed_dim, decoder_channels[0], kernel_size=1)
        
        # 跳跃连接投影层（所有hidden_states都是embed_dim维度）
        self.skip_projs = nn.ModuleList([
            nn.Conv2d(embed_dim, decoder_channels[3], kernel_size=1),  # 第1个skip (浅层)
            nn.Conv2d(embed_dim, decoder_channels[2], kernel_size=1),  # 第2个skip (中层)
            nn.Conv2d(embed_dim, decoder_channels[1], kernel_size=1),  # 第3个skip (深层)
        ])
        
        # 解码器（使用带CA的DecoderBlock）
        self.decoder_blocks = nn.ModuleList([
            CADecoderBlock(
                decoder_channels[i], 
                decoder_channels[i+1], 
                skip_channels=decoder_channels[len(decoder_channels)-1-i],  # 匹配skip_projs的输出
                reduction=ca_reduction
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
            max(0, depth // 4 - 1),      # 约第3层
            max(0, depth // 2 - 1),      # 约第6层
            max(0, 3 * depth // 4 - 1),  # 约第9层
            depth - 1                     # 最后一层
        ]
        
        # 从hidden_states中提取特征
        skip_features = [hidden_states[i] for i in indices[:3]]  # 前3层用于跳跃连接
        bottleneck = hidden_states[indices[3]]  # 最后一层作为瓶颈层
        
        # 将序列特征reshape为2D特征图
        def reshape_to_2d(x, h, w):
            B, N, C = x.shape
            x = x.transpose(1, 2).reshape(B, C, h, w)
            return x
        
        # 瓶颈层
        bottleneck_2d = reshape_to_2d(bottleneck, patch_h, patch_w)
        x = self.proj_layer(bottleneck_2d)  # [B, decoder_channels[0], patch_h, patch_w]
        
        # 跳跃连接特征（投影到解码器通道）
        skip_features_2d = []
        for i, skip_feat in enumerate(skip_features):
            skip_2d = reshape_to_2d(skip_feat, patch_h, patch_w)  # [B, embed_dim, patch_h, patch_w]
            skip_2d = self.skip_projs[i](skip_2d)  # 投影到对应的decoder通道
            skip_features_2d.append(skip_2d)
        
        # 解码器路径（逐步上采样，从深到浅）
        # skip_features_2d顺序: [浅层(16通道), 中层(32通道), 深层(64通道)]
        # 解码器块顺序: 
        #   Block 0: 128->64, 需要skip_channels=16 (decoder_channels[3]) -> 使用skip_features_2d[0]
        #   Block 1: 64->32, 需要skip_channels=32 (decoder_channels[2]) -> 使用skip_features_2d[1]
        #   Block 2: 32->16, 需要skip_channels=64 (decoder_channels[1]) -> 使用skip_features_2d[2]
        for i, decoder_block in enumerate(self.decoder_blocks):
            # 直接使用对应索引的跳跃连接
            if i < len(skip_features_2d):
                skip = skip_features_2d[i]  # i=0用浅层(16), i=1用中层(32), i=2用深层(64)
                target_h, target_w = skip.shape[2:]
                x = F.interpolate(x, size=(target_h, target_w), mode='bilinear', align_corners=False)
            else:
                # 如果没有跳跃连接，直接上采样2倍
                x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
                skip = None
            
            # 在 CADecoderBlock 中，skip会经过CA处理
            x = decoder_block(x, skip)
        
        # 上采样到原始图像尺寸
        x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        # 最终输出
        output = self.final(x)
        return output

