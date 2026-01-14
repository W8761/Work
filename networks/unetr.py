"""
UNETR (UNet Transformer) 模型实现
基于论文: UNETR: Transformers for 3D Medical Image Segmentation
用于2D图像分割的适配版本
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
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # 初始化位置编码
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward(self, x):
        # Patch embedding
        x, H, W = self.patch_embed(x)  # B, num_patches, embed_dim
        
        # 添加class token
        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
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
        
        # 分离cls token和patch tokens
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]
        
        return patch_tokens, hidden_states, H, W


class UNETRDecoder(nn.Module):
    """UNETR解码器（U-Net风格）"""
    
    def __init__(self, embed_dim=768, feature_sizes=[96, 192, 384, 768], num_classes=1):
        super().__init__()
        # 特征尺寸：[z3, z6, z9, z12] (ViT的第3, 6, 9, 12层)
        self.feature_sizes = feature_sizes
        
        # 投影层：将ViT特征投影到解码器特征尺寸
        self.proj_layers = nn.ModuleList([
            nn.Conv2d(embed_dim, fs, kernel_size=1) for fs in feature_sizes
        ])
        
        # 解码器路径（适配3个特征层的情况）
        if len(feature_sizes) == 3:
            # 3层解码器
            # Decoder1: 处理最浅层特征
            self.decoder1 = nn.Sequential(
                nn.Conv2d(feature_sizes[0], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_sizes[0], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True)
            )
            
            # Decoder2: 处理中间层特征（拼接后）
            self.decoder2_conv1 = nn.Sequential(
                nn.Conv2d(feature_sizes[1] + feature_sizes[0], feature_sizes[1], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[1]),
                nn.ReLU(inplace=True)
            )
            self.decoder2_conv2 = nn.Sequential(
                nn.Conv2d(feature_sizes[1], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True)
            )
            
            # Decoder3: 处理最深层特征（先处理，再拼接）
            self.decoder3_conv1 = nn.Sequential(
                nn.Conv2d(feature_sizes[2], feature_sizes[2], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[2]),
                nn.ReLU(inplace=True)
            )
            self.decoder3_conv2 = nn.Sequential(
                nn.Conv2d(feature_sizes[2] + feature_sizes[1], feature_sizes[1], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[1]),
                nn.ReLU(inplace=True)
            )
            
            self.decoder4 = None
        else:
            # 4层解码器（原始UNETR）
            self.decoder1 = nn.Sequential(
                nn.Conv2d(feature_sizes[0], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_sizes[0], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True)
            )
            
            self.decoder2 = nn.Sequential(
                nn.Conv2d(feature_sizes[1] + feature_sizes[0], feature_sizes[1], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[1]),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_sizes[1], feature_sizes[0], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[0]),
                nn.ReLU(inplace=True)
            )
            
            self.decoder3 = nn.Sequential(
                nn.Conv2d(feature_sizes[2] + feature_sizes[1], feature_sizes[2], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[2]),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_sizes[2], feature_sizes[1], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[1]),
                nn.ReLU(inplace=True)
            )
            
            self.decoder4 = nn.Sequential(
                nn.Conv2d(feature_sizes[3] + feature_sizes[2], feature_sizes[3], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[3]),
                nn.ReLU(inplace=True),
                nn.Conv2d(feature_sizes[3], feature_sizes[2], kernel_size=3, padding=1),
                nn.BatchNorm2d(feature_sizes[2]),
                nn.ReLU(inplace=True)
            )
        
        # 最终输出层
        self.final = nn.Conv2d(feature_sizes[0], num_classes, kernel_size=1)
    
    def forward(self, z3, z6, z9, z12, patch_h, patch_w):
        """
        z3, z6, z9, z12: ViT不同层的特征 [B, num_patches, embed_dim]
        patch_h, patch_w: patch的空间尺寸
        """
        # 将序列特征reshape为2D特征图
        def reshape_to_2d(x, h, w):
            B, N, C = x.shape
            x = x.transpose(1, 2).reshape(B, C, h, w)
            return x
        
        # 处理每个层的特征
        z12_2d = reshape_to_2d(z12, patch_h, patch_w)
        z9_2d = reshape_to_2d(z9, patch_h, patch_w)
        z6_2d = reshape_to_2d(z6, patch_h, patch_w)
        z3_2d = reshape_to_2d(z3, patch_h, patch_w)
        
        # 投影到解码器特征尺寸
        if len(self.feature_sizes) == 3:
            # 3层情况：只使用z6, z9, z12
            z12_proj = self.proj_layers[2](z12_2d)  # [B, 384, H/16, W/16]
            z9_proj = self.proj_layers[1](z9_2d)    # [B, 192, H/16, W/16]
            z6_proj = self.proj_layers[0](z6_2d)    # [B, 96, H/16, W/16]
            
            # 解码器路径（从深层到浅层）
            # Decoder 3: 先处理z12，再与z9拼接
            z = self.decoder3_conv1(z12_proj)  # [B, 384, H/16, W/16]
            z = F.interpolate(z, size=z9_proj.shape[2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, z9_proj], dim=1)  # [B, 384+192=576, H/16, W/16]
            z = self.decoder3_conv2(z)  # [B, 192, H/16, W/16]
            
            # Decoder 2: 处理拼接后的特征，再与z6拼接
            z = F.interpolate(z, size=z6_proj.shape[2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, z6_proj], dim=1)  # [B, 192+96=288, H/16, W/16]
            z = self.decoder2_conv1(z)  # [B, 192, H/16, W/16]
            z = self.decoder2_conv2(z)  # [B, 96, H/16, W/16]
            
            # Decoder 1: 最终处理
            z = self.decoder1(z)  # [B, 96, H/16, W/16]
        else:
            # 4层情况（原始UNETR）
            z12_proj = self.proj_layers[3](z12_2d)
            z9_proj = self.proj_layers[2](z9_2d)
            z6_proj = self.proj_layers[1](z6_2d)
            z3_proj = self.proj_layers[0](z3_2d)
            
            # Decoder 4
            z = self.decoder4(z12_proj)
            z = F.interpolate(z, size=z9_proj.shape[2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, z9_proj], dim=1)
            
            # Decoder 3
            z = self.decoder3(z)
            z = F.interpolate(z, size=z6_proj.shape[2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, z6_proj], dim=1)
            
            # Decoder 2
            z = self.decoder2(z)
            z = F.interpolate(z, size=z3_proj.shape[2:], mode='bilinear', align_corners=False)
            z = torch.cat([z, z3_proj], dim=1)
            
            # Decoder 1
            z = self.decoder1(z)
        
        # 上采样到原始图像尺寸 (224x224)
        z = F.interpolate(z, size=(224, 224), mode='bilinear', align_corners=False)
        
        # 最终输出
        output = self.final(z)
        return output


class UNETR(nn.Module):
    """
    UNETR模型
    使用ViT作为编码器，U-Net风格的解码器
    """
    
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=1,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, dropout=0.1,
                 feature_sizes=[96, 192, 384, 768]):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        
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
        
        # 解码器
        self.decoder = UNETRDecoder(
            embed_dim=embed_dim,
            feature_sizes=feature_sizes,
            num_classes=num_classes
        )
    
    def forward(self, x):
        # 如果输入是单通道，转换为3通道
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # 确保输入尺寸正确
        if x.shape[2] != self.img_size or x.shape[3] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode='bilinear', align_corners=False)
        
        # ViT编码器
        patch_tokens, hidden_states, patch_h, patch_w = self.encoder(x)
        
        # 提取不同层的特征用于跳跃连接
        depth = len(hidden_states)
        
        if depth >= 8:
            # 使用第2, 4, 6, 8层（对应z3, z6, z9, z12的概念）
            indices = [
                max(0, depth // 4 - 1),      # z3 (约第2-3层)
                max(0, depth // 2 - 1),      # z6 (约第4层)
                max(0, 3 * depth // 4 - 1),  # z9 (约第6层)
                depth - 1                     # z12 (最后一层)
            ]
        else:
            # 对于较小的depth，使用所有层
            step = max(1, depth // 4)
            indices = [
                step - 1 if step > 0 else 0,
                max(step, depth // 2 - 1),
                max(2 * step, 3 * depth // 4 - 1),
                depth - 1
            ]
        
        # 从hidden_states中提取特征（去掉class token）
        z3 = hidden_states[indices[0]][:, 1:]
        z6 = hidden_states[indices[1]][:, 1:]
        z9 = hidden_states[indices[2]][:, 1:]
        z12 = hidden_states[indices[3]][:, 1:]
        
        # 解码器
        output = self.decoder(z3, z6, z9, z12, patch_h, patch_w)
        
        return output

