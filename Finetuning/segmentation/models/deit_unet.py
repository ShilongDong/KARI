"""DeiT backbone + UNet Decoder with Skip Connections 用于分割任务。

设计思路（参考 TransUNet）:
  DeiT-base 12 层 Transformer Block，提取 block 3/6/9/12 的中间层特征，
  reshape 为 14×14 feature map，通过 1×1 Conv 降维后作为 skip connection
  注入解码器的各级上采样中，帮助恢复空间细节。

  Encoder:  DeiT-base → 4 个中间层 [B, 768, 14, 14]
  Decoder:  4 级上采样 14→28→56→112→224
  Skip:     block3/6/9 特征经投影后 concat 到对应解码层
  Head:     Conv2d → [B, out_size, 224, 224]
"""
import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv → BN → ReLU"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class UpBlock(nn.Module):
    """上采样模块: ConvTranspose2d(2x) → ConvBlock → ConvBlock

    支持可选 skip connection（concat 后通过 conv 融合）。
    """

    def __init__(self, in_channels, out_channels, skip_channels=0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        # concat skip 后的通道数
        self.conv1 = ConvBlock(out_channels + skip_channels, out_channels)
        self.conv2 = ConvBlock(out_channels, out_channels)

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            # skip 尺寸可能不同（14→28 时 skip 也是 14，需要插值到 28）
            if skip.shape[2:] != x.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class DeiT_UNet(nn.Module):
    """DeiT backbone + UNet Decoder with Skip Connections.

    Encoder: DeiT-base ViT-B/16 (12 blocks)
      提取 block 3, 6, 9 的中间层特征作为 skip connections
      最终层（block 12 + norm）作为 bottleneck

    Decoder: 4 级上采样 14→28→56→112→224
      - Level 1: bottleneck(768) + skip_block9(256) → 256, 14→28
      - Level 2: 256 + skip_block6(128) → 128, 28→56
      - Level 3: 128 + skip_block3(64) → 64, 56→112
      - Level 4: 64 → 32, 112→224 (无 skip)

    Head: Conv2d(32, out_size, 1)
    """

    # 从哪些 block 提取 skip（0-indexed）
    SKIP_BLOCKS = [2, 5, 8]  # block 3, 6, 9（0-indexed: 2, 5, 8）
    SKIP_DIMS = [256, 128, 64]  # 各层 skip 投影后的通道数

    def __init__(self, out_size=1, pretrain_path=None, config_path=None):
        super(DeiT_UNet, self).__init__()

        from kari_repro.models.encoders import ImageEncoder

        # 自动推断 config 路径
        if config_path is None and pretrain_path is not None:
            config_path = os.path.join(
                os.path.dirname(pretrain_path), "..", "resolved_config.json"
            )

        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {}

        self.backbone = ImageEncoder(
            model_name=config.get("img_encoder", "dinov3_vit_base"),
            d_model=config.get("d_model", 256),
            image_size=config.get("crop_size", 224),
            deit_checkpoint_path="",  # 不加载 DeiT 初始化权重，后续加载预训练权重
        )

        # DeiT-base: patch_size=16, image_size=224 → 14x14=196 patches, dim=768
        self.patch_size = 16
        self.feat_size = 14  # 224 // 16
        embed_dim = 768

        # Skip connection 投影层: 768 → skip_dim
        self.skip_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(dim),
                nn.ReLU(inplace=True),
            )
            for dim in self.SKIP_DIMS
        ])

        # Progressive Decoder with skip connections
        # Level 1: 768 + skip9(256) → 256
        self.up1 = UpBlock(embed_dim, 256, skip_channels=self.SKIP_DIMS[2])  # skip from block 9
        # Level 2: 256 + skip6(128) → 128
        self.up2 = UpBlock(256, 128, skip_channels=self.SKIP_DIMS[1])        # skip from block 6
        # Level 3: 128 + skip3(64) → 64
        self.up3 = UpBlock(128, 64, skip_channels=self.SKIP_DIMS[0])         # skip from block 3
        # Level 4: 64 → 32 (无 skip)
        self.up4 = UpBlock(64, 32, skip_channels=0)

        self.dropout = nn.Dropout(p=0.2)
        self.seg_head = nn.Conv2d(32, out_size, kernel_size=1, bias=True)

    def _extract_intermediate_features(self, img):
        """手动逐层 forward，收集中间层特征。"""
        vit = self.backbone.model

        B = img.shape[0]
        # DINOv3 特征提取逻辑
        x, (H, W) = vit.prepare_tokens_with_masks(img)

        intermediates = {}  # block_idx → feature
        for i, blk in enumerate(vit.blocks):
            if vit.rope_embed is not None:
                rope_sincos = vit.rope_embed(H=H, W=W)
            else:
                rope_sincos = None
            x = blk(x, rope_sincos)
            if i in self.SKIP_BLOCKS:
                # 去掉 CLS 和 Storage tokens
                intermediates[i] = x[:, 1 + vit.n_storage_tokens:]

        if vit.untie_cls_and_patch_norms:
            final_feat = vit.norm(x[:, 1 + vit.n_storage_tokens:])
        else:
            x_norm = vit.norm(x)
            final_feat = x_norm[:, 1 + vit.n_storage_tokens:]
        return final_feat, intermediates

    def _reshape_to_2d(self, tokens):
        """[B, 196, 768] → [B, 768, 14, 14]"""
        B, N, C = tokens.shape
        return tokens.reshape(B, self.feat_size, self.feat_size, C).permute(0, 3, 1, 2)

    def forward(self, img):
        # 提取最终层和中间层特征
        final_feat, intermediates = self._extract_intermediate_features(img)

        # Reshape to 2D feature maps [B, 768, 14, 14]
        bottleneck = self._reshape_to_2d(final_feat)

        # 投影 skip features
        skips = []
        for idx, blk_id in enumerate(self.SKIP_BLOCKS):
            feat_2d = self._reshape_to_2d(intermediates[blk_id])
            skips.append(self.skip_projs[idx](feat_2d))  # [B, skip_dim, 14, 14]

        # Decode with skip connections
        # skips[0]=block3(64), skips[1]=block6(128), skips[2]=block9(256)
        out = self.up1(bottleneck, skip=skips[2])  # 14→28, + block9
        out = self.up2(out, skip=skips[1])          # 28→56, + block6
        out = self.up3(out, skip=skips[0])          # 56→112, + block3
        out = self.up4(out, skip=None)              # 112→224, no skip

        out = self.dropout(out)
        out = self.seg_head(out)  # [B, out_size, 224, 224]
        return out
