from pathlib import Path
from typing import Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """
    MSSD-Seq 图像编码器: DINOv3 ViT-B/16 多尺度特征提取
    输出: cls_token [B, 768] + 三个尺度的 patches
        - coarse: [B, 49, d_model]   (7×7, from Block 3)
        - mid:    [B, 196, d_model]  (14×14, from Block 7)
        - fine:   [B, 784, d_model]  (28×28, from Block 11)
    """

    def __init__(
        self,
        model_name: str = "dinov3_vit_base",
        d_model: int = 256,
        image_size: int = 224,
        deit_checkpoint_path: str = "",
        frozen_backbone: bool = False,
        n_extra_blocks: int = 0,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.frozen_backbone = frozen_backbone
        self.n_extra_blocks = n_extra_blocks
        import sys
        project_root = Path(__file__).resolve().parents[2]
        dinov3_path = project_root / "dinov3-main"
        if str(dinov3_path) not in sys.path:
            sys.path.insert(0, str(dinov3_path))

        from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16, dinov3_vitl16

        # 按 model_name 选择 DINOv3 尺寸 (S/B/L), 维度不同: 384/768/1024
        size = self._parse_size(model_name)
        builder, width, default_weight = {
            "small": (dinov3_vits16, 384, "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"),
            "base":  (dinov3_vitb16, 768, "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
            "large": (dinov3_vitl16, 1024, "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"),
        }[size]

        weight_path = deit_checkpoint_path
        if not weight_path:
            weight_path = str(dinov3_path / "weight" / default_weight)

        if weight_path and not Path(weight_path).exists():
            fallback_path = str(dinov3_path / "weight" / default_weight)
            if Path(fallback_path).exists():
                print(f"  WARNING: Checkpoint {weight_path} not found. Falling back to local: {fallback_path}")
                weight_path = fallback_path

        if weight_path and Path(weight_path).exists():
            print(f"Initializing DINOv3 (ViT-{size.capitalize()}/16) with weights from: {weight_path}")
            self.model = builder(pretrained=True, weights=weight_path)
        else:
            print(f"  WARNING: DINOv3 checkpoint not found at {weight_path}, using random init (ViT-{size})")
            self.model = builder(pretrained=False)

        vision_width = width
        self.feature_dim = vision_width

        # 共享的投影层: 768 → d_model (Conv1d kernel=1 等价于逐token Linear)
        self.res_l1 = nn.Sequential(
            nn.Conv1d(vision_width, vision_width, kernel_size=1),
            nn.PReLU()
        )
        self.res_l2 = nn.Conv1d(vision_width, d_model, kernel_size=1)

        # --- 适配策略: frozen + 额外可训练 ViT block (对照实验用) ---
        # frozen_backbone=True 时冻结整个 DINOv3, 仅训练 extra_blocks + 下游模块;
        # n_extra_blocks>0 时在 backbone 顶部加 N 个可训练 block (复制最后一个 block 结构)。
        # 默认 frozen_backbone=False, n_extra_blocks=0 → 不影响 LLRD 主方法。
        if self.frozen_backbone:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

        self.extra_blocks = None
        if self.n_extra_blocks > 0:
            import copy
            # 复制 DINOv3 最后一个 block 的结构, 重新初始化为可训练新层
            self.extra_blocks = nn.ModuleList([
                copy.deepcopy(self.model.blocks[-1]) for _ in range(self.n_extra_blocks)
            ])
            for blk in self.extra_blocks:
                for p in blk.parameters():
                    p.requires_grad = True

    @staticmethod
    def _parse_size(model_name: str) -> str:
        """从 model_name 推断 DINOv3 尺寸: small / base / large。"""
        name = (model_name or "").lower()
        if "small" in name or "vits" in name or "vit_s" in name:
            return "small"
        if "large" in name or "vitl" in name or "vit_l" in name:
            return "large"
        return "base"

    def _to_scale(self, t: torch.Tensor, target_h: int) -> torch.Tensor:
        """
        将 [B, 196, 768] 的 patch tokens 调整到 [B, target_h*target_h, 768]

        Args:
            t: [B, 196, 768] patch tokens (14×14)
            target_h: 目标分辨率 (7 or 28)
        Returns:
            [B, target_h*target_h, 768]
        """
        B, N, C = t.shape
        h = int(N ** 0.5)  # 14

        # Reshape to spatial: [B, 768, 14, 14]
        t = t.permute(0, 2, 1).view(B, C, h, h)

        # Interpolate to target size
        t = F.interpolate(t, size=(target_h, target_h), mode='bilinear', align_corners=False)

        # Flatten back: [B, 768, target_h, target_h] → [B, target_h*target_h, 768]
        t = t.flatten(2).permute(0, 2, 1)

        return t

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x: [B, 3, 224, 224]

        Returns:
            cls_token: [B, 768]
            patches_list: List of 4 tensors
                - coarse: [B, 49, d_model]   (7×7, from Block 3)
                - mid:    [B, 196, d_model]  (14×14, from Block 7)
                - fine:   [B, 784, d_model]  (28×28, from Block 11)
                - final:  [B, 196, d_model]  (14×14, from Block 12 final)
        """
        # 提取多层特征
        intermediates = {}

        # 手动前向传播，提取中间层
        feat, (H, W) = self.model.prepare_tokens_with_masks(x)

        for i, blk in enumerate(self.model.blocks):
            # 计算 RoPE (Rotary Position Embedding) 如果需要
            if self.model.rope_embed is not None:
                rope_sincos = self.model.rope_embed(H=H, W=W)
            else:
                rope_sincos = None

            feat = blk(feat, rope_sincos)

            # 提取 Block 3, 7, 11 的输出
            if i in [3, 7, 11]:
                # 去掉 cls_token 和 storage_tokens
                n_storage = getattr(self.model, 'n_storage_tokens', 0)
                intermediates[i] = feat[:, 1 + n_storage:, :].contiguous()

        # 额外可训练 ViT block (frozen+ViTBlock 对照策略; 默认无此分支)
        if self.extra_blocks is not None:
            for blk in self.extra_blocks:
                if self.model.rope_embed is not None:
                    rope_sincos = self.model.rope_embed(H=H, W=W)
                else:
                    rope_sincos = None
                feat = blk(feat, rope_sincos)

        # 最后的 norm 和 cls_token
        feat = self.model.norm(feat)
        cls_token = feat[:, 0].contiguous()

        # Block 12 (final): 最终 norm 后的 patch tokens
        n_storage = getattr(self.model, 'n_storage_tokens', 0)
        p_final_raw = feat[:, 1 + n_storage:, :].contiguous()  # [B, 196, 768]

        # 四个尺度的特征
        # Block 3 (浅层) + 下采样 → 粗尺度 7×7
        p_coarse = self._to_scale(intermediates[3], 7)    # [B, 49, 768]

        # Block 7 (中层) 原样 → 中尺度 14×14
        p_mid = intermediates[7]                          # [B, 196, 768]

        # Block 11 (深层) + 上采样 → 细尺度 28×28
        p_fine = self._to_scale(intermediates[11], 28)    # [B, 784, 768]

        # Block 12 (最终) 原样 → 最终尺度 14×14
        p_final = p_final_raw                             # [B, 196, 768]

        # 共享投影层: 768 → d_model
        def project(p):
            p_proj = p.permute(0, 2, 1)  # [B, 768, N]
            p_proj = self.res_l1(p_proj)
            p_proj = self.res_l2(p_proj)  # [B, d_model, N]
            return p_proj.permute(0, 2, 1)  # [B, N, d_model]

        patches_coarse = project(p_coarse)  # [B, 49, d_model]
        patches_mid = project(p_mid)        # [B, 196, d_model]
        patches_fine = project(p_fine)      # [B, 784, d_model]
        patches_final = project(p_final)    # [B, 196, d_model]

        return cls_token, [patches_coarse, patches_mid, patches_fine, patches_final]
