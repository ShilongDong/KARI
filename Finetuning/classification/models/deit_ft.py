"""
下游分类微调模型。
DeiT backbone + nn.Linear 分类头。
"""
import os
import json
import torch.nn as nn


class DeiT_ft(nn.Module):
    """DeiT backbone + Linear 分类头。"""

    def __init__(self, out_size, pretrain_path=None, config_path=None):
        super(DeiT_ft, self).__init__()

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

        # DeiT-base CLS token 维度 = 768
        num_ftrs = 768
        self.out = nn.Linear(num_ftrs, out_size)

    def forward(self, img):
        # 只跑 ViT，不跑 res_l1/res_l2 投影层（微调不需要 patches_proj）
        ret = self.backbone.model.forward_features(img)
        cls_token = ret["x_norm_clstoken"]
        x = self.out(cls_token)                               # [B, out_size]
        return x
