"""DINOv3 backbone + YOLOv3 检测头 (用于目标检测下游任务)。

设计思路 (参考 MGCA ssl_detector + 你的 deit_unet):
  DINOv3 ViT-B/16 输出 patch tokens, 取 block 3/7/11 三个中间层,
  reshape 成 2D feature map, 上/下采样成 YOLO 需要的三个尺度:
      x2: [B, C, 28, 28]  (细, 来自 block 11 上采样)
      x1: [B, C, 14, 14]  (中, 来自 block 7 原样)
      x0: [B, C, 7, 7]    (粗, 来自 block 3 下采样)
  再接标准 YOLOv3 三尺度检测头。

  注意: ViT 各层通道都是 768, 与 ResNet 的 [512,1024,2048] 不同,
  所以 backbone.filters = [768, 768, 768]。
"""
import os
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict


class DINOv3DetBackbone(nn.Module):
    """把 DINOv3 包装成输出三个尺度 feature map 的检测 backbone。

    forward(x) -> (x2, x1, x0):
        x2: [B, 768, 28, 28]  细尺度
        x1: [B, 768, 14, 14]  中尺度
        x0: [B, 768, 7, 7]    粗尺度
    """

    # 从哪些 block 提取特征 (0-indexed): block 3 / 7 / 11
    EXTRACT_BLOCKS = [3, 7, 11]

    def __init__(self, model_name="dinov3_vit_base", image_size=224,
                 deit_checkpoint_path=""):
        super().__init__()
        from kari_repro.models.encoders import ImageEncoder

        self.encoder = ImageEncoder(
            model_name=model_name,
            d_model=256,  # 投影维度, 检测用不到投影后的, 取原始 768
            image_size=image_size,
            deit_checkpoint_path=deit_checkpoint_path,
        )
        self.embed_dim = 768
        self.feat_size = image_size // 16  # 224//16 = 14
        # YOLO 检测头需要的 backbone 输出通道 (三尺度都是 768)
        self.filters = [self.embed_dim, self.embed_dim, self.embed_dim]

    def _reshape_to_2d(self, tokens):
        """[B, N, 768] -> [B, 768, h, w]"""
        B, N, C = tokens.shape
        h = w = int(N ** 0.5)
        return tokens.reshape(B, h, w, C).permute(0, 3, 1, 2)

    def forward(self, x):
        vit = self.encoder.model
        feat, (H, W) = vit.prepare_tokens_with_masks(x)

        intermediates = {}
        for i, blk in enumerate(vit.blocks):
            rope = vit.rope_embed(H=H, W=W) if vit.rope_embed is not None else None
            feat = blk(feat, rope)
            if i in self.EXTRACT_BLOCKS:
                n_storage = getattr(vit, "n_storage_tokens", 0)
                intermediates[i] = feat[:, 1 + n_storage:, :].contiguous()

        # reshape 成 2D: 三个 block 都是 14x14
        f_shallow = self._reshape_to_2d(intermediates[3])   # [B,768,14,14]
        f_mid = self._reshape_to_2d(intermediates[7])       # [B,768,14,14]
        f_deep = self._reshape_to_2d(intermediates[11])     # [B,768,14,14]

        # 调整到 YOLO 三尺度
        x0 = F.interpolate(f_shallow, size=(7, 7), mode="bilinear",
                           align_corners=False)              # 粗 7x7
        x1 = f_mid                                            # 中 14x14
        x2 = F.interpolate(f_deep, size=(28, 28), mode="bilinear",
                           align_corners=False)              # 细 28x28
        return x2, x1, x0


class ModelMain(nn.Module):
    """YOLOv3 检测头 (复制自 MGCA, 适配 ViT 768 通道)。"""

    def __init__(self, backbone, num_classes=1, image_size=224):
        super(ModelMain, self).__init__()
        self.backbone = backbone
        self.anchors = torch.tensor([
            [[116, 90], [156, 198], [373, 326]],
            [[30, 61], [62, 45], [59, 119]],
            [[10, 13], [16, 30], [33, 23]]
        ]) * image_size / 416
        self.classes = num_classes

        _out_filters = self.backbone.filters  # [768, 768, 768]
        final_out_filter0 = len(self.anchors[0]) * (5 + self.classes)
        self.embedding0 = self._make_embedding([512, 1024], _out_filters[-1], final_out_filter0)
        final_out_filter1 = len(self.anchors[1]) * (5 + self.classes)
        self.embedding1_cbl = self._make_cbl(512, 256, 1)
        self.embedding1_upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.embedding1 = self._make_embedding([256, 512], _out_filters[-2] + 256, final_out_filter1)
        final_out_filter2 = len(self.anchors[2]) * (5 + self.classes)
        self.embedding2_cbl = self._make_cbl(256, 128, 1)
        self.embedding2_upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.embedding2 = self._make_embedding([128, 256], _out_filters[-3] + 128, final_out_filter2)

    def _make_cbl(self, _in, _out, ks):
        pad = (ks - 1) // 2 if ks else 0
        return nn.Sequential(OrderedDict([
            ("conv", nn.Conv2d(_in, _out, kernel_size=ks, stride=1, padding=pad, bias=False)),
            ("bn", nn.BatchNorm2d(_out)),
            ("relu", nn.LeakyReLU(0.1)),
        ]))

    def _make_embedding(self, filters_list, in_filters, out_filter):
        m = nn.ModuleList([
            self._make_cbl(in_filters, filters_list[0], 1),
            self._make_cbl(filters_list[0], filters_list[1], 3),
            self._make_cbl(filters_list[1], filters_list[0], 1),
            self._make_cbl(filters_list[0], filters_list[1], 3),
            self._make_cbl(filters_list[1], filters_list[0], 1),
            self._make_cbl(filters_list[0], filters_list[1], 3)])
        m.add_module("conv_out", nn.Conv2d(filters_list[1], out_filter,
                                           kernel_size=1, stride=1, padding=0, bias=True))
        return m

    def forward(self, x):
        def _branch(_embedding, _in):
            out_branch = None
            for i, e in enumerate(_embedding):
                _in = e(_in)
                if i == 4:
                    out_branch = _in
            return _in, out_branch

        x2, x1, x0 = self.backbone(x)
        # x0: [B,768,7,7]  x1: [B,768,14,14]  x2: [B,768,28,28]
        out0, out0_branch = _branch(self.embedding0, x0)
        x1_in = self.embedding1_cbl(out0_branch)
        x1_in = self.embedding1_upsample(x1_in)
        x1_in = torch.cat([x1_in, x1], 1)
        out1, out1_branch = _branch(self.embedding1, x1_in)
        x2_in = self.embedding2_cbl(out1_branch)
        x2_in = self.embedding2_upsample(x2_in)
        x2_in = torch.cat([x2_in, x2], 1)
        out2, out2_branch = _branch(self.embedding2, x2_in)
        return out0, out1, out2


def build_detector(num_classes=1, image_size=224, config_path=None):
    """构建 DINOv3 + YOLO 检测模型 (仅构建结构, 不加载权重)。

    预训练 backbone 权重由 train_det.load_pretrained_backbone 加载,
    完整微调权重由 test_det 从 model_path 加载, 这里只负责按 config 搭结构。
    """
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    backbone = DINOv3DetBackbone(
        model_name=cfg.get("img_encoder", "dinov3_vit_base"),
        image_size=image_size,
        deit_checkpoint_path="",
    )
    model = ModelMain(backbone, num_classes=num_classes, image_size=image_size)
    return model
