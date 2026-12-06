import json
import logging
from typing import Dict, List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from kari_repro.models.encoders import ImageEncoder
from kari_repro.models.loss import (
    DiseaseClassificationLoss,
    ContrastiveLocationLoss,
    PrototypeAlignmentLoss,
)
from kari_repro.models.transformer import TransformerDecoder, TransformerDecoderLayer
from kari_repro.data.pretrain_dataset import DISEASE_NAMES, NUM_DISEASES, NUM_ANATOMIES
from kari_repro.utils.scheduler import CosineAnnealingWarmupRestarts

logger = logging.getLogger(__name__)

# 51 个解剖部位名称 (必须与 landmark_observation_adj_mtx.npy 第1维顺序一致)
ANATOMY_NAMES = [
    'trachea', 'left_hilar', 'right_hilar', 'hilar_unspec', 'left_pleural',
    'right_pleural', 'pleural_unspec', 'heart_size', 'heart_border', 'left_diaphragm',
    'right_diaphragm', 'diaphragm_unspec', 'retrocardiac', 'lower_left_lobe', 'upper_left_lobe',
    'lower_right_lobe', 'middle_right_lobe', 'upper_right_lobe', 'left_lower_lung', 'left_mid_lung',
    'left_upper_lung', 'left_apical_lung', 'left_lung_unspec', 'right_lower_lung', 'right_mid_lung',
    'right_upper_lung', 'right_apical_lung', 'right_lung_unspec', 'lung_apices', 'lung_bases',
    'left_costophrenic', 'right_costophrenic', 'costophrenic_unspec', 'cardiophrenic_sulcus',
    'mediastinal', 'spine', 'clavicle', 'rib', 'stomach', 'right_atrium', 'right_ventricle',
    'aorta', 'svc', 'interstitium', 'parenchymal', 'cavoatrial_junction', 'cardiopulmonary',
    'pulmonary', 'lung_volumes', 'unspecified', 'other',
]


def _build_knowledge_base(config: dict, device: torch.device):
    """使用 Bio_ClinicalBERT 构建 disease_book、anatomy_book、concept_book。"""
    bert_path = config["text_encoder_name"]
    tokenizer = AutoTokenizer.from_pretrained(bert_path)

    # 1) disease_book: 75 个疾病描述 → [75, 768]
    disease_json_path = config["disease_description_path"]
    with open(disease_json_path, 'r') as f:
        disease_json = json.load(f)
    disease_texts = [disease_json.get(name, f"A disease called {name}") for name in DISEASE_NAMES]

    # 2) anatomy_book: 51 个 "It is located at xxx" + 1 个 "It is not present" → [52, 768]
    ana_texts = [f"It is located at {name.replace('_', ' ')}" for name in ANATOMY_NAMES]
    ana_texts.append("It is not present")

    # 3) concept_book: Qwen 生成的多维度视觉概念描述 → [75 * n_concepts, 768]
    concept_json_path = config["concept_description_path"]
    with open(concept_json_path, 'r') as f:
        concept_json = json.load(f)
    concept_texts = []
    for name in DISEASE_NAMES:
        if name in concept_json:
            concept_texts.extend(concept_json[name])
        else:
            concept_texts.append(f"A disease called {name}")

    def encode_texts(texts: List[str]) -> torch.Tensor:
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.no_grad():
            out = bert_model(**tokens)
        return out.last_hidden_state[:, 0, :]  # [N, 768]

    print(f"  Building knowledge base with BERT from {bert_path} ...")
    bert_model = AutoModel.from_pretrained(bert_path).to(device)
    bert_model.eval()

    disease_book = encode_texts(disease_texts)         # [75, 768]
    ana_book = encode_texts(ana_texts)                  # [52, 768]
    concept_book_raw = encode_texts(concept_texts)      # [N_concepts_total, 768]

    # 重塑 concept_book: 从 qwen_mimic.json 推断每个疾病的概念数 (固定 6)
    n_concepts_per = len(concept_json.get(DISEASE_NAMES[0], [])) if DISEASE_NAMES[0] in concept_json else 1
    # 必要时截断至 75 * n_concepts
    expected_len = NUM_DISEASES * n_concepts_per
    if concept_book_raw.shape[0] >= expected_len:
        concept_book_raw = concept_book_raw[:expected_len]
    concept_book = concept_book_raw.view(NUM_DISEASES, n_concepts_per, 768)
    # 将 disease_book 作为第一个概念拼接: [75, 1, 768] + [75, n_concepts, 768]
    concept_book = torch.cat([disease_book.unsqueeze(1), concept_book], dim=1)  # [75, 1+n_concepts, 768]
    n_concepts = concept_book.shape[1]
    concept_book = concept_book.view(-1, 768)  # [75*(1+n_concepts), 768]

    del bert_model
    torch.cuda.empty_cache()
    print(f"  Knowledge base built: disease_book {disease_book.shape}, "
          f"ana_book {ana_book.shape}, concept_book {concept_book.shape}, n_concepts={n_concepts}")

    return disease_book, ana_book, concept_book, n_concepts


class KARIModule(pl.LightningModule):
    """
    KARI: 多尺度知识-视觉融合解码器
    架构: DINOv3 多尺度特征 → Transformer 解码器 (每层不同尺度) → CE + CL + 全局对比
    """

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.save_hyperparameters(config)

        d_model = config.get("d_model", 256)
        self.d_model = d_model
        self.n_diseases = NUM_DISEASES

        # MSSD-Seq 配置
        # 消融开关:
        #   use_multiscale=False → 单尺度 (所有解码器层共用 final 14×14 memory, 关掉 scale-aware)
        #   use_proto=False      → 不计算 Proto 损失 (w/o Proto)
        #   use_cl=False         → 不计算 CL 损失   (w/o CL)
        self.use_multiscale = config.get("use_multiscale", True)
        self.use_proto = config.get("use_proto", True)
        self.use_cl = config.get("use_cl", True)
        # 单尺度时强制关闭 scale-aware embedding (无多尺度可感知)
        self.use_scale_aware = config.get("use_scale_aware", True) and self.use_multiscale

        # --- 适配策略 (V.A 对照实验) ---
        #   "llrd"       : 本方法, backbone 全可训练 + 逐层 lr 衰减 (默认)
        #   "full_ft"    : 全参微调, backbone 全可训练 + 统一 lr (w/o LLRD)
        #   "frozen_vit" : 冻结 DINOv3 + 顶部加 N 个可训练 ViT block
        self.adapt_strategy = config.get("adaptation_strategy", "llrd")
        frozen_backbone = (self.adapt_strategy == "frozen_vit")
        n_extra_blocks = config.get("n_extra_blocks", 2) if frozen_backbone else 0

        # --- 图像编码器 (多尺度) ---
        self.img_encoder = ImageEncoder(
            model_name=config.get("img_encoder", "dinov3_vit_base"),
            d_model=d_model,
            image_size=config.get("crop_size", 224),
            deit_checkpoint_path=config.get("deit_checkpoint_path", ""),
            frozen_backbone=frozen_backbone,
            n_extra_blocks=n_extra_blocks,
        )

        # --- 构建知识库 (BERT 编码后即释放 BERT) ---
        init_device = torch.device("cpu")
        disease_book, ana_book, concept_book, n_concepts = _build_knowledge_base(config, init_device)
        self.register_buffer("disease_book", disease_book)    # [75, 768]
        self.register_buffer("ana_book", ana_book)            # [52, 768]
        self.register_buffer("concept_book", concept_book)    # [75*n_concepts, 768]
        self.n_concepts = n_concepts

        # --- 疾病查询嵌入: BERT 768 → d_model (知识文本维度, 与 backbone 无关) ---
        self.disease_embedding_layer = nn.Linear(768, d_model)
        # --- 全局特征投影: backbone cls_token (宽度随 ViT-S/B/L 变化) → d_model ---
        self.global_l = nn.Linear(self.img_encoder.feature_dim, d_model)

        # --- Transformer 解码器 (支持多尺度 + Scale-Aware FFN) ---
        decoder_layer = TransformerDecoderLayer(
            d_model=d_model,
            nhead=config.get("decoder_heads", 4),
            dim_feedforward=config.get("decoder_ffn_dim", 1024),
            dropout=config.get("decoder_dropout", 0.1),
            activation="relu",
            normalize_before=True,
            self_attention=True,
        )
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(
            decoder_layer=decoder_layer,
            num_layers=config.get("decoder_layers", 4),
            norm=decoder_norm,
            return_intermediate=False,
            use_scale_aware=self.use_scale_aware,
        )
        self.dropout_feas = nn.Dropout2d(config.get("decoder_dropout", 0.1))

        # --- 位置嵌入: Conv1d 将 n_concepts 个特征聚合为 1 个每疾病 ---
        self.location_emb = nn.Conv1d(
            in_channels=d_model, out_channels=768,
            kernel_size=n_concepts, stride=n_concepts,
        )

        # --- 分类器: 预测疾病存在性 (2类: 缺席/存在) ---
        self.classifier = nn.Linear(d_model * n_concepts, config.get("num_classes", 2))

        # --- 损失函数 ---
        self.loss_ce_fn = DiseaseClassificationLoss()
        self.loss_cl_fn = ContrastiveLocationLoss()
        self.loss_proto_fn = PrototypeAlignmentLoss(
            tau=config.get("proto_tau", 0.1),
        )

        # --- 疾病原型: 由 disease_book 初始化, 可学习 ---
        # disease_book [75, 768] → 投影到 d_model → 作为原型初始化
        with torch.no_grad():
            proto_init = nn.Linear(768, d_model, bias=False).to(disease_book.device)(disease_book)
        self.disease_prototypes = nn.Parameter(proto_init)  # [75, d_model]

        # --- 损失权重 ---
        self.w_ce = config.get("w_ce", 1.0)
        self.w_cl = config.get("w_cl", 1.0)
        self.w_proto = config.get("w_proto", 0.5)

        # 仅对新建模块初始化，跳过 img_encoder.model (DeiT 已加载预训练权重)
        self._init_new_weights()

    def _init_new_weights(self):
        """对解码器、投影层、分类器等新建模块做初始化，不覆盖 DeiT 预训练权重。"""
        skip = set(self.img_encoder.model.parameters())
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if any(p in skip for p in m.parameters()):
                    continue
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                if any(p in skip for p in m.parameters()):
                    continue
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.MultiheadAttention):
                if any(p in skip for p in m.parameters()):
                    continue
                nn.init.normal_(m.in_proj_weight, std=0.02)
                nn.init.normal_(m.out_proj.weight, std=0.02)

    def forward(self, batch: Dict[str, torch.Tensor]):
        imgs = batch["imgs"]            # [B, 3, H, W]
        labels = batch["labels"]        # [B, 75]  three-state
        indices = batch["indices"]      # [B, 75, 8]  anatomy indices
        B = imgs.shape[0]
        device = imgs.device

        # --- 视觉编码 (多尺度) ---
        cls_raw, patches_list = self.img_encoder(imgs)
        # patches_list: [patches_coarse, patches_mid, patches_fine, patches_final]
        cls_proj = self.global_l(cls_raw)  # [B, d_model] — 用于全局对比

        # --- 从 concept_book 准备查询 ---
        query_embed_ = self.disease_embedding_layer(self.concept_book)  # [75*n_c, d_model]
        query_embed = query_embed_.unsqueeze(1).repeat(1, B, 1)         # [75*n_c, B, d_model]

        # --- MSSD-Seq 解码器: 每层使用不同尺度的 memory ---
        patches_coarse, patches_mid, patches_fine, patches_final = patches_list

        n_layers = len(self.decoder.layers)
        if self.use_multiscale:
            # 多尺度: [coarse, mid, fine, final]
            memories = [
                patches_coarse.permute(1, 0, 2),  # [49, B, d_model]
                patches_mid.permute(1, 0, 2),     # [196, B, d_model]
                patches_fine.permute(1, 0, 2),    # [784, B, d_model]
                patches_final.permute(1, 0, 2),   # [196, B, d_model]
            ]
            # 尺度 IDs: 0=粗, 1=中, 2=细, 3=最终
            scale_ids = [0, 1, 2, 3]
        else:
            # 单尺度消融: 所有解码器层共用 final 14×14 memory
            single_mem = patches_final.permute(1, 0, 2)  # [196, B, d_model]
            memories = [single_mem for _ in range(n_layers)]
            scale_ids = [0] * n_layers

        features, att = self.decoder(query_embed, memories, scale_ids=scale_ids)

        # [75*n_c, B, d_model]
        out = self.dropout_feas(features)
        out = out.permute(1, 2, 0)  # [B, d_model, 75*n_c]

        # --- 位置嵌入 ---
        l_emb = self.location_emb(out).permute(0, 2, 1)  # [B, 75, 768]

        # --- 分类 logits ---
        out_cls = out.permute(0, 2, 1).contiguous().view(B, self.n_diseases, -1)  # [B, 75, d_model*n_c]
        x = self.classifier(out_cls)  # [B, 75, 2]

        # --- 三个损失 (按消融开关计算) ---
        loss_ce = self.loss_ce_fn(x, labels)
        if self.use_cl:
            loss_cl = self.loss_cl_fn(l_emb, self.ana_book, indices, labels)
        else:
            loss_cl = torch.tensor(0.0, device=device)
        if self.use_proto:
            loss_proto = self.loss_proto_fn(cls_proj, self.disease_prototypes, labels)
        else:
            loss_proto = torch.tensor(0.0, device=device)

        # --- 总损失 (关掉的项权重视为 0) ---
        loss = self.w_ce * loss_ce
        if self.use_cl:
            loss = loss + self.w_cl * loss_cl
        if self.use_proto:
            loss = loss + self.w_proto * loss_proto

        return loss, loss_ce, loss_cl, loss_proto

    def training_step(self, batch, batch_idx):
        loss, loss_ce, loss_cl, loss_proto = self(batch)
        bs = self.config.get("batch_size", 48)
        self.log_dict(
            {
                "train_loss": loss,
                "train_loss_ce": loss_ce,
                "train_loss_cl": loss_cl,
                "train_loss_proto": loss_proto,
            },
            on_step=True, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=bs,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        loss, loss_ce, loss_cl, loss_proto = self(batch)
        bs = self.config.get("batch_size", 48)
        self.log_dict(
            {
                "val_loss": loss,
                "val_loss_ce": loss_ce,
                "val_loss_cl": loss_cl,
                "val_loss_proto": loss_proto,
            },
            on_step=False, on_epoch=True, prog_bar=True, sync_dist=True, batch_size=bs,
        )
        return loss

    @staticmethod
    def _add_weight_decay(model, weight_decay, skip_list=()):
        """Bias 和 1D 参数 (LayerNorm) 不应用 weight_decay。"""
        decay, no_decay = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if len(param.shape) == 1 or name.endswith(".bias") or name in skip_list:
                no_decay.append(param)
            else:
                decay.append(param)
        return [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]

    @staticmethod
    def _get_backbone_layer_id(name: str, num_blocks: int) -> int:
        """给 DINOv3 ViT 的每个参数分配 layer id (0=最浅, num_blocks+1=norm 层)。

        约定:
          - patch_embed / cls_token / storage_tokens / rope_embed / mask_token → 0
          - blocks.i.* → i + 1
          - norm / cls_norm / local_cls_norm → num_blocks + 1
        其他未匹配项也归到 num_blocks + 1 (与 head 同 lr, 即 full lr)。
        """
        if (
            name.startswith("patch_embed")
            or name.startswith("cls_token")
            or name.startswith("storage_tokens")
            or name.startswith("rope_embed")
            or name.startswith("mask_token")
        ):
            return 0
        if name.startswith("blocks."):
            try:
                return int(name.split(".")[1]) + 1
            except (ValueError, IndexError):
                return num_blocks + 1
        return num_blocks + 1

    def _build_llrd_param_groups(self, base_lr: float, weight_decay: float,
                                 backbone_lr_scale: float, llrd_decay: float):
        """构建 layer-wise lr decay 参数组。

        - DINOv3 backbone (self.img_encoder.model): 按 block 深度 LLRD
            lr_layer_i = base_lr * backbone_lr_scale * llrd_decay ** (num_blocks + 1 - i)
        - 其他新建模块 (decoder / classifier / location_emb / projections / temp / etc.): 全 base_lr
        - bias 和 1D 参数 (LayerNorm) 不加 weight_decay
        """
        vit = self.img_encoder.model
        num_blocks = len(vit.blocks)  # DINOv3 ViT-B: 12

        # 收集 backbone 参数及其 layer id
        backbone_param_ids = set()
        layer_buckets: Dict[int, Dict[str, list]] = {}
        for name, param in vit.named_parameters():
            if not param.requires_grad:
                continue
            backbone_param_ids.add(id(param))
            layer_id = self._get_backbone_layer_id(name, num_blocks)
            bucket = layer_buckets.setdefault(layer_id, {"decay": [], "no_decay": []})
            if param.ndim == 1 or name.endswith(".bias"):
                bucket["no_decay"].append(param)
            else:
                bucket["decay"].append(param)

        param_groups = []
        max_layer = num_blocks + 1  # norm 层
        for layer_id in sorted(layer_buckets.keys()):
            # 越浅 (layer_id 越小) lr 越小
            scale = llrd_decay ** (max_layer - layer_id)
            layer_lr = base_lr * backbone_lr_scale * scale
            bucket = layer_buckets[layer_id]
            if bucket["decay"]:
                param_groups.append({
                    "params": bucket["decay"],
                    "lr": layer_lr,
                    "weight_decay": weight_decay,
                    "name": f"backbone.layer{layer_id}.decay",
                })
            if bucket["no_decay"]:
                param_groups.append({
                    "params": bucket["no_decay"],
                    "lr": layer_lr,
                    "weight_decay": 0.0,
                    "name": f"backbone.layer{layer_id}.no_decay",
                })

        # 其他参数 (head / decoder / projections / temp ...) 用 full base_lr
        head_decay, head_no_decay = [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if id(param) in backbone_param_ids:
                continue
            if param.ndim == 1 or name.endswith(".bias"):
                head_no_decay.append(param)
            else:
                head_decay.append(param)
        if head_decay:
            param_groups.append({
                "params": head_decay, "lr": base_lr,
                "weight_decay": weight_decay, "name": "head.decay",
            })
        if head_no_decay:
            param_groups.append({
                "params": head_no_decay, "lr": base_lr,
                "weight_decay": 0.0, "name": "head.no_decay",
            })
        return param_groups, num_blocks

    def configure_optimizers(self):
        base_lr = self.config.get("learning_rate", 2e-5)
        weight_decay = self.config.get("weight_decay", 0.05)
        momentum = self.config.get("momentum", 0.9)
        backbone_lr_scale = self.config.get("backbone_lr_scale", 1.0)
        llrd_decay = self.config.get("llrd_decay", 1.0)

        # 适配策略决定优化器参数分组:
        #   llrd       → 逐层 lr 衰减 (本方法)
        #   full_ft    → 统一 lr, backbone 全可训练 (w/o LLRD 对照)
        #   frozen_vit → 统一 lr, backbone 冻结 (requires_grad=False 自动被跳过), 仅训 extra_blocks+head
        strategy = getattr(self, "adapt_strategy", "llrd")
        use_llrd = (strategy == "llrd") and (backbone_lr_scale != 1.0 or llrd_decay != 1.0)

        if use_llrd:
            param_groups, num_blocks = self._build_llrd_param_groups(
                base_lr, weight_decay, backbone_lr_scale, llrd_decay,
            )
        else:
            param_groups = self._add_weight_decay(self, weight_decay)
            num_blocks = None
        logger.info(f"  Adaptation strategy: {strategy} (use_llrd={use_llrd})")

        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            betas=(momentum, 0.999),
        )

        total_steps = max(1, int(self.trainer.estimated_stepping_batches))
        max_epochs = max(1, int(self.config.get("max_epochs", 50)))
        warmup_epochs = self.config.get("warmup_epochs")
        if warmup_epochs is not None:
            warmup_steps = int(total_steps * min(float(warmup_epochs) / float(max_epochs), 1.0))
        else:
            warmup_steps = int(total_steps * self.config.get("warmup_ratio", 0.4))
        scheduler = CosineAnnealingWarmupRestarts(
            optimizer,
            first_cycle_steps=total_steps,
            cycle_mult=1.0,
            max_lr=base_lr,
            min_lr=self.config.get("min_learning_rate", 1e-8),
            warmup_steps=warmup_steps,
        )
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if use_llrd:
            logger.info(
                f"  Trainable params: {n_params / 1e6:.2f}M, base_lr={base_lr:.2e}, "
                f"backbone_lr_scale={backbone_lr_scale}, llrd_decay={llrd_decay}, "
                f"num_blocks={num_blocks}, n_param_groups={len(param_groups)}, "
                f"warmup_steps={warmup_steps}/{total_steps}"
            )
            # 打印各层 lr 一览, 便于排查
            for g in param_groups:
                logger.info(f"    group={g.get('name','?'):<32} lr={g['lr']:.3e}  wd={g['weight_decay']}")
        else:
            logger.info(f"  Trainable params: {n_params / 1e6:.2f}M, lr={base_lr:.2e}, "
                        f"warmup_steps={warmup_steps}/{total_steps}")
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
