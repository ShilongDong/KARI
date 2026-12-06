"""
KARI 疾病查询解码器预训练损失函数

包含三个损失:
  1. DiseaseClassificationLoss  — 疾病存在性分类 (CE) — 实体级
  2. ContrastiveLocationLoss    — 解剖位置对比 (CL) — 区域级
  3. PrototypeAlignmentLoss     — 知识引导疾病原型对齐 (Proto) — 全局级
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
#  损失 1: 疾病存在性分类 (CE) — 实体级
# ---------------------------------------------------------------------------
class DiseaseClassificationLoss(nn.Module):
    """
    对每个疾病预测 存在/缺席 (2分类)。
    仅对 label ∈ {0, 1} 的样本计算，忽略 -1 (未提及) 和 2。
    """

    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        logits: [B, n_disease, 2]  分类器输出
        labels: [B, n_disease]     三态标签 (-1/0/1)
        返回: 标量 CE 损失
        """
        device = logits.device
        flat_logits = logits.reshape(-1, logits.shape[-1])  # [B*75, 2]
        flat_labels = labels.reshape(-1)                     # [B*75]
        mask = (flat_labels != -1) & (flat_labels != 2)
        if mask.any():
            return F.cross_entropy(flat_logits[mask], flat_labels[mask].long())
        return torch.tensor(0.0, device=device)


# ---------------------------------------------------------------------------
#  损失 2: 解剖位置对比 (CL)
# ---------------------------------------------------------------------------
class ContrastiveLocationLoss(nn.Module):
    """
    对比学习: 预测的位置嵌入 vs 正/负解剖位置嵌入。
    仅对 label == 1 (疾病存在) 的样本计算。

    anatomy_query 中第 0 个为正样本，其余 7 个为负样本，
    目标是让预测嵌入与正样本相似度最高。
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        l_emb: torch.Tensor,
        ana_book: torch.Tensor,
        indices: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        l_emb:   [B, n_disease, 768]  预测的位置嵌入
        ana_book: [52, 768]            解剖位置知识库
        indices:  [B, n_disease, 8]    解剖位置索引 (第0个=正样本)
        labels:   [B, n_disease]       三态标签
        返回: 标量 CL 损失
        """
        device = l_emb.device
        B, n_disease, _ = l_emb.shape

        # 获取正/负位置嵌入
        anatomy_query = ana_book[indices]                              # [B, 75, 8, 768]
        ll = l_emb.reshape(B * n_disease, -1).unsqueeze(-1)           # [B*75, 768, 1]
        anatomy_query = anatomy_query.reshape(B * n_disease, 8, 768)  # [B*75, 8, 768]
        ll = torch.bmm(anatomy_query, ll).squeeze(-1)                 # [B*75, 8]

        # 目标: 第 0 个 (正样本) 的相似度最高
        cl_labels = torch.zeros(ll.shape[0], device=device, dtype=torch.long)

        # 仅对存在的疾病计算
        cl_mask = (labels.reshape(-1) == 1)
        if cl_mask.any():
            return F.cross_entropy(ll[cl_mask], cl_labels[cl_mask])
        return torch.tensor(0.0, device=device)


# ---------------------------------------------------------------------------
#  损失 3: 疾病原型对齐 (Prototype Alignment)
# ---------------------------------------------------------------------------
class PrototypeAlignmentLoss(nn.Module):
    """
    知识引导的疾病原型对齐损失。

    为 75 个疾病各维护一个可学习原型 (由疾病定义文本初始化),
    让 DINOv3 全局特征 (cls_proj) 与对应疾病的原型靠近,
    直接监督 backbone 特征空间按医学语义组织。

    - 用 cosine similarity + BCE (多标签)
    - 仅对 label ∈ {0, 1} 的样本计算, 忽略 -1 (未提及)
    """

    def __init__(self, tau: float = 0.1):
        super().__init__()
        self.tau = tau

    def forward(
        self,
        cls_proj: torch.Tensor,
        prototypes: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        cls_proj:   [B, d_model]   DINOv3 全局特征 (经 global_l 投影)
        prototypes: [75, d_model]  疾病原型 (可学习, 知识初始化)
        labels:     [B, 75]       三态标签 (-1/0/1)
        返回: 标量 prototype alignment 损失
        """
        device = cls_proj.device

        # cosine similarity → [B, 75]
        z = F.normalize(cls_proj, dim=-1)
        p = F.normalize(prototypes, dim=-1)
        sim = z @ p.T / self.tau  # [B, 75]

        # mask: 只对有明确标注的 (0 或 1) 计算
        mask = (labels != -1) & (labels != 2)
        if not mask.any():
            return torch.tensor(0.0, device=device)

        target = labels.clone().float()
        # BCE with logits, mask 外的不参与
        loss = F.binary_cross_entropy_with_logits(
            sim[mask], target[mask], reduction='mean'
        )
        return loss
