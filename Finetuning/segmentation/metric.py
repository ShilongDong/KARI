"""
分割评估指标：Dice score 和 mIoU。
"""
import torch
import numpy as np


def dice(logit, truth, threshold=0.5):
    """计算 Dice 分数。

    Args:
        logit: 预测概率 [B, 1, H, W]（已经过 sigmoid）
        truth: GT mask [B, 1, H, W]
        threshold: 二值化阈值

    Returns:
        dice_score, dice_neg, dice_pos, num_neg, num_pos
    """
    batch_size = len(truth)

    with torch.no_grad():
        logit = logit.view(batch_size, -1)
        truth = truth.view(batch_size, -1)
        assert logit.shape == truth.shape

        probability = logit
        p = (probability > threshold).float()
        t = (truth > 0.5).float()

        t_sum = t.sum(-1)
        p_sum = p.sum(-1)
        neg_index = torch.nonzero(t_sum == 0)
        pos_index = torch.nonzero(t_sum >= 1)

        dice_neg = (p_sum == 0).float()
        dice_pos = 2 * (p * t).sum(-1) / ((p + t).sum(-1))

        dice_neg = dice_neg[neg_index]
        dice_pos = dice_pos[pos_index]
        dice_all = torch.cat([dice_pos, dice_neg])

        dice_neg = float(np.nan_to_num(dice_neg.mean().item(), nan=0.0))
        dice_pos = float(np.nan_to_num(dice_pos.mean().item(), nan=0.0))
        dice_score = dice_all.mean().item()

        num_neg = len(neg_index)
        num_pos = len(pos_index)

    return dice_score, dice_neg, dice_pos, num_neg, num_pos


def mIoU(results, masks, threshold=0.5, eps=1):
    """计算 mean IoU。

    Args:
        results: 预测概率 [B, 1, H, W]（已经过 sigmoid）
        masks: GT mask [B, 1, H, W]
        threshold: 二值化阈值
    """
    results = (results > threshold).float()
    b = len(results)
    results = results.view(b, -1).detach().cpu().numpy()
    masks = masks.view(b, -1).detach().cpu().numpy()
    intersection = (masks * results).sum(1)
    union = results.sum(1) + masks.sum(1) - intersection
    union = torch.from_numpy(union)
    intersection = torch.from_numpy(intersection)
    intersection = torch.clamp(intersection, 0, 1e8)
    union = torch.clamp(union, 0, 1e8)
    ious = ((intersection + eps) / (union + eps)).mean()
    return ious
