import json
import random
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from kari_repro.data.image_utils import get_img

# 75 个疾病/观察名称 (与 landmark_observation_adj_mtx 第3维顺序一致)
DISEASE_NAMES = [
    'normal', 'clear', 'sharp', 'sharply', 'unremarkable', 'intact', 'stable', 'free',
    'effusion', 'opacity', 'pneumothorax', 'edema', 'atelectasis', 'tube', 'consolidation',
    'process', 'abnormality', 'enlarge', 'tip', 'low', 'pneumonia', 'line', 'congestion',
    'catheter', 'cardiomegaly', 'fracture', 'air', 'tortuous', 'lead', 'disease',
    'calcification', 'prominence', 'device', 'engorgement', 'picc', 'clip', 'elevation',
    'expand', 'nodule', 'wire', 'fluid', 'degenerative', 'pacemaker', 'thicken', 'marking',
    'scar', 'hyperinflate', 'blunt', 'loss', 'widen', 'collapse', 'density', 'emphysema',
    'aerate', 'mass', 'crowd', 'infiltrate', 'obscure', 'deformity', 'hernia', 'drainage',
    'distention', 'shift', 'stent', 'pressure', 'lesion', 'finding', 'borderline', 'hardware',
    'dilation', 'chf', 'redistribution', 'aspiration', 'tail_abnorm_obs', 'excluded_obs',
]

# CE loss 中排除的疾病 (仅参与 CL loss)
EXCLUDED_DISEASES = [
    'pneumonia', 'infiltrate', 'mass', 'nodule', 'emphysema',
    'tail_abnorm_obs',  # fibrosis 在预训练时被映射为 tail_abnorm_obs
    'thicken', 'hernia',
]

NUM_DISEASES = 75
NUM_ANATOMIES = 51
NUM_CL_CANDIDATES = 8  # 1 个正样本 + 7 个负样本


def triplet_extraction(class_label: np.ndarray):
    """
    从 [51, 75] 邻接矩阵中提取三元组标签。

    返回:
        label: [75] 三态标签 (-1=未提及, 0=否定, 1=存在)
        index_list: [75, 8] 解剖部位索引 (第一个=正样本, 其余=负样本)
    """
    label = np.full(NUM_DISEASES, -1, dtype=np.int64)
    index_list = np.zeros((NUM_DISEASES, NUM_CL_CANDIDATES), dtype=np.int64)

    for j in range(NUM_DISEASES):
        col = class_label[:, j]  # [51]

        # 先判断是否有否定 (0)
        if 0 in col:
            label[j] = 0
        # 再判断是否有存在 (1): 存在优先级高于否定
        if 1 in col:
            label[j] = 1
            pos_indices = np.where(col == 1)[0]
            pos_idx = random.choice(pos_indices.tolist())
            neg_indices = np.where(col != 1)[0]
            if len(neg_indices) >= NUM_CL_CANDIDATES - 1:
                neg_sample = random.sample(neg_indices.tolist(), NUM_CL_CANDIDATES - 1)
            else:
                neg_sample = neg_indices.tolist()
                while len(neg_sample) < NUM_CL_CANDIDATES - 1:
                    neg_sample.append(random.choice(neg_indices.tolist()))
            index_list[j] = [pos_idx] + neg_sample
        else:
            # 疾病不存在或未提及: 随机采样 8 个非 1 位置 (CL 损失不使用)
            non_pos = np.where(col != 1)[0].tolist()
            index_list[j] = random.sample(non_pos, min(NUM_CL_CANDIDATES, len(non_pos)))

    return label, index_list


class RadGraphPretrainDataset(Dataset):
    """
    基于 RadGraph 结构化标签的预训练数据集。
    每个样本: 图像 + 75疾病三态标签 + 解剖部位索引。
    """

    def __init__(
        self,
        rad_graph_json_paths,
        adj_mtx_path: str,
        split: str = "train",
        transform=None,
        data_pct: float = 1.0,
        imsize: int = 256,
    ) -> None:
        super().__init__()
        self.split = split
        self.transform = transform
        self.imsize = imsize

        # 加载 RadGraph JSON: 支持单个路径或多个路径列表
        if isinstance(rad_graph_json_paths, str):
            rad_graph_json_paths = [rad_graph_json_paths]
        self.data = {}
        for json_path in rad_graph_json_paths:
            with open(json_path, 'r') as f:
                self.data.update(json.load(f))
        self.keys = list(self.data.keys())

        # 加载邻接矩阵: [N, 51, 75]
        print(f"  Loading adjacency matrix from {adj_mtx_path} ...")
        self.adj_mtx = np.load(adj_mtx_path)
        print(f"  Adjacency matrix shape: {self.adj_mtx.shape}")

        # 采样子集
        if data_pct < 1.0 and split == "train":
            n = max(1, int(len(self.keys) * data_pct))
            random.seed(42)
            self.keys = random.sample(self.keys, n)

        print(f"  RadGraph {split} dataset: {len(self.keys)} samples")

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, index: int):
        key = self.keys[index]
        entry = self.data[key]
        img_path = entry['img_path']
        labels_id = entry['labels_id']

        # 加载图像
        img = get_img(img_path, self.imsize, self.transform)

        # 提取三元组标签
        class_label = self.adj_mtx[labels_id]  # [51, 75]
        label, index_list = triplet_extraction(class_label)

        return img, torch.tensor(label, dtype=torch.long), torch.tensor(index_list, dtype=torch.long)


def radgraph_collate_fn(batch: List):
    imgs, labels, indices = [], [], []
    for img, label, index_list in batch:
        imgs.append(img)
        labels.append(label)
        indices.append(index_list)

    return {
        "imgs": torch.stack(imgs),
        "labels": torch.stack(labels),        # [B, 75]
        "indices": torch.stack(indices),       # [B, 75, 8]
    }
